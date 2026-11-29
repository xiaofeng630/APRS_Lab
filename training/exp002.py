"""EXP002 experiment lifecycle, checkpoint validation and publication."""

import json
import shutil
import subprocess
import traceback
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import yaml
from safetensors import safe_open

from configs.paths import ROOT, image_path
from .exp001 import (METRIC_FILES, SPLIT_SIZES, VERSIONS, capture_log, dataset_manifest, model_record,
                     read_jsonl, timestamp, update_registry, write_json)
from .train_full import dependency_report

EXPERIMENT_ID = "EXP002"
FULL_VERSIONS = (*[name for name in VERSIONS if name != "bitsandbytes"], "safetensors")

MODEL_CONFIG = {"config.json", "generation_config.json", "preprocessor_config.json",
                "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"}
PROCESSOR_FILES = MODEL_CONFIG | {"processor_config.json", "video_preprocessor_config.json",
                                 "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"}


def files_present(directory, names):
    return all((directory / name).is_file() and (directory / name).stat().st_size for name in names)


def model_files(directory):
    if not files_present(directory, MODEL_CONFIG):
        raise ValueError(f"Missing model, tokenizer or processor configuration: {directory}")
    index_name = "model.safetensors.index.json"
    index = directory / index_name
    weight_map = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    weights = set(weight_map.values()) if weight_map is not None else {"model.safetensors"}
    if (not weights or any(Path(name).name != name or not name.endswith(".safetensors") for name in weights)
            or not files_present(directory, weights)):
        raise ValueError(f"Missing consolidated safetensors weights: {directory}")
    # Read only shard headers. Publication also reloads the entire model with Transformers.
    tensors = {}
    for name in weights:
        with safe_open(directory / name, framework="pt") as shard:
            for key in shard.keys():
                if key in tensors or 0 in shard.get_slice(key).get_shape():
                    raise ValueError(f"Duplicate tensor or empty ZeRO placeholder: {key}")
                tensors[key] = name
    if not tensors or (weight_map is not None and tensors != weight_map):
        raise ValueError(f"Incomplete safetensors index: {directory}")
    return weights | ({index_name} if weight_map is not None else set()) | {
        name for name in PROCESSOR_FILES if (directory / name).is_file()
    }


def checkpoint_step(checkpoint, plan):
    gpus = plan["gpus"]
    rng = ["rng_state.pth"] if gpus == 1 else [f"rng_state_{rank}.pth" for rank in range(gpus)]
    if not files_present(checkpoint, ["trainer_state.json", "scheduler.pt", *rng]):
        raise ValueError(f"Incomplete trainer, scheduler or rank RNG state: {checkpoint}")
    step = json.loads((checkpoint / "trainer_state.json").read_text())["global_step"]
    if not isinstance(step, int) or step < 1 or checkpoint.name != f"checkpoint-{step}":
        raise ValueError(f"Invalid checkpoint step: {checkpoint}")
    strategy = plan["strategy"]
    if strategy.startswith("zero"):
        tag = f"global_step{step}"
        shard_dir = checkpoint / tag
        if not files_present(checkpoint, ["latest"]) or (checkpoint / "latest").read_text().strip() != tag:
            raise ValueError(f"Missing or unexpected DeepSpeed checkpoint tag: {checkpoint}")
        model_shards = ["mp_rank_00_model_states.pt"] if strategy == "zero2" else [
            f"zero_pp_rank_{rank}_mp_rank_00_model_states.pt" for rank in range(gpus)
        ]
        optimizer_shards = [f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt" for rank in range(gpus)]
        if not files_present(shard_dir, model_shards + optimizer_shards):
            raise ValueError(f"Missing DeepSpeed model or optimizer shards: {shard_dir}")
    elif not files_present(checkpoint, ["optimizer.pt"]):
        raise ValueError(f"Missing optimizer state: {checkpoint}")
    model_files(checkpoint)
    return step


def publish_model(source, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Model destination already exists: {destination}")
    files = model_files(source)
    staging = Path(mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    for name in sorted(files):
        shutil.copy2(source / name, staging / name)
    # Same-filesystem publication. Another nonempty destination cannot be replaced by rename.
    staging.rename(destination)


def export_checkpoint(source, destination, root, smoke_root):
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if (not source.name.startswith("checkpoint-") or not source.parent.name.startswith("attempt-")
            or source.parent.parent.name != "checkpoints"
            or not (source.parent.parent.parent == root or source.is_relative_to(smoke_root))):
        raise ValueError("Select an EXP002 checkpoint from its checkpoints/attempt-* directory.")
    for protected in (root.parent / "EXP001_qwen3vl2b_hos_lora_r64", root, smoke_root):
        if destination.is_relative_to(protected) or protected.is_relative_to(destination):
            raise ValueError("Select a new export directory outside the formal experiments and smoke outputs.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    publish_model(source, destination)


def verify_reload(directory):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
    model, load_info = AutoModelForImageTextToText.from_pretrained(
        directory, device_map="cpu", dtype="auto", local_files_only=True, output_loading_info=True,
    )
    if any(load_info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Export did not reload cleanly: {load_info}")
    tokens = processor.tokenizer("Check model.", return_tensors="pt")
    with torch.inference_mode():
        logits = model(**tokens, use_cache=False).logits
    if not torch.isfinite(logits).all():
        raise RuntimeError("Reloaded model produced non-finite logits.")


def publish_final(source, destination):
    files = model_files(source)
    staging = source / "model-export"
    staging.mkdir()
    needs_bf16 = False
    for name in files:
        if name.endswith(".safetensors"):
            with safe_open(source / name, framework="pt") as shard:
                needs_bf16 |= any(shard.get_slice(key).get_dtype() in {"F16", "F32", "F64"}
                                  for key in shard.keys())
    for name in files:
        if not needs_bf16:
            (staging / name).hardlink_to(source / name)
        elif name in PROCESSOR_FILES:
            shutil.copy2(source / name, staging / name)
    if needs_bf16:
        # Mixed-precision Trainer paths can save FP32 parameters, e.g. single GPU and DDP.
        import torch
        from transformers import AutoModelForImageTextToText

        model, info = AutoModelForImageTextToText.from_pretrained(
            source, device_map="cpu", dtype=torch.bfloat16, local_files_only=True, output_loading_info=True,
        )
        if any(info.values()):
            raise RuntimeError(f"Saved model did not load cleanly for BF16 export: {info}")
        model.save_pretrained(staging)
        del model
    model_files(staging)
    verify_reload(staging)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Model destination already exists: {destination}")
    staging.rename(destination)
    for name in files:
        (source / name).unlink()


def check_dataset_images(directory):
    manifest = dataset_manifest(directory)
    counts = {}
    for split, entry in manifest["splits"].items():
        counts[split] = 0
        for row in read_jsonl(Path(entry["path"])):
            for name in row["images"]:
                path = image_path(name)
                if not path.is_file():
                    raise ValueError(f"Missing {split} image: {name} maps to {path}")
                counts[split] += 1
    return counts


def steps_per_epoch(plan):
    target = plan["global_batch_size"]
    return (SPLIT_SIZES["train"] + target - 1) // target


def validate_saving(config, plan, *, smoke, resume):
    strategy = config["save_strategy"]
    supported = ("no", "steps") if smoke else ("no", "epoch")
    if strategy not in supported:
        raise ValueError(f"Unsupported save_strategy={strategy!r}; expected one of {supported}.")
    if config["save_only_model"] != (strategy == "no"):
        raise ValueError("Use save_only_model=true with save_strategy=no, or false for resumable checkpoints.")
    if smoke and strategy == "steps" and config.get("save_steps") != 1:
        raise ValueError("Resumable smoke runs require save_steps=1.")
    if resume and strategy == "no":
        raise ValueError("--resume requires --save-checkpoints and a complete checkpoint.")
    if config.get("load_best_model_at_end") or config.get("save_total_limit") is not None:
        raise ValueError("EXP002 requires load_best_model_at_end=false and save_total_limit=null.")
    if not config.get("save_safetensors", True):
        raise ValueError("EXP002 requires save_safetensors=true.")
    if plan["strategy"] == "zero3" and not config["deepspeed"]["zero_optimization"].get(
        "stage3_gather_16bit_weights_on_model_save"
    ):
        raise ValueError("ZeRO-3 requires stage3_gather_16bit_weights_on_model_save=true for final export.")


def require_checkpoints(root, plan, expected_steps):
    for step in expected_steps:
        errors = []
        for path in (root / "checkpoints").glob(f"attempt-*/checkpoint-{step}"):
            try:
                checkpoint_step(path, plan)
                break
            except (ValueError, OSError) as error:
                errors.append(str(error))
        else:
            raise RuntimeError(f"Step {step} has no complete checkpoint. {'; '.join(errors)}")


def manage_run(root, config, plan, *, smoke, resume, launch):
    # The launcher alone owns this metadata. torchrun ranks receive a read-only config snapshot.
    meta_path = root / "metadata.json"
    validate_saving(config, plan, smoke=smoke, resume=resume)
    epochs = 1 if smoke else int(config["num_train_epochs"])
    steps = 2 if smoke else steps_per_epoch(plan) * epochs
    if resume:
        resume = resume.resolve(strict=True)
        if (resume.parent.parent != root / "checkpoints" or not resume.parent.name.startswith("attempt-")):
            raise ValueError("Resume requires a checkpoint from the same EXP002 run and strategy.")
        if not smoke and (root / "final_model").exists():
            raise ValueError("EXP002 already has a final model.")
        metadata = json.loads(meta_path.read_text())
        saved = yaml.safe_load((root / "config.yaml").read_text())
        if metadata["plan"] != plan or {**saved, "output_dir": config["output_dir"]} != config:
            raise ValueError("Resume requires the original strategy, GPU count, batches and training configuration.")
        start_step = checkpoint_step(resume, plan)
        if start_step >= steps:
            raise ValueError(f"Checkpoint step {start_step} already reaches the planned {steps} updates.")
        if smoke and start_step != 1:
            raise ValueError("To verify a smoke optimizer update, resume from checkpoint-1.")
    else:
        root.mkdir()
        for name in ("logs", "checkpoints", "metrics", "evaluation"):
            (root / name).mkdir()
        metadata = {"experiment_id": EXPERIMENT_ID, "training_method": "BF16 full", "plan": plan, "attempts": []}
        start_step = 0

    attempt = f"attempt-{len(metadata['attempts']) + 1:04d}"
    output = root / "checkpoints" / attempt
    output.mkdir()
    metrics = root / "metrics" / attempt
    metrics.mkdir()
    effective = {**config, "output_dir": str(output)}
    if resume:
        effective["resume_from_checkpoint"] = str(resume)
    else:
        (root / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False))
    snapshot = root / "logs" / f"{attempt}.yaml"
    snapshot.write_text(yaml.safe_dump(effective, sort_keys=False))
    record = {"attempt": attempt, "start_time": timestamp(), "status": "running",
              "resume_from_checkpoint": effective.get("resume_from_checkpoint")}
    metadata["attempts"].append(record)
    started = perf_counter()
    report = metrics / "distributed.json"
    with capture_log(snapshot.with_suffix(".log")):
        try:
            metadata["status"] = "running"
            write_json(meta_path, metadata)
            if not smoke:
                update_registry(root, "running", experiment_id=EXPERIMENT_ID)
            print(f"EXP002 {'smoke' if smoke else 'train'}: epochs={epochs}, optimizer_steps={steps}, "
                  f"start_step={start_step}, save_strategy={config['save_strategy']}, "
                  f"save_only_model={config['save_only_model']}, optim={config['optim']}", flush=True)
            record["git_commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            runtime = dependency_report()
            versions = {**runtime["versions"], **{name: version(name) for name in FULL_VERSIONS}}
            revisions = {"versions": versions,
                         "base_model": model_record(config)}
            record["runtime"] = runtime
            manifest = dataset_manifest(Path(config["dataset_dir"]))
            if resume:
                if (json.loads((root / "dataset_manifest.json").read_text()) != manifest
                        or metadata["base_model"] != revisions["base_model"]
                        or any(versions.get(name) != value for name, value in metadata["versions"].items())):
                    raise ValueError("Resume requires the original data, base model and dependency versions.")
            else:
                metadata.update(revisions, git_commit=record["git_commit"])
                write_json(root / "dataset_manifest.json", manifest)
            write_json(meta_path, metadata)
            launch(plan["gpus"], "train", snapshot, report, plan["strategy"], start_step, steps,
                   rank_logs=root / "logs" / f"{attempt}-ranks")
            resources = json.loads(report.read_text())
            record["gpus"] = resources["gpus"]
            record["trainable_parameters"] = resources["trainable_parameters"]
            record["optimizer_steps"] = resources["optimizer_steps"]
            record["train_samples_per_second"] = resources["train_samples_per_second"]
            record["cuda_build"] = resources["cuda_build"]
            record["nccl_version"] = resources["nccl_version"]
            if config["save_strategy"] != "no":
                interval = 1 if smoke else steps_per_epoch(plan)
                require_checkpoints(root, plan, range(interval, steps + 1, interval))
            if not files_present(output, ["train_results.json", "eval_results.json", "trainer_state.json"]):
                raise RuntimeError(f"Missing training or validation metrics: {output}")
            destination = root / "final_model"
            if smoke:
                destination.mkdir(exist_ok=True)
                destination /= attempt
            publish_final(output, destination)
            record["final_model"] = str(destination)
            record["transformers_reload_verified"] = True
            record["status"] = "completed"
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            traceback.print_exc()
            raise
        finally:
            for file in output.iterdir():
                if file.name in METRIC_FILES or file.suffix == ".png":
                    shutil.copy2(file, metrics / file.name)
            record.update(end_time=timestamp(), wall_seconds=round(perf_counter() - started, 3))
            write_json(metrics / "resources.json", record)
            metadata["status"] = record["status"]
            write_json(meta_path, metadata)
            if not smoke:
                update_registry(root, record["status"], experiment_id=EXPERIMENT_ID)
