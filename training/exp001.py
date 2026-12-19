"""Local records and immutable output locations for BF16 LoRA experiments."""

import json
import os
import shutil
import signal
import subprocess
import sys
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import file_digest
from hashlib import sha256 as new_sha256
from importlib.metadata import version
from math import ceil
from pathlib import Path
from time import perf_counter

import torch
import yaml

from configs.paths import CONVERSION_DIR, RAW_ROOT, ROOT
from data_builder.prepare import read_jsonl

from .runtime import (
    APRS_SMALL_FOV_DATASET_VERSIONS,
    UNMARKED_DATASET_VERSION,
    DOG_LORA_EXPERIMENTS,
    HOS_FOV_LORA_EXPERIMENTS,
)

EXPERIMENT_ID = "EXP001"
VERSIONS = ("llamafactory", "torch", "transformers", "accelerate", "peft", "datasets", "bitsandbytes")
SPLIT_SIZES = {"train": 2160, "val": 287, "test": 321}
CHECKPOINT_FILES = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                    "adapter_config.json", "adapter_model.safetensors")
ADAPTER_FILES = {"adapter_config.json", "adapter_model.safetensors", "preprocessor_config.json",
                 "tokenizer_config.json", "tokenizer.json"}
METRIC_FILES = {"trainer_state.json", "trainer_log.jsonl", "all_results.json", "train_results.json",
                "eval_results.json"}


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def timestamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def dataset_manifest(directory, *, experiment_id=EXPERIMENT_ID):
    if experiment_id in APRS_SMALL_FOV_DATASET_VERSIONS:
        return aprs_small_fov_manifest(directory, dataset_version=APRS_SMALL_FOV_DATASET_VERSIONS[experiment_id])
    if experiment_id in DOG_LORA_EXPERIMENTS.values():
        from .exp004 import dataset_manifest as dog_manifest

        return dog_manifest(directory, overlay=experiment_id == "EXP005")
    if experiment_id in HOS_FOV_LORA_EXPERIMENTS.values():
        return fov_dataset_manifest(directory, experiment_id)
    registry = directory / "dataset_info.json"
    split_report = directory / "split_report.json"
    report = json.loads(split_report.read_text())
    manifest = {"dataset_dir": str(directory), "split_seed": report["seed"],
                "raw_image_root": str(RAW_ROOT), "egosphere_root": str(CONVERSION_DIR),
                "source_manifest": str(CONVERSION_DIR / "sft.jsonl"),
                "source_sha256": report["source_sha256"], "dataset_info_sha256": sha256(registry),
                "split_report_sha256": sha256(split_report), "splits": {}}
    registrations = json.loads(registry.read_text())
    for split, count in SPLIT_SIZES.items():
        path = directory / f"hos_{split}.jsonl"
        if (registrations[f"hos_{split}"]["file_name"] != path.name
                or report["splits"][split]["samples"] != count or len(read_jsonl(path)) != count):
            raise ValueError(f"Unexpected HOS dataset registration or size: {path}")
        manifest["splits"][split] = {**report["splits"][split], "path": str(path), "sha256": sha256(path)}
    return manifest


def aprs_small_fov_manifest(directory, *, dataset_version="v1"):
    directory = directory.resolve(strict=True)
    registry = directory / "dataset_info.json"
    metadata = directory / "metadata.json"
    train = directory / "train.jsonl"
    report = json.loads(metadata.read_text())
    fine = dataset_version in ("v5", UNMARKED_DATASET_VERSION)
    registration_name = f"aprs_small_fov_{dataset_version}" if fine else "aprs_small_fov_v1"
    registration = json.loads(registry.read_text())[registration_name]
    train_hash = sha256(train)
    if (report["version"] != dataset_version or report["official_split"] != "train"
            or fine and report.get("action_step_deg") != 5
            or report["train_jsonl_sha256"] != train_hash
            or registration != {"file_name": train.name, "formatting": "sharegpt",
                                 "columns": {"messages": "conversations", "system": "system", "images": "images"}}):
        raise ValueError(f"Invalid APRS SmallFOV {dataset_version} manifest: {directory}")
    rows = read_jsonl(train)
    scenes = sorted({row["scene_id"] for row in rows})
    images = {relative for row in rows for relative in row["images"]}
    image_hashes = {}
    for relative in sorted(images):
        path = directory / relative
        if not path.is_relative_to(directory / "images") or path.resolve(strict=True) != path:
            raise ValueError(f"Expected a local APRS SmallFOV image: {path}")
        image_hashes[relative] = sha256(path)
    digest = new_sha256()
    if dataset_version == "v1":
        # Keep the historical digest used by existing EXP008 runs and resume records.
        for relative, image_hash in image_hashes.items():
            digest.update(relative.encode() + b"\0" + bytes.fromhex(image_hash))
    else:
        # Train_v2 records the digest of the sorted JSON path-to-hash mapping.
        digest.update(json.dumps(image_hashes, sort_keys=True).encode())
    if (len(rows) != report["split"]["train"] or len(scenes) != report["panorama_scenes"]
            or len(images) != report["images"] or digest.hexdigest() != report["image_inventory_sha256"]):
        raise ValueError(f"APRS SmallFOV records or images differ from the frozen snapshot: {directory}")
    return {"dataset_dir": str(directory), "dataset_info_sha256": sha256(registry),
            "metadata_sha256": sha256(metadata), "camera": report["camera"], "splits": {"train": {
                "path": str(train), "sha256": train_hash, "samples": len(rows), "scene_ids": scenes,
                "trajectories": report["trajectories"], "images_sha256": digest.hexdigest(), **report["actions"],
            }}}


def fov_dataset_manifest(directory, experiment_id):
    directory = directory.resolve(strict=True)
    registry = directory / "dataset_info.json"
    statistics = directory / "statistics.json"
    registrations = json.loads(registry.read_text())
    report = json.loads(statistics.read_text())
    expected_size = [960, 540] if experiment_id == HOS_FOV_LORA_EXPERIMENTS["hos_small_fov_lora"] else [960, 720]
    if report["scope"] != "full paired HOS FOV" or report["camera"]["rgb_size"] != expected_size:
        raise ValueError(f"{experiment_id} requires the matching full HOS FOV dataset: {directory}")
    manifest = {"dataset_dir": str(directory), "dataset_info_sha256": sha256(registry),
                "statistics_sha256": sha256(statistics), "camera": report["camera"], "splits": {}}
    seen_scenes = set()
    for split in SPLIT_SIZES:
        path = directory / f"hos_{split}.jsonl"
        rows = read_jsonl(path)
        entry = report["splits"][split]
        scenes = {row["scene_id"] for row in rows}
        if (registrations[f"hos_{split}"] != {"file_name": path.name, "formatting": "sharegpt",
                                             "columns": {"messages": "conversations", "system": "system",
                                                         "images": "images"}}
                or len(rows) != entry["samples"] or scenes != set(entry["scene_ids"]) or scenes & seen_scenes
                or len({row["sample_id"] for row in rows}) != len(rows)):
            raise ValueError(f"Unexpected FOV dataset registration, size or scenes: {path}")
        seen_scenes.update(scenes)
        image_hash = new_sha256()
        for row in rows:
            folder = Path("images") / split / row["trajectory_id"]
            expected = [(folder / f"{row['step']:06d}_{kind}.png").as_posix() for kind in ("rgb", "egosphere")]
            if row["images"] != expected:
                raise ValueError(f"Invalid FOV image order or paths: {row['sample_id']}")
            for relative in expected:
                media = directory / relative
                if not media.is_relative_to(directory / "images" / split) or media.resolve(strict=True) != media:
                    raise ValueError(f"Expected a local FOV image: {media}")
                image_hash.update(f"{relative} {sha256(media)}\n".encode())
        manifest["splits"][split] = {
            **entry, "path": str(path), "sha256": sha256(path), "images_sha256": image_hash.hexdigest(),
            "trajectory_metadata_sha256": sha256(directory / "trajectories" / f"{split}.jsonl"),
        }
    return manifest


def complete_checkpoint(path):
    if not all((path / name).is_file() and (path / name).stat().st_size for name in CHECKPOINT_FILES):
        return False
    try:
        step = json.loads((path / "trainer_state.json").read_text())["global_step"]
    except (ValueError, KeyError):
        return False
    return path.name == f"checkpoint-{step}"


def update_registry(root, status, *, experiment_id=EXPERIMENT_ID):
    with (root.parent / ".registry.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        path = root.parent / "registry.json"
        entries = json.loads(path.read_text()) if path.exists() else {}
        if status == "prepared" and experiment_id in entries:
            return entries[experiment_id]["status"]
        entries[experiment_id] = {"path": str(root.relative_to(ROOT)), "status": status,
                                  "updated_at": timestamp()}
        write_json(path, entries)
    return status


def prepare(config, *, experiment_id=EXPERIMENT_ID):
    root = Path(config["output_dir"])
    dataset_manifest(Path(config["dataset_dir"]), experiment_id=experiment_id)
    root.parent.mkdir(parents=True, exist_ok=True)
    status = update_registry(root, "prepared", experiment_id=experiment_id)
    print(f"{experiment_id} registry status: {status}", flush=True)


@contextmanager
def capture_log(path):
    # Capture trainer progress bars, library loggers and native stderr as well as print().
    path.touch(exist_ok=False)
    with os.fdopen(os.dup(1), "wb") as stdout:
        original_stderr = os.dup(2)
        try:
            with subprocess.Popen(["tee", "-a", "--", str(path)], stdin=subprocess.PIPE, stdout=stdout) as tee:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(tee.stdin.fileno(), 1)
                os.dup2(tee.stdin.fileno(), 2)
                try:
                    yield
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os.dup2(stdout.fileno(), 1)
                    os.dup2(original_stderr, 2)
        finally:
            os.close(original_stderr)


def model_record(config):
    path = Path(config["model_name_or_path"]).resolve(strict=True)
    files = sorted([*path.glob("*.safetensors"), *path.glob("*.json"), *path.glob("*.txt")])
    if not any(file.suffix == ".safetensors" for file in files):
        raise ValueError(f"Missing local safetensors weights: {path}")
    return {"path": str(path), "revision": config.get("model_revision"),
            "sha256": {file.name: sha256(file) for file in files}}


def verify_saved_adapter(config, output, *, forward_check=None):
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(output, local_files_only=True)
    if processor.tokenizer.convert_tokens_to_ids("<|image_pad|>") != 151655:
        raise RuntimeError("The saved processor did not reload the Qwen3-VL tokenizer.")
    torch.cuda.empty_cache()
    base = AutoModelForImageTextToText.from_pretrained(
        config["model_name_or_path"], dtype=torch.bfloat16, device_map={"": torch.cuda.current_device()},
        attn_implementation=config["flash_attn"], local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, output, local_files_only=True)
    loaded = get_peft_model_state_dict(model)
    saved = load_file(output / "adapter_model.safetensors")
    if loaded.keys() != saved.keys() or not all(torch.equal(loaded[key].cpu(), value) for key, value in saved.items()):
        raise RuntimeError("The reloaded LoRA tensors differ from the saved adapter.")
    report = {"adapter_reload_verified": True, "processor_reload_verified": True,
              "reloaded_lora_tensors": len(loaded)}
    if forward_check is not None:
        report.update(forward_check(model, processor))
    return report


def save_results(root, output, attempt, config, train_samples):
    metrics = root / "metrics" / attempt
    metrics.mkdir()
    for file in output.iterdir():
        if file.name in METRIC_FILES or file.suffix == ".png":
            shutil.copy2(file, metrics / file.name)
    required = ADAPTER_FILES | {"train_results.json"}
    if config["do_eval"]:
        required.add("eval_results.json")
    if not all((output / name).is_file() for name in required):
        raise RuntimeError(f"Missing final adapter, processor, tokenizer or metrics in {output}")
    steps = ceil(ceil(train_samples / config["per_device_train_batch_size"]) / config["gradient_accumulation_steps"])
    for epoch in range(1, int(config["num_train_epochs"]) + 1):
        checkpoints = (root / "checkpoints").glob(f"attempt-*/checkpoint-{epoch * steps}")
        if not any(complete_checkpoint(checkpoint) for checkpoint in checkpoints):
            raise RuntimeError(f"Missing a complete Checkpoint for epoch {epoch}.")
    staging = root / "checkpoints" / f"{attempt}-adapter"
    staging.mkdir()
    for file in output.iterdir():
        if file.is_file() and file.name not in METRIC_FILES and file.suffix != ".png":
            shutil.copy2(file, staging / file.name)
    staging.rename(root / "final_adapter")


def interrupt(signum, frame):
    raise SystemExit(f"Training interrupted by signal {signum}.")


def run_formal(config, resume, checks, train, *, experiment_id=EXPERIMENT_ID):
    signal.signal(signal.SIGTERM, interrupt)
    root = Path(config["output_dir"])
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / f".{experiment_id.lower()}.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if resume:
            if (root / "final_adapter").exists():
                raise ValueError(f"{experiment_id} already has a final adapter.")
            checkpoint = resume.resolve(strict=True)
            relative = checkpoint.relative_to(root / "checkpoints")
            if (len(relative.parts) != 2 or not relative.parts[0].startswith("attempt-")
                    or not complete_checkpoint(checkpoint)):
                raise ValueError(f"Incomplete {experiment_id} checkpoint: {checkpoint}")
            metadata = json.loads((root / "metadata.json").read_text())
            if metadata["experiment_id"] != experiment_id or metadata["status"] == "completed":
                raise ValueError(f"{experiment_id} needs an incomplete run of the same experiment to resume.")
        else:
            if root.exists():
                if experiment_id != "EXP013":
                    raise FileExistsError(f"{experiment_id} already exists. Supply --resume with its complete checkpoint: {root}")
                archives = root.parent / "archive"
                archives.mkdir(exist_ok=True)
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
                archived = archives / f"{root.name}-{stamp}"
                root.rename(archived)
                print(f"{experiment_id}: previous output archived to {archived}; starting from the base.", flush=True)
            root.mkdir()
            for name in ("logs", "checkpoints", "metrics", "evaluation"):
                (root / name).mkdir()
            metadata = {"experiment_id": experiment_id, "training_method": "BF16 LoRA", "attempts": []}

        existing = sorted((root / "checkpoints").glob("attempt-[0-9][0-9][0-9][0-9]"))
        attempt = f"attempt-{len(existing) + 1:04d}"
        output = root / "checkpoints" / attempt
        output.mkdir()
        effective = {**config, "output_dir": str(output)}
        if resume:
            effective["resume_from_checkpoint"] = str(checkpoint)
        else:
            (root / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False))

        log = root / "logs" / f"{attempt}.log"
        (log.with_suffix(".yaml")).write_text(yaml.safe_dump(effective, sort_keys=False))
        record = {"attempt": attempt, "start_time": timestamp(), "status": "running",
                  "resume_from_checkpoint": effective.get("resume_from_checkpoint")}
        metadata["attempts"].append(record)
        started = perf_counter()
        with capture_log(log):
            try:
                metadata["status"] = "running"
                update_registry(root, "running", experiment_id=experiment_id)
                record["git_commit"] = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
                revisions = {"versions": {name: version(name) for name in VERSIONS},
                             "base_model": model_record(config)}
                manifest = dataset_manifest(Path(config["dataset_dir"]), experiment_id=experiment_id)
                if resume:
                    saved = yaml.safe_load((root / "config.yaml").read_text())
                    if ({**saved, "output_dir": str(root)} != config
                            or json.loads((root / "dataset_manifest.json").read_text()) != manifest
                    or any(metadata.get(key) != value for key, value in revisions.items())):
                        raise ValueError(f"{experiment_id} resume requires the original config, data, model and dependencies.")
                else:
                    metadata.update(revisions, git_commit=record["git_commit"])
                    write_json(root / "dataset_manifest.json", manifest)
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA GPU unavailable. Check NVIDIA device access with nvidia-smi.")
                gpu = torch.cuda.get_device_properties(0)
                record["gpu"] = {"name": gpu.name, "total_memory_bytes": gpu.total_memory}
                if experiment_id in DOG_LORA_EXPERIMENTS.values():
                    from .exp004 import GpuMemory

                    with GpuMemory() as gpu_probe:
                        record["gpu_environment"] = gpu_probe.environment
                torch.cuda.reset_peak_memory_stats()
                write_json(root / "metadata.json", metadata)
                train(effective, callbacks=[checks])
                record["trainable_parameters"] = checks.trainable
                if experiment_id == "EXP003" or experiment_id in DOG_LORA_EXPERIMENTS.values():
                    record.update(checks.base_report)
                save_results(root, output, attempt, config, manifest["splits"]["train"]["samples"])
                record["status"] = "completed"
            except BaseException as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}")
                traceback.print_exc()
                raise
            finally:
                record.update(end_time=timestamp(), wall_seconds=round(perf_counter() - started, 3))
                if "gpu" in record:
                    record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
                metrics = root / "metrics" / attempt
                metrics.mkdir(exist_ok=True)
                write_json(metrics / "resources.json", record)
                metadata["status"] = record["status"]
                write_json(root / "metadata.json", metadata)
                update_registry(root, record["status"], experiment_id=experiment_id)
