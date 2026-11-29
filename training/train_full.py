"""Launch EXP002 full BF16 SFT locally with torchrun and LLaMA-Factory."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from fcntl import LOCK_EX, LOCK_NB, flock
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from configs.paths import ROOT
from .runtime import load_config, setup_local_runtime

CONFIG_NAME = "exp002_qwen3vl2b_hos_full"
STRATEGIES = ("single", "ddp", "zero2", "zero3")
ALLOCATOR_VARS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
RUNTIME_PACKAGES = ("torch", "torchvision", "torchaudio", "transformers", "accelerate", "llamafactory",
                    "deepspeed", "hjson", "ninja", "py-cpuinfo", "psutil", "einops", "msgpack",
                    "nvidia-nccl-cu12", "nvidia-nccl-cu13")


def dependency_report():
    import torch

    versions = {}
    for name in RUNTIME_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version.split()[0], "versions": versions, "torch_cuda_build": torch.version.cuda,
            "nccl_compiled": torch.distributed.is_nccl_available(),
            "allocator_env": {name: os.environ[name] for name in ALLOCATOR_VARS if name in os.environ},
            "build_tools": {name: shutil.which(name) for name in ("nvcc", "c++", "ninja")}}


def configure_allocator():
    if not any(name in os.environ for name in ALLOCATOR_VARS):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def check_sft_environment():
    from importlib.metadata import requires

    import torch
    import torchaudio
    import torchvision
    from packaging.requirements import Requirement
    from packaging.version import Version

    cuda = torch.version.cuda
    if cuda is None:
        raise RuntimeError("EXP002 requires a CUDA build of PyTorch.")
    major, minor = map(int, cuda.split(".")[:2])
    expected_tag = f"cu{major}{minor}"
    vision_cuda = torchvision.extension._check_cuda_version()
    if vision_cuda != major * 1000 + minor * 10:
        raise RuntimeError(f"TorchVision CUDA build {vision_cuda} does not match PyTorch CUDA {cuda}.")
    for package in (torchvision, torchaudio):
        local = Version(package.__version__).local or ""
        if local.startswith(("cu", "cpu", "rocm")) and local != expected_tag:
            raise RuntimeError(f"{package.__name__} {package.__version__} must match PyTorch CUDA {cuda}.")
        for value in requires(package.__name__) or ():
            requirement = Requirement(value)
            if (requirement.name == "torch" and (requirement.marker is None or requirement.marker.evaluate())
                    and not requirement.specifier.contains(torch.__version__, prereleases=True)):
                raise RuntimeError(f"{package.__name__} requires {requirement}, found torch {torch.__version__}.")

    from llamafactory.train.sft import workflow

    if not callable(workflow.run_sft):
        raise RuntimeError("LLaMA-Factory SFT workflow is unavailable.")


def resolve_training(config, strategy, gpus, micro_batch=None, global_batch=None):
    config = config.copy()
    target = config.pop("global_batch_size")
    micro = config["per_device_train_batch_size"] if micro_batch is None else micro_batch
    target = target if global_batch is None else global_batch
    if min(gpus, micro, target) < 1:
        raise ValueError("GPU count and both batch sizes must be positive.")
    if (strategy == "single" and gpus != 1) or (strategy == "ddp" and gpus < 2):
        raise ValueError("Use one GPU for single or at least two GPUs for DDP.")
    accumulation, remainder = divmod(target, micro * gpus)
    if remainder:
        raise ValueError(f"Global batch {target} must be divisible by {gpus} GPUs × per-device batch {micro}.")
    config.update(per_device_train_batch_size=micro, gradient_accumulation_steps=accumulation,
                  ddp_backend="nccl", ddp_timeout=1800)
    if strategy.startswith("zero"):
        path = ROOT / "configs" / f"deepspeed_{strategy}.json"
        config["deepspeed"] = json.loads(path.read_text())
    plan = {"strategy": strategy, "gpus": gpus, "per_device_train_batch_size": micro,
            "global_batch_size": target, "gradient_accumulation_steps": accumulation}
    return config, plan


def resolve_options(config, args, plan):
    config = config.copy()
    epochs = args.epochs if args.epochs is not None else config["num_train_epochs"]
    if type(epochs) not in (float, int) or not float(epochs).is_integer() or epochs < 1:
        raise ValueError("Epoch count must be a positive integer.")
    config["num_train_epochs"] = float(epochs)
    if args.save_checkpoints:
        config.update(save_strategy="epoch", save_only_model=False)
    if not config.get("do_eval") or (args.mode != "smoke" and config["eval_strategy"] != "epoch"):
        raise ValueError("EXP002 requires do_eval=true and formal training must evaluate every epoch.")
    if args.mode != "smoke" and config.get("max_steps", -1) > 0:
        raise ValueError("Formal training uses num_train_epochs; remove max_steps from the EXP002 YAML.")
    if args.mode == "smoke":
        if 2 * plan["global_batch_size"] > 2160:
            raise ValueError("Two smoke steps exceed the training split size for this global batch.")
        config.update(max_samples=2 * plan["global_batch_size"], max_steps=2, logging_steps=1,
                      logging_nan_inf_filter=False, preprocessing_num_workers=1,
                      plot_loss=False, warmup_ratio=0.0)
        if config["save_strategy"] == "epoch":
            config.update(save_strategy="steps", save_steps=1, eval_strategy="steps", eval_steps=2)
        else:
            # The SFT workflow still evaluates once after train() when do_eval is true.
            config["eval_strategy"] = "no"
    return config


def launch(gpus, mode, *arguments, rank_logs=None):
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               f"--nproc-per-node={gpus}", "--max-restarts=0"]
    if rank_logs is not None:
        command.extend(["--log-dir", str(rank_logs), "--tee", "3"])
    command.extend(["--module", "training.full_worker", mode, *map(str, arguments)])
    previous = signal.signal(signal.SIGTERM, abort)
    try:
        with subprocess.Popen(command, cwd=ROOT, start_new_session=True) as process:
            try:
                status = process.wait()
                if status:
                    raise subprocess.CalledProcessError(status, command)
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def abort(signum, frame):
    raise SystemExit(f"EXP002 interrupted by signal {signum}.")


def run_experiment(root, config, plan, *, smoke, resume):
    from .exp002 import manage_run

    root.parent.mkdir(parents=True, exist_ok=True)
    previous = signal.signal(signal.SIGTERM, abort)
    try:
        with (root.parent / f".{root.name}.lock").open("a") as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"An EXP002 run already owns {root}.") from None
            manage_run(root, config, plan, smoke=smoke, resume=resume, launch=launch)
    finally:
        signal.signal(signal.SIGTERM, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "check-env", "preflight", "train", "smoke", "export"),
                        nargs="?", default="train")
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--batch-size", type=int, help="Override the per-GPU training batch size.")
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--config", type=Path, help="Alternate EXP002 source YAML.")
    parser.add_argument("--model-path", type=Path, help="Local model directory. Overrides APRS_MODEL_PATH and YAML.")
    parser.add_argument("--epochs", type=int, help="Number of full epochs for formal training.")
    parser.add_argument("--run-dir", type=Path, help="Formal experiment directory. Smoke appends -smoke.")
    parser.add_argument("--save-checkpoints", action="store_true", help="Enable resumable training checkpoints.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Source checkpoint for CPU export.")
    parser.add_argument("--output-dir", type=Path, help="New destination for CPU export.")
    args = parser.parse_args()
    setup_local_runtime()
    configure_allocator()
    if args.config:
        import yaml

        base = yaml.safe_load(args.config.read_text())
        for field in ("dataset_dir", "output_dir"):
            base[field] = str(ROOT / base[field])
    else:
        base = load_config(CONFIG_NAME)
    root = (args.run_dir or Path(base["output_dir"])).expanduser().resolve()
    smoke_root = root.with_name(root.name + "-smoke")
    if args.mode == "export":
        if not args.checkpoint or not args.output_dir or args.resume:
            parser.error("export requires --checkpoint and --output-dir")
        from .exp002 import export_checkpoint

        export_checkpoint(args.checkpoint, args.output_dir, root, smoke_root)
        return
    if args.output_dir or args.checkpoint or (args.resume and args.mode not in ("train", "smoke")):
        parser.error("use --resume with train/smoke and --checkpoint/--output-dir with export")
    if "LOCAL_RANK" in os.environ:
        parser.error("run this entrypoint once; it launches torchrun itself")
    if args.epochs is not None and args.mode not in ("plan", "preflight", "train"):
        parser.error("--epochs applies to formal training (train, plan or preflight)")
    model_path = args.model_path or os.getenv("APRS_MODEL_PATH") or base["model_name_or_path"]
    base["model_name_or_path"] = str(Path(model_path).expanduser().resolve())
    strategy = args.strategy or ("single" if args.gpus == 1 else "zero3")
    gpus = args.gpus if args.gpus is not None else (1 if strategy == "single" else 2)
    try:
        config, plan = resolve_training(base, strategy, gpus, args.batch_size, args.global_batch_size)
        config = resolve_options(config, args, plan)
        from .exp002 import steps_per_epoch, validate_saving

        validate_saving(config, plan, smoke=args.mode == "smoke", resume=args.resume)
    except ValueError as error:
        parser.error(str(error))
    if args.mode == "plan":
        print(json.dumps({"plan": {**plan, "optimizer_steps": steps_per_epoch(plan) * int(config["num_train_epochs"])},
                          "config": {**config, "output_dir": str(root)}, **dependency_report()}, indent=2))
        return
    dependencies = dependency_report()
    if strategy.startswith("zero"):
        missing = [name for name in ("deepspeed", "hjson", "ninja") if dependencies["versions"][name] is None]
        if missing:
            parser.error("DeepSpeed dependencies missing: " + ", ".join(missing) + ". See the EXP002 README.")
    if args.mode in ("check-env", "preflight"):
        try:
            check_sft_environment()
            print(json.dumps(dependencies, indent=2), flush=True)
            if args.mode == "preflight":
                from .exp002 import check_dataset_images

                if not Path(config["model_name_or_path"]).is_dir():
                    raise ValueError(f"Local model directory does not exist: {config['model_name_or_path']}")
                print(json.dumps({"image_references": check_dataset_images(Path(config["dataset_dir"]))}),
                      flush=True)
                launch(gpus, "preflight", strategy)
        except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"EXP002: {error}\n")
        return
    smoke = args.mode == "smoke"
    if smoke:
        root = smoke_root / f"{strategy}-{gpus}gpu"
    try:
        run_experiment(root, config, plan, smoke=smoke, resume=args.resume)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"EXP002: {error}\n")


if __name__ == "__main__":
    main()
