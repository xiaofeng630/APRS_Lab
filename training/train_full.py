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
from time import perf_counter

from configs.paths import ROOT
from .runtime import load_config, setup_local_runtime

CONFIG_NAME = "exp002_qwen3vl2b_hos_full"
STRATEGIES = ("single", "ddp", "zero2", "zero3")


def dependency_report():
    import torch

    versions = {}
    for name in ("torch", "transformers", "accelerate", "llamafactory", "deepspeed", "hjson", "ninja",
                 "py-cpuinfo", "psutil", "einops", "msgpack", "nvidia-nccl-cu13"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {"versions": versions, "torch_cuda_build": torch.version.cuda,
            "nccl_compiled": torch.distributed.is_nccl_available(),
            "build_tools": {name: shutil.which(name) for name in ("nvcc", "c++", "ninja")}}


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
    parser.add_argument("mode", choices=("plan", "preflight", "train", "smoke", "export"), nargs="?", default="train")
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--batch-size", type=int, help="Override the per-GPU training batch size.")
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Source checkpoint for CPU export.")
    parser.add_argument("--output-dir", type=Path, help="New destination for CPU export.")
    args = parser.parse_args()
    setup_local_runtime()
    base = load_config(CONFIG_NAME)
    root = Path(base["output_dir"]).resolve()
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
    strategy = args.strategy or ("single" if args.gpus == 1 else "zero3")
    gpus = args.gpus if args.gpus is not None else (1 if strategy == "single" else 2)
    try:
        config, plan = resolve_training(base, strategy, gpus, args.batch_size, args.global_batch_size)
    except ValueError as error:
        parser.error(str(error))
    if args.mode == "plan":
        print(json.dumps({"plan": plan, "config": config, **dependency_report()}, indent=2))
        return
    if strategy.startswith("zero"):
        missing = [name for name in ("deepspeed", "hjson") if dependency_report()["versions"][name] is None]
        if missing:
            parser.error("DeepSpeed dependencies missing: " + ", ".join(missing) + ". See the EXP002 README.")
    if args.mode == "preflight":
        launch(gpus, "preflight", strategy)
        return
    smoke = args.mode == "smoke"
    if smoke:
        if 2 * plan["global_batch_size"] > 2160:
            parser.error("two smoke steps exceed the training split size for this global batch")
        root = smoke_root / f"{strategy}-{gpus}gpu"
        config.update(max_samples=2 * plan["global_batch_size"], max_steps=2, logging_steps=1,
                      logging_nan_inf_filter=False, save_strategy="steps", save_steps=1,
                      eval_strategy="steps", eval_steps=2, preprocessing_num_workers=1,
                      plot_loss=False, warmup_ratio=0.0)
    try:
        run_experiment(root, config, plan, smoke=smoke, resume=args.resume)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"EXP002: {error}\n")


if __name__ == "__main__":
    main()
