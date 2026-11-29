"""Internal torchrun worker for EXP002 preflight and LLaMA-Factory SFT."""

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import yaml
from torch.distributed.elastic.multiprocessing.errors import record
from transformers import TrainerCallback

from .runtime import register_template


def collective_probe(device):
    rank = dist.get_rank()
    world = dist.get_world_size()
    value = torch.tensor(rank + 1, dtype=torch.int64, device=device)
    dist.all_reduce(value)
    expected = world * (world + 1) // 2
    if value.item() != expected:
        raise RuntimeError(f"Unexpected collective result {value.item()}, expected {expected}.")
    return expected


def set_device():
    world = int(os.environ["LOCAL_WORLD_SIZE"])
    visible = torch.cuda.device_count()
    if visible < world or not dist.is_nccl_available():
        raise RuntimeError(f"Need {world} visible CUDA GPUs and NCCL, found {visible} GPUs.")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    check_gpu_architecture(torch.cuda.get_device_name(local_rank), torch.cuda.get_device_capability(local_rank),
                           torch.version.cuda, torch.cuda.get_arch_list())
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"GPU {local_rank} lacks native BF16 support.")
    return torch.device("cuda", local_rank)


def check_gpu_architecture(name, capability, cuda_build, architectures):
    if "RTX 5090" in name.upper():
        cuda = tuple(map(int, (cuda_build or "0.0").split(".")[:2]))
        if capability != (12, 0) or cuda < (12, 8) or "sm_120" not in architectures:
            raise RuntimeError(f"{name} needs compute capability 12.0 and a PyTorch CUDA 12.8+ build with sm_120. "
                               f"Found capability {capability}, CUDA {cuda_build}, architectures {architectures}.")


def deepspeed_diagnostics(deepspeed):
    try:
        info = import_module("deepspeed.git_version_info")
    except ImportError:
        info = None
    return {"deepspeed": getattr(deepspeed, "__version__", None),
            "installed_ops": getattr(info, "installed_ops", None),
            "compatible_ops": getattr(info, "compatible_ops", None)}


def driver_report():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        ).splitlines()
    except (OSError, subprocess.SubprocessError) as error:
        return {"nvidia_smi": str(error)}


def gpu_report(device):
    free, total = torch.cuda.mem_get_info(device)
    return {"rank": dist.get_rank(), "device": device.index, "name": torch.cuda.get_device_name(device),
            "compute_capability": torch.cuda.get_device_capability(device), "total_bytes": total, "free_bytes": free,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def gather_gpus(device):
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, gpu_report(device))
    return reports


def preflight(device, strategy):
    dist.init_process_group("nccl", timeout=timedelta(minutes=5), device_id=device)
    runtime = {"cuda_build": torch.version.cuda, "nccl": torch.cuda.nccl.version(), "backend": dist.get_backend()}
    if strategy.startswith("zero"):
        import deepspeed

        deepspeed.init_distributed(dist_backend="nccl")
        runtime.update(deepspeed_diagnostics(deepspeed))
    value = torch.eye(8, dtype=torch.bfloat16, device=device)
    if not torch.equal(value @ value, value):
        raise RuntimeError(f"BF16 probe failed on {device}.")
    parameter = torch.nn.Parameter(torch.ones(8, device=device))
    parameter.grad = torch.ones_like(parameter)
    torch.optim.AdamW([parameter], lr=0.01, fused=True).step()
    if not torch.isfinite(parameter).all() or torch.equal(parameter, parameter.grad):
        raise RuntimeError(f"PyTorch Fused AdamW probe failed on {device}.")
    total = collective_probe(device)
    reports = gather_gpus(device)
    if dist.get_rank() == 0:
        print(json.dumps({"strategy": strategy, **runtime, "all_reduce_sum": total, "gpus": reports}, indent=2))
    dist.destroy_process_group()


def inspect_full_model(model):
    if getattr(model, "is_quantized", False) or getattr(model, "quantization_method", None) is not None:
        raise RuntimeError("EXP002 requires an unquantized base.")
    groups = {"vision": [], "projector": [], "language": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            raise RuntimeError(f"Unexpected frozen parameter: {name}")
        if name.startswith(("model.visual.merger.", "model.visual.deepstack_merger_list.")):
            group = "projector"
        elif name.startswith("model.visual."):
            group = "vision"
        elif name.startswith(("model.language_model.", "lm_head.")):
            group = "language"
        else:
            raise RuntimeError(f"Unexpected Qwen3-VL parameter path: {name}")
        groups[group].append((name, param))
    if not all(groups.values()):
        raise RuntimeError("Vision, projector and language parameters must all participate.")
    return groups


def param_size(entry):
    _, param = entry
    return getattr(param, "ds_numel", param.numel())


class FullChecks(TrainerCallback):
    def __init__(self, device, strategy, smoke, start_step, end_step):
        self.device = device
        self.strategy = strategy
        self.smoke = smoke
        self.start_step = start_step
        self.end_step = end_step
        self.losses = []
        self.micro_steps = 0
        self.verified_updates = []

    def probe(self, param):
        if self.strategy.startswith("zero"):
            from deepspeed.utils import safe_get_full_fp32_param

            value = safe_get_full_fp32_param(param)
            if value is None:
                raise RuntimeError("Could not inspect the ZeRO master parameter.")
        else:
            value = param.detach()
        return value.flatten()[:4096].detach().cpu().clone()

    def on_train_begin(self, args, state, control, model, train_dataloader, **kwargs):
        if not args.bf16 or not model.is_gradient_checkpointing:
            raise RuntimeError("Expected BF16 training and gradient checkpointing.")
        self.global_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps * args.world_size
        self.world_size = args.world_size
        self.micro_batch = args.per_device_train_batch_size
        self.accumulation = args.gradient_accumulation_steps
        if state.global_step != self.start_step or state.max_steps != self.end_step:
            raise RuntimeError(f"Unexpected optimizer step plan: {state.global_step} → {state.max_steps}.")
        if self.smoke and len(train_dataloader) != 2 * self.accumulation:
            raise RuntimeError("Smoke loader must provide exactly two full effective batches.")
        self.collective_sum = collective_probe(self.device)
        groups = inspect_full_model(model)
        self.counts = {key: sum(map(param_size, entries)) for key, entries in groups.items()}
        self.dtypes = sorted({str(param.dtype) for entries in groups.values() for _, param in entries})
        if self.smoke:
            self.probes = {}
            for key, entries in groups.items():
                name, param = min(entries, key=param_size)
                self.probes[key] = (name, param, self.probe(param))
        if state.is_world_process_zero:
            print(f"EXP002 trainable parameters {self.counts}, global batch {self.global_batch}, "
                  f"optimizer steps {self.start_step} → {self.end_step}.", flush=True)
        torch.cuda.synchronize(self.device)
        self.started = perf_counter()

    def on_substep_end(self, args, state, control, **kwargs):
        self.micro_steps += 1

    def on_step_end(self, args, state, control, **kwargs):
        self.micro_steps += 1
        if self.smoke:
            for key, (name, param, initial) in self.probes.items():
                updated = self.probe(param)
                if torch.equal(initial, updated) or not torch.isfinite(updated).all():
                    raise RuntimeError(f"No finite optimizer update at step {state.global_step} for {key}: {name}")
                self.probes[key] = (name, param, updated)
            self.verified_updates.append(state.global_step)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and ("loss" in logs or "eval_loss" in logs):
            self.losses.append({"step": state.global_step, **logs})

    def on_train_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize(self.device)
        if state.global_step != self.end_step:
            raise RuntimeError(f"Training stopped at step {state.global_step}, expected {self.end_step}.")
        self.elapsed = perf_counter() - self.started
        self.steps = state.global_step - self.start_step

    def report(self):
        torch.cuda.synchronize(self.device)
        times = torch.tensor(self.elapsed, dtype=torch.float64, device=self.device)
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        seconds = times.item()
        if self.smoke:
            training = [log for log in self.losses if "loss" in log]
            validation = [log["eval_loss"] for log in self.losses if "eval_loss" in log]
            values = [value for log in training for value in (log["loss"], log.get("grad_norm", 0))]
            if (self.micro_steps != self.accumulation * self.steps or len(training) != self.steps
                    or self.verified_updates != list(range(self.start_step + 1, self.end_step + 1))
                    or not validation or not all(math.isfinite(value) and value > 0 for value in values + validation)):
                raise RuntimeError(f"Invalid smoke batch, gradient or loss history: {self.losses}")
        return {"trainable_parameters": sum(self.counts.values()), "trainable_by_component": self.counts,
                "parameter_dtypes": self.dtypes, "global_batch_size": self.global_batch,
                "gradient_accumulation_steps": self.accumulation, "nccl_all_reduce_sum": self.collective_sum,
                "start_step": self.start_step, "end_step": self.end_step, "optimizer_steps": self.steps,
                "micro_batches_per_rank": self.micro_steps, "train_wall_seconds": seconds,
                "train_samples_per_second": self.micro_steps * self.micro_batch * self.world_size / max(seconds, 1e-9),
                "cuda_build": torch.version.cuda, "nccl_version": torch.cuda.nccl.version(),
                "gpus": gather_gpus(self.device), "verified_optimizer_updates": self.verified_updates,
                "updated_parameter_probes": {key: entry[0] for key, entry in self.probes.items()} if self.smoke else {},
                "loss_history": self.losses}


def run_training(device, strategy, snapshot, report, start_step, end_step):
    from llamafactory.hparams import get_train_args
    from llamafactory.train.callbacks import LogCallback
    from llamafactory.train.sft.workflow import run_sft

    from .exp001 import write_json

    torch.cuda.reset_peak_memory_stats(device)
    config = yaml.safe_load(snapshot.read_text())
    register_template()
    args = get_train_args(config)
    checks = FullChecks(device, strategy, config.get("max_steps", -1) > 0, start_step, end_step)
    # Use the stock SFT workflow while retaining the process group for the final telemetry collective.
    run_sft(*args, callbacks=[checks, LogCallback()])
    resources = checks.report()
    if args[2].deepspeed:
        resources["deepspeed_config"] = args[2].hf_deepspeed_config.config
    if dist.get_rank() == 0:
        resources["driver_gpus"] = driver_report()
        resources["torch_arch_list"] = torch.cuda.get_arch_list()
        write_json(report, resources)
    dist.destroy_process_group()


@record
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pre = modes.add_parser("preflight")
    pre.add_argument("strategy")
    train = modes.add_parser("train")
    train.add_argument("snapshot", type=Path)
    train.add_argument("report", type=Path)
    train.add_argument("strategy")
    train.add_argument("start_step", type=int)
    train.add_argument("end_step", type=int)
    args = parser.parse_args()
    if args.mode == "preflight" and int(os.environ["RANK"]) == 0:
        print(json.dumps({"driver_gpus": driver_report(), "torch_cuda_build": torch.version.cuda,
                          "torch_arch_list": torch.cuda.get_arch_list()}), flush=True)
    device = set_device()
    try:
        if args.mode == "preflight":
            preflight(device, args.strategy)
        else:
            run_training(device, args.strategy, args.snapshot, args.report, args.start_step, args.end_step)
    except Exception:
        # A failed rank must not enter another collective while torchrun stops its peers.
        print(f"Rank {os.environ['RANK']} failed on {device}. "
              f"CUDA peak allocated={torch.cuda.max_memory_allocated(device)}, "
              f"reserved={torch.cuda.max_memory_reserved(device)}.", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
