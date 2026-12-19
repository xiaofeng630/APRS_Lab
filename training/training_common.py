"""Shared LLaMA-Factory launch, resume and smoke-test checks."""

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from transformers import TrainerCallback

from data_builder.action_control import CONTROL_NAME, restore_control
from models.actions import parse_action

from .runtime import (
    APRS_SMALL_FOV_EXPERIMENTS,
    APRS_SPATIAL_SFT_CONFIG,
    DOG_LORA_EXPERIMENTS,
    EXP003_CONFIG,
    EXP003_SMOKE_ALPHA,
    EXP005_CONFIG,
    EXP015_CONFIG,
    HOS_FOV_LORA_EXPERIMENTS,
    LORA_EXPERIMENTS,
    load_config,
    register_template,
)

SPATIAL_TARGET = re.compile(
    r"<reasoning>\n(?P<reasoning>.+?)\n</reasoning>\n\n<answer>\n(?P<action>[^\n]+)\n</answer>",
    re.DOTALL,
)


def inspect_parameters(model):
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if not parameters or any(".language_model." not in name or ".lora_" not in name for name in parameters):
        raise RuntimeError("Expected trainable LoRA parameters in the language model only.")
    return parameters


class TrainingChecks(TrainerCallback):
    def __init__(self, smoke, inspect_base, config, *, experiment_id=None):
        self.smoke = smoke
        self.inspect_base = inspect_base
        self.cutoff_len = config["cutoff_len"]
        self.expect_eval = config["do_eval"]
        self.spatial = config["dataset"] == "spatial_reasoning_train"
        self.spatial_choices = config["dataset"] == "spatial_sft_v1_train"
        self.answers = Counter()
        self.actions = Counter()
        self.sequence_lengths = set()
        self.visual_tokens = set()
        self.losses = []
        self.experiment_id = experiment_id
        self.detailed = experiment_id == "EXP003" or experiment_id in DOG_LORA_EXPERIMENTS.values()
        self.measure_steps = self.detailed or self.spatial_choices or (smoke and experiment_id == "EXP016")
        self.gpu_memory = None
        self.phase_memory = {}
        self.config = config
        self.model_memory = {}
        self.steps = []
        self.sequences = {"train": Counter(), "eval": Counter()}

    def on_init_end(self, args, state, control, model, **kwargs):
        if self.detailed:
            if args.deepspeed or args.fsdp or any(param.device != args.device for param in model.parameters()):
                raise RuntimeError(f"{self.experiment_id} requires all parameters on one CUDA device with no DeepSpeed or FSDP.")
            torch.cuda.synchronize()
            self.model_memory = {"model_loaded_allocated_bytes": torch.cuda.memory_allocated(),
                                 "model_loaded_reserved_bytes": torch.cuda.memory_reserved()}

    def on_train_begin(self, args, state, control, model, processing_class, **kwargs):
        parameters = inspect_parameters(model)
        self.base_report = self.inspect_base(model)
        self.trainable = sum(param.numel() for param in parameters.values())
        if self.experiment_id or self.spatial_choices:
            lora = model.peft_config["default"]
            targets = Counter(name.split(".lora_")[0].rsplit(".", 1)[-1] for name in parameters)
            expected = {name: 2 * model.config.text_config.num_hidden_layers
                        for name in self.config["lora_target"].split(",")}
            if (targets != expected or lora.r != self.config["lora_rank"]
                    or lora.lora_alpha != self.config["lora_alpha"]
                    or lora.lora_dropout != self.config["lora_dropout"] or not model.is_gradient_checkpointing):
                raise RuntimeError("Model does not match the expected LoRA or checkpointing settings.")
            self.base_report.update(total_parameters=sum(param.numel() for param in model.parameters()),
                                    trainable_tensors_by_target=targets, gradient_checkpointing=True)
        if self.detailed:
            self.base_report.update(self.model_memory,
                                    trainable_parameter_ratio=self.trainable / self.base_report["total_parameters"],
                                    trainable_parameter_dtypes=sorted({str(param.dtype) for param in parameters.values()}))
        print(f"Verified {self.trainable:,} trainable language LoRA parameters. Base: {self.base_report}",
              flush=True)
        if not self.smoke:
            return
        if self.spatial_choices:
            optimizer = kwargs["optimizer"]
            optimizer = getattr(optimizer, "optimizer", optimizer)
            from bitsandbytes.optim import AdamW8bit, AdamW

            if not isinstance(optimizer, (AdamW8bit, AdamW)) or optimizer.args.optim_bits != 8:
                raise RuntimeError("Expected bitsandbytes 8-bit AdamW.")
            self.base_report["optimizer"] = args.optim.value
        if self.gpu_memory:
            torch.cuda.reset_peak_memory_stats()
            self.gpu_memory.sample("train")
        self.start_step = state.global_step
        self.initial = {name: param.detach().cpu().clone() for name, param in parameters.items() if ".lora_B." in name}
        if self.measure_steps:
            self.probe_name = next(iter(self.initial))
            self.probe_before_step = self.initial[self.probe_name]
        self.tokenizer = getattr(processing_class, "tokenizer", processing_class)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.hook = model.register_forward_pre_hook(self.check_batch, with_kwargs=True)

    def check_batch(self, model, positional, batch):
        grid = batch["image_grid_thw"]
        image_counts = (grid.prod(dim=-1) // model.config.vision_config.spatial_merge_size**2).tolist()
        images_per_sample = 1 if self.spatial_choices else 2
        if len(image_counts) != images_per_sample * len(batch["input_ids"]):
            raise RuntimeError(f"Expected {images_per_sample} image grids per sample.")
        phase = "train" if model.training else "eval"
        if self.gpu_memory and phase == "eval" and not self.sequences["eval"]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.gpu_memory.sample("eval")
        if self.measure_steps and model.training:
            self.step_microbatches += 1
        for index, (input_ids, labels, mask) in enumerate(zip(
            batch["input_ids"], batch["labels"], batch["attention_mask"], strict=True,
        )):
            active = mask.bool()
            if (labels[~active] != -100).any():
                raise RuntimeError("Padding must not participate in the loss.")
            start = images_per_sample * index
            counts = tuple(image_counts[start:start + images_per_sample])
            if self.detailed:
                self.sequences[phase][(int(active.sum()), *counts)] += 1
            self.check_sequence(input_ids[active], labels[active], counts)

    def check_sequence(self, input_ids, labels, counts):
        if len(input_ids) >= self.cutoff_len:
            raise RuntimeError("Sequence reached cutoff_len and may be truncated.")
        if sum(counts) != int((input_ids == self.image_token_id).sum()):
            raise RuntimeError("Image grids must match their expanded sequence tokens.")
        supervised = labels != -100
        if int(supervised.sum()) < 2 or not torch.equal(input_ids[supervised], labels[supervised]):
            raise RuntimeError("Assistant labels do not match input tokens.")
        first = int(supervised.nonzero()[0].item())
        if (input_ids[supervised] == self.image_token_id).any() or not supervised[first:].all():
            raise RuntimeError("Expected one complete supervised assistant suffix without visual tokens.")
        prefix = self.tokenizer.decode(input_ids[max(0, first - 8):first], skip_special_tokens=False)
        if not prefix.endswith("<|im_start|>assistant\n"):
            raise RuntimeError("Loss must start immediately after the assistant delimiter.")
        target = self.tokenizer.decode(labels[supervised], skip_special_tokens=False)
        if not target.endswith("<|im_end|>"):
            raise RuntimeError("Assistant target is missing its end-of-turn token.")
        target = target.removesuffix("<|im_end|>")
        if self.spatial:
            match = SPATIAL_TARGET.fullmatch(target)
            if not match or not match["reasoning"].strip() or re.search(r"</?(?:reasoning|answer)\b", match["reasoning"]):
                raise RuntimeError("Expected complete supervised reasoning and answer blocks.")
            target = match["action"]
        if self.spatial_choices:
            if target not in ("1", "2", "3", "4", "5"):
                raise RuntimeError("Expected a supervised answer consisting of one option number.")
            self.answers[target] += 1
        else:
            action = parse_action(target)
            self.actions[action["action"]] += 1
        self.visual_tokens.add(counts)
        self.sequence_lengths.add(len(input_ids))

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.smoke and logs and ("loss" in logs or "eval_loss" in logs or "train_runtime" in logs):
            self.losses.append({"step": state.global_step, **logs})

    def on_step_begin(self, args, state, control, **kwargs):
        if self.measure_steps and self.smoke:
            self.step_microbatches = 0
            torch.cuda.synchronize()
            self.step_started_at = perf_counter()

    def on_step_end(self, args, state, control, model, **kwargs):
        if self.measure_steps and self.smoke:
            torch.cuda.synchronize()
            seconds = round(perf_counter() - self.step_started_at, 3)
            after = model.get_parameter(self.probe_name).detach().cpu()
            changed = not torch.equal(self.probe_before_step, after)
            self.probe_before_step = after
            self.steps.append({"step": state.global_step, "seconds": seconds,
                               "microbatches": self.step_microbatches, "probe_weight_updated": changed})
            if self.step_microbatches != args.gradient_accumulation_steps or not changed:
                raise RuntimeError(f"Incomplete optimizer update: {self.steps[-1]}")
            if self.gpu_memory:
                self.record_peak("train")

    def on_evaluate(self, args, state, control, **kwargs):
        if self.gpu_memory:
            torch.cuda.synchronize()
            self.record_peak("eval")

    def record_peak(self, phase):
        self.phase_memory[phase] = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        self.gpu_memory.sample(phase)

    def gpu_metrics(self):
        if not self.gpu_memory:
            return {}
        return {"environment": self.gpu_memory.environment, "phase_torch_memory": self.phase_memory,
                "phase_nvml_memory": self.gpu_memory.snapshot()}

    def on_train_end(self, args, state, control, model, **kwargs):
        if not self.smoke:
            return
        if not self.detailed:
            self.hook.remove()
        self.final_step = state.global_step
        self.changed = sum(not torch.equal(self.initial[name], param.detach().cpu())
                           for name, param in model.named_parameters() if name in self.initial)

    def detailed_metrics(self):
        return {
            "experiment_id": self.experiment_id,
            "lora_rank": self.config["lora_rank"],
            "lora_alpha": self.config["lora_alpha"],
            "optimizer_step_timings": self.steps,
            "weight_update_probe": getattr(self, "probe_name", None),
            "cutoff_len": self.cutoff_len,
            "sequences": {
                phase: [{"input_tokens": length, "rgb_tokens": rgb, "egosphere_tokens": ego,
                         "samples": n, "at_cutoff": length >= self.cutoff_len}
                        for (length, rgb, ego), n in sorted(counts.items())]
                for phase, counts in self.sequences.items()
            },
        }

    def write_report(self, output_dir, started_at):
        torch.cuda.synchronize()
        report = {
            "gpu": torch.cuda.get_device_name(),
            "versions": {name: version(name) for name in
                         ("llamafactory", "torch", "transformers", "accelerate", "peft", "bitsandbytes")},
            "start_step": self.start_step,
            "end_step": self.final_step,
            "optimizer_steps": self.final_step - self.start_step,
            "trainable_parameters": self.trainable,
            **self.base_report,
            "run_wall_seconds": round(perf_counter() - started_at, 3),
            "updated_lora_b_tensors": self.changed,
            "visual_tokens_rgb_egosphere": sorted(self.visual_tokens),
            "sequence_length_range": [min(self.sequence_lengths), max(self.sequence_lengths)],
            "checked_actions_including_eval": self.actions,
            "loss_history": self.losses,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        if self.gpu_memory:
            report.update(self.gpu_metrics())
            for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                report[key] = max(values[key] for values in self.phase_memory.values())
        if self.experiment_id == "EXP016":
            report["optimizer_step_timings"] = self.steps
            report["microbatches_per_second"] = (
                sum(step["microbatches"] for step in self.steps) / sum(step["seconds"] for step in self.steps))
        train_losses = [log["loss"] for log in self.losses if "loss" in log]
        eval_losses = [log["eval_loss"] for log in self.losses if "eval_loss" in log]
        grads = [log.get("grad_norm", 0) for log in self.losses if "loss" in log]
        if self.spatial_choices:
            report.pop("checked_actions_including_eval")
            report.pop("visual_tokens_rgb_egosphere")
            seconds = sum(step["seconds"] for step in self.steps)
            report.update(experiment_id="EXP014", status="passed",
                          answers_checked=self.answers, visual_tokens=sorted(self.visual_tokens),
                          optimizer_step_timings=self.steps, mean_seconds_per_step=seconds / len(self.steps),
                          microbatches_per_second=sum(self.answers.values()) / seconds)
            targets_valid = (self.final_step - self.start_step == self.config["max_steps"]
                             and len(self.steps) == self.config["max_steps"])
        else:
            targets_valid = set(self.actions) == {"move", "stop"}
        if (not self.changed or not targets_valid
                or len(train_losses) != self.final_step - self.start_step
                or bool(eval_losses) != self.expect_eval
                or not all(math.isfinite(value) and value > 0 for value in train_losses + eval_losses + grads)):
            raise RuntimeError(f"Smoke checks failed: {report}")
        if self.detailed:
            from .exp001 import complete_checkpoint

            self.hook.remove()
            output = Path(output_dir)
            if (self.start_step != 0 or self.final_step != 2 or len(self.steps) != 2
                    or sum(self.sequences["eval"].values()) != self.config["max_samples"]
                    or not all(complete_checkpoint(output / f"checkpoint-{step}") for step in (1, 2))):
                raise RuntimeError(f"{self.experiment_id} requires two complete updates, saved checkpoints and validation.")
            report.update(self.detailed_metrics(), status="passed", truncated_samples=0)
            gc.collect()
        if self.experiment_id in APRS_SMALL_FOV_EXPERIMENTS.values():
            report.update(status="training_passed", training_pid=os.getpid())
        elif self.experiment_id:
            from .exp001 import verify_saved_adapter

            if self.gpu_memory:
                self.gpu_memory.sample("adapter_reload")
            report.update(verify_saved_adapter(self.config, Path(output_dir)))
        (Path(output_dir) / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


def run_training(default_config, *, entrypoint, inspect_base, extra_configs=()):
    parser = argparse.ArgumentParser(description="Run SFT or the selected configuration’s smoke test.")
    modes = ("train", "smoke", "prepare") if LORA_EXPERIMENTS.keys() & set(extra_configs) else ("train", "smoke")
    parser.add_argument("mode", choices=modes, nargs="?", default="train")
    if extra_configs:
        parser.add_argument("--config", choices=(default_config, *extra_configs), default=default_config)
    if EXP003_CONFIG in extra_configs:
        parser.add_argument("--lora-rank", type=int, choices=EXP003_SMOKE_ALPHA, help="EXP003 smoke rank")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    name = getattr(args, "config", default_config)
    experiment_id = LORA_EXPERIMENTS.get(name)
    spatial_choices = name == APRS_SPATIAL_SFT_CONFIG
    exp003 = name == EXP003_CONFIG
    dog = name in DOG_LORA_EXPERIMENTS
    detailed = exp003 or dog
    fov = name in HOS_FOV_LORA_EXPERIMENTS
    aprs = name in APRS_SMALL_FOV_EXPERIMENTS
    smoke = args.mode == "smoke"
    rank = getattr(args, "lora_rank", None)
    if rank is not None and not (exp003 and smoke):
        parser.error("--lora-rank requires EXP003 smoke mode")
    if (detailed or aprs or spatial_choices) and smoke and args.resume:
        parser.error(f"{experiment_id or name} smoke requires a fresh run to verify optimizer updates")
    config = load_config(name)
    if name == EXP015_CONFIG:
        from .exp015 import ContinuationChecks, audit_inputs

        checks_type = ContinuationChecks
        if "LOCAL_RANK" in os.environ or args.mode == "prepare":
            audit_inputs(config)
    else:
        checks_type = TrainingChecks
    if dog and ((config["dataset"], config["eval_dataset"]) != ("dog_train", "dog_val")
                or config.get("do_predict") or config.get("adapter_name_or_path") or config.get("quantization_bit")):
        parser.error(f"{experiment_id} requires Dog train/val and the unquantized base model without a preloaded adapter")
    if args.mode == "prepare":
        if not experiment_id or args.output_dir or args.resume:
            parser.error("prepare requires a LoRA experiment config and no output or resume override")
        from .exp001 import prepare

        prepare(config, experiment_id=experiment_id)
        return
    if experiment_id and not smoke and args.output_dir:
        parser.error(f"{experiment_id} formal runs use the fixed experiment directory")
    if (detailed or fov or aprs or spatial_choices) and any(os.getenv(f"ACCELERATE_USE_{backend}", "false").lower() == "true"
                                         for backend in ("DEEPSPEED", "FSDP")):
        parser.error(f"{experiment_id or name} requires DeepSpeed and FSDP to be disabled")
    if "LOCAL_RANK" not in os.environ:
        # LLaMA-Factory expects the distributed launcher even on a single GPU.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc_per_node=1", "--module", entrypoint, *sys.argv[1:]]
        if aprs:
            result = subprocess.run(command, check=False)
            if result.returncode:
                raise SystemExit(result.returncode)
            root = Path(config["output_dir"])
            adapter = (args.output_dir or root.with_name(f"{root.name}-smoke")) if smoke else root / "final_adapter"
            verify = [sys.executable, "-m", "training.verify_aprs_small_fov", str(adapter), "--config", name]
            if smoke:
                verify.append("--smoke")
            os.execv(sys.executable, verify)
        os.execv(sys.executable, command)
    started_at = perf_counter()
    from llamafactory.train.tuner import run_exp

    register_template()
    if (spatial_choices or experiment_id and (detailed or aprs or not smoke)) and os.environ.get("WORLD_SIZE") != "1":
        parser.error(f"{experiment_id or name} uses one GPU")
    if ((detailed or fov or aprs or spatial_choices)
            and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False))):
        parser.error(f"{experiment_id or name} requires a CUDA GPU with native BF16 support")
    if experiment_id and not smoke:
        from .exp001 import run_formal

        checks = checks_type(False, inspect_base, config, experiment_id=experiment_id)
        run_formal(config, args.resume, checks, run_exp, experiment_id=experiment_id)
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable. Check NVIDIA device access with nvidia-smi.")
    torch.cuda.reset_peak_memory_stats()
    formal_dirs = [Path(load_config(item)["output_dir"]).resolve() for item in LORA_EXPERIMENTS]
    spatial_formal_dir = Path(load_config(APRS_SPATIAL_SFT_CONFIG)["output_dir"]).resolve()
    if smoke or not spatial_choices:
        formal_dirs.append(spatial_formal_dir)
    if smoke and name == EXP015_CONFIG:
        root = Path(config["output_dir"])
        # Preserve the full schedule and warmup. A callback stops after update five.
        config.update(output_dir=str(root.with_name(f"{root.name}-smoke")),
                      logging_steps=1, logging_nan_inf_filter=False)
    elif smoke:
        output = Path(config["output_dir"])
        if exp003:
            rank = rank or config["lora_rank"]
            config.update(lora_rank=rank, lora_alpha=EXP003_SMOKE_ALPHA[rank])
            output = output.with_name(f"{output.name.rsplit('_r', 1)[0]}_r{rank}")
        config.update(output_dir=str(output.with_name(f"{output.name}-smoke")),
                      max_samples=16, max_steps=2, logging_steps=1, logging_nan_inf_filter=False,
                      save_strategy="steps", save_steps=1,
                      preprocessing_num_workers=1, plot_loss=False, warmup_ratio=0.0)
        if spatial_choices:
            config.update(max_steps=5, max_samples=None, do_eval=False, eval_dataset=None,
                          eval_strategy="no", save_strategy="no", save_steps=500)
        elif detailed:
            # LLaMA-Factory runs the final evaluation after saving the adapter.
            config["eval_strategy"] = "no"
        elif config["do_eval"]:
            config.update(eval_strategy="steps", eval_steps=2)
    if args.output_dir:
        config["output_dir"] = str(args.output_dir.resolve())
    output = Path(config["output_dir"]).resolve()
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in formal_dirs):
        parser.error("LoRA formal outputs are reserved for the formal training mode")
    if experiment_id and output.exists() and any(output.iterdir()):
        parser.error(f"{experiment_id} smoke runs require a separate empty output directory")
    if args.resume:
        checkpoint = args.resume.resolve()
        if any(checkpoint.is_relative_to(path) for path in formal_dirs):
            parser.error("LoRA formal checkpoints can only resume the formal experiment")
        if not all((checkpoint / name).is_file() for name in
                   ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")):
            parser.error(f"incomplete checkpoint: {checkpoint}")
        config["resume_from_checkpoint"] = str(checkpoint)
    elif Path(config["output_dir"]).exists() and any(Path(config["output_dir"]).iterdir()):
        parser.error("output already contains files; use --resume or choose an empty --output-dir")
    checks = checks_type(smoke, inspect_base, config, experiment_id=experiment_id)
    if config["dataset"] == CONTROL_NAME:
        with TemporaryDirectory(prefix="aprs-action-200-") as directory:
            restore_control(Path(directory), Path(config["dataset_dir"]) / "hos_train.jsonl")
            run_exp({**config, "dataset_dir": directory, "media_dir": directory}, callbacks=[checks])
    elif (spatial_choices or name == EXP015_CONFIG) and smoke:
        from .exp004 import GpuMemory

        output.mkdir(parents=True, exist_ok=True)
        (output / "smoke_config.json").write_text(json.dumps(config, indent=2) + "\n")
        with GpuMemory() as checks.gpu_memory:
            run_exp(config, callbacks=[checks])
            checks.write_report(config["output_dir"], started_at)
        return
    elif detailed:
        from .exp001 import capture_log, write_json

        output.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            try:
                if dog:
                    from .exp004 import GpuMemory, select_smoke_data

                    stack.enter_context(capture_log(output / "smoke.log"))
                    directory = stack.enter_context(TemporaryDirectory(prefix=f"aprs-{experiment_id.lower()}-smoke-"))
                    config = select_smoke_data(config, Path(directory), output, overlay=name == EXP005_CONFIG)
                    checks.gpu_memory = stack.enter_context(GpuMemory())
                    torch.cuda.reset_peak_memory_stats()
                with (output / "smoke_config.json").open("x") as file:
                    json.dump(config, file, indent=2)
                run_exp(config, callbacks=[checks])
                checks.write_report(config["output_dir"], started_at)
            except Exception as error:
                write_json(output / "smoke_report.json", {
                    **checks.detailed_metrics(), **getattr(checks, "base_report", {}), **checks.model_memory,
                    **checks.gpu_metrics(),
                    "status": "failed", "error": f"{type(error).__name__}: {error}", "loss_history": checks.losses,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                })
                raise
        return
    else:
        run_exp(config, callbacks=[checks])
    if smoke:
        checks.write_report(config["output_dir"], started_at)
