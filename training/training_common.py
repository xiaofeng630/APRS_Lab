"""Shared LLaMA-Factory launch, resume and smoke-test checks."""

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from transformers import TrainerCallback

from data_builder.action_control import CONTROL_NAME, restore_control
from models.actions import parse_action
from .runtime import EXP001_CONFIG, load_config, register_template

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
    def __init__(self, smoke, inspect_base, config, *, exp001=False):
        self.smoke = smoke
        self.inspect_base = inspect_base
        self.cutoff_len = config["cutoff_len"]
        self.expect_eval = config["do_eval"]
        self.spatial = config["dataset"] == "spatial_reasoning_train"
        self.actions = Counter()
        self.sequence_lengths = set()
        self.visual_tokens = set()
        self.losses = []
        self.exp001 = exp001
        self.config = config

    def on_train_begin(self, args, state, control, model, processing_class, **kwargs):
        parameters = inspect_parameters(model)
        self.base_report = self.inspect_base(model)
        self.trainable = sum(param.numel() for param in parameters.values())
        if self.exp001:
            lora = model.peft_config["default"]
            targets = Counter(name.split(".lora_")[0].rsplit(".", 1)[-1] for name in parameters)
            expected = {name: 2 * model.config.text_config.num_hidden_layers
                        for name in self.config["lora_target"].split(",")}
            if (targets != expected or lora.r != self.config["lora_rank"]
                    or lora.lora_alpha != self.config["lora_alpha"]
                    or lora.lora_dropout != self.config["lora_dropout"] or not model.is_gradient_checkpointing):
                raise RuntimeError("EXP001 model does not match the expected LoRA or checkpointing settings.")
            self.base_report.update(total_parameters=sum(param.numel() for param in model.parameters()),
                                    trainable_tensors_by_target=targets, gradient_checkpointing=True)
        print(f"Verified {self.trainable:,} trainable language LoRA parameters. Base: {self.base_report}",
              flush=True)
        if not self.smoke:
            return
        self.start_step = state.global_step
        self.initial = {name: param.detach().cpu().clone() for name, param in parameters.items() if ".lora_B." in name}
        self.tokenizer = getattr(processing_class, "tokenizer", processing_class)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.hook = model.register_forward_pre_hook(self.check_batch, with_kwargs=True)

    def check_batch(self, model, positional, batch):
        grid = batch["image_grid_thw"]
        image_counts = (grid.prod(dim=-1) // model.config.vision_config.spatial_merge_size**2).tolist()
        if len(image_counts) != 2 * len(batch["input_ids"]):
            raise RuntimeError("Expected two image grids per sample.")
        for index, (input_ids, labels, mask) in enumerate(zip(
            batch["input_ids"], batch["labels"], batch["attention_mask"], strict=True,
        )):
            active = mask.bool()
            if (labels[~active] != -100).any():
                raise RuntimeError("Padding must not participate in the loss.")
            counts = tuple(image_counts[2 * index:2 * index + 2])
            self.check_sequence(input_ids[active], labels[active], counts)

    def check_sequence(self, input_ids, labels, counts):
        if len(input_ids) >= self.cutoff_len:
            raise RuntimeError("Sequence reached cutoff_len and may be truncated.")
        if sum(counts) != int((input_ids == self.image_token_id).sum()):
            raise RuntimeError("Two image grids must match their expanded sequence tokens.")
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
        action = parse_action(target)
        self.actions[action["action"]] += 1
        self.visual_tokens.add(counts)
        self.sequence_lengths.add(len(input_ids))

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.smoke and logs and ("loss" in logs or "eval_loss" in logs or "train_runtime" in logs):
            self.losses.append({"step": state.global_step, **logs})

    def on_train_end(self, args, state, control, model, **kwargs):
        if not self.smoke:
            return
        self.hook.remove()
        self.final_step = state.global_step
        self.changed = sum(not torch.equal(self.initial[name], param.detach().cpu())
                           for name, param in model.named_parameters() if name in self.initial)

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
        train_losses = [log["loss"] for log in self.losses if "loss" in log]
        eval_losses = [log["eval_loss"] for log in self.losses if "eval_loss" in log]
        grads = [log.get("grad_norm", 0) for log in self.losses if "loss" in log]
        if (not self.changed or set(self.actions) != {"move", "stop"}
                or len(train_losses) != self.final_step - self.start_step
                or bool(eval_losses) != self.expect_eval
                or not all(math.isfinite(value) and value > 0 for value in train_losses + eval_losses + grads)):
            raise RuntimeError(f"Smoke checks failed: {report}")
        if self.exp001:
            from .exp001 import verify_saved_adapter

            report.update(verify_saved_adapter(self.config, Path(output_dir)))
        (Path(output_dir) / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


def run_training(default_config, *, entrypoint, inspect_base, extra_configs=()):
    parser = argparse.ArgumentParser(description="Run SFT or a two-step smoke test.")
    modes = ("train", "smoke", "prepare") if EXP001_CONFIG in extra_configs else ("train", "smoke")
    parser.add_argument("mode", choices=modes, nargs="?", default="train")
    if extra_configs:
        parser.add_argument("--config", choices=(default_config, *extra_configs), default=default_config)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    name = getattr(args, "config", default_config)
    exp001 = name == EXP001_CONFIG
    config = load_config(name)
    if args.mode == "prepare":
        if not exp001 or args.output_dir or args.resume:
            parser.error("prepare requires the EXP001 config and no output or resume override")
        from .exp001 import prepare

        prepare(config)
        return
    if exp001 and args.mode == "train" and args.output_dir:
        parser.error("EXP001 formal runs use the fixed experiment directory")
    if "LOCAL_RANK" not in os.environ:
        # LLaMA-Factory expects the distributed launcher even on a single GPU.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run",
                                "--standalone", "--nproc_per_node=1",
                                "--module", entrypoint, *sys.argv[1:]])
    started_at = perf_counter()
    from llamafactory.train.tuner import run_exp

    register_template()
    smoke = args.mode == "smoke"
    if exp001 and not smoke:
        from .exp001 import run_formal

        if os.environ.get("WORLD_SIZE") != "1":
            parser.error("EXP001 uses one GPU")
        run_formal(config, args.resume, TrainingChecks(False, inspect_base, config, exp001=True), run_exp)
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable. Check NVIDIA device access with nvidia-smi.")
    torch.cuda.reset_peak_memory_stats()
    formal_dir = Path(load_config(EXP001_CONFIG)["output_dir"]).resolve()
    if smoke:
        output = Path(config["output_dir"])
        config.update(output_dir=str(output.with_name(f"{output.name}-smoke")),
                      max_samples=16, max_steps=2, logging_steps=1, logging_nan_inf_filter=False,
                      save_strategy="steps", save_steps=1,
                      preprocessing_num_workers=1, plot_loss=False, warmup_ratio=0.0)
        if config["do_eval"]:
            config.update(eval_strategy="steps", eval_steps=2)
    if args.output_dir:
        config["output_dir"] = str(args.output_dir.resolve())
    output = Path(config["output_dir"]).resolve()
    if output.is_relative_to(formal_dir) or formal_dir.is_relative_to(output):
        parser.error("EXP001 formal outputs are reserved for the formal training mode")
    if exp001 and output.exists() and any(output.iterdir()):
        parser.error("EXP001 smoke runs require a separate empty output directory")
    if args.resume:
        checkpoint = args.resume.resolve()
        if checkpoint.is_relative_to(formal_dir):
            parser.error("EXP001 formal checkpoints can only resume the formal experiment")
        if not all((checkpoint / name).is_file() for name in
                   ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")):
            parser.error(f"incomplete checkpoint: {checkpoint}")
        config["resume_from_checkpoint"] = str(checkpoint)
    elif Path(config["output_dir"]).exists() and any(Path(config["output_dir"]).iterdir()):
        parser.error("output already contains files; use --resume or choose an empty --output-dir")
    checks = TrainingChecks(smoke, inspect_base, config, exp001=exp001)
    if config["dataset"] == CONTROL_NAME:
        with TemporaryDirectory(prefix="aprs-action-200-") as directory:
            restore_control(Path(directory), Path(config["dataset_dir"]) / "hos_train.jsonl")
            run_exp({**config, "dataset_dir": directory, "media_dir": directory}, callbacks=[checks])
    else:
        run_exp(config, callbacks=[checks])
    if smoke:
        checks.write_report(config["output_dir"], started_at)
