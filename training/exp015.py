"""Verify continuation from EXP014 under the frozen EXP013 training protocol."""

import json
from pathlib import Path
from time import perf_counter

import torch
import yaml
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

from .exp001 import dataset_manifest, sha256
from .runtime import APRS_SMALL_FOV_V4_CONFIG, load_config
from .training_common import TrainingChecks


def adapter_fingerprints(path):
    return {name: sha256(path / name) for name in ("adapter_config.json", "adapter_model.safetensors")}


def audit_inputs(config):
    reference = Path(load_config(APRS_SMALL_FOV_V4_CONFIG)["output_dir"])
    historical = yaml.safe_load((reference / "config.yaml").read_text())
    new_fields = {"output_dir", "adapter_name_or_path", "create_new_adapter"}
    if {key: value for key, value in config.items() if key not in new_fields} != {
        key: value for key, value in historical.items() if key != "output_dir"
    }:
        raise ValueError("EXP015 formal settings differ from the actual EXP013 run.")
    dataset = dataset_manifest(Path(config["dataset_dir"]), experiment_id="EXP015")
    if dataset != json.loads((reference / "dataset_manifest.json").read_text()):
        raise ValueError("The v4 dataset no longer matches EXP013.")
    source = Path(config["adapter_name_or_path"]).resolve(strict=True)
    output = Path(config["output_dir"]).resolve()
    if source.is_relative_to(output) or output.is_relative_to(source) or config["create_new_adapter"] is not False:
        raise ValueError("EXP015 requires one existing adapter and an independent output directory.")
    checkpoint = source / "checkpoint-375/adapter_model.safetensors"
    if sha256(checkpoint) != sha256(source / "adapter_model.safetensors"):
        raise ValueError("EXP014 final adapter differs from its final checkpoint-375.")
    print(f"EXP013 training settings and v4 manifest matched ({dataset['splits']['train']['samples']} rows).",
          flush=True)


class ContinuationChecks(TrainingChecks):
    def on_train_begin(self, args, state, control, model, processing_class, **kwargs):
        if set(model.peft_config) != {"default"} or any(getattr(layer, "merged", False) for layer in model.modules()):
            raise RuntimeError("Expected one unmerged LoRA adapter.")
        super().on_train_begin(args, state, control, model, processing_class, **kwargs)
        source = Path(self.config["adapter_name_or_path"])
        self.source_fingerprints = adapter_fingerprints(source)
        if state.global_step == 0:
            saved = load_file(source / "adapter_model.safetensors")
            loaded = get_peft_model_state_dict(model, adapter_name="default")
            if saved.keys() != loaded.keys() or not all(
                torch.equal(loaded[key].detach().cpu(), tensor) for key, tensor in saved.items()
            ):
                raise RuntimeError("Loaded trainable adapter is not identical to EXP014.")
            optimizer = kwargs["optimizer"]
            optimizer = getattr(optimizer, "optimizer", optimizer)
            scheduler = kwargs["lr_scheduler"]
            if (not isinstance(optimizer, torch.optim.AdamW) or optimizer.state
                    or scheduler.last_epoch != 0 or args.get_warmup_steps(state.max_steps) != 25):
                raise RuntimeError("Expected a fresh EXP013 AdamW and cosine schedule.")
            self.base_report.update(initial_adapter=str(source), initial_adapter_files=self.source_fingerprints,
                equal_loaded_lora_tensors=len(saved), fresh_optimizer=True, fresh_scheduler=True,
                scheduled_total_optimizer_steps=state.max_steps, warmup_steps=args.get_warmup_steps(state.max_steps))
            print(f"Verified {len(saved)} EXP014 tensors, empty AdamW state and fresh cosine schedule.", flush=True)
        if self.smoke:
            # Reuse the shared forward hook's dual-image and target validation.
            self.measure_steps = True
            self.probe_name = next(iter(self.initial))
            self.probe_before_step = self.initial[self.probe_name]

    def on_step_begin(self, args, state, control, optimizer, **kwargs):
        super().on_step_begin(args, state, control, **kwargs)
        if self.smoke:
            self.step_lr = optimizer.param_groups[0]["lr"]

    def on_step_end(self, args, state, control, model, optimizer, **kwargs):
        if not self.smoke:
            return
        torch.cuda.synchronize()
        elapsed = perf_counter() - self.step_started_at
        probe = model.get_parameter(self.probe_name)
        after = probe.detach().cpu()
        changed = not torch.equal(after, self.probe_before_step)
        self.probe_before_step = after
        adam_step = int(optimizer.state[probe]["step"].item())
        if (adam_step != state.global_step or self.step_microbatches != args.gradient_accumulation_steps
                or changed != (self.step_lr > 0)):
            raise RuntimeError(f"Unexpected AdamW update at step {state.global_step}.")
        self.steps.append(dict(step=state.global_step, seconds=round(elapsed, 3),
            microbatches=self.step_microbatches, learning_rate=self.step_lr,
            adam_state_step=adam_step, probe_weight_updated=changed))
        self.record_peak("train")
        if state.global_step == 5:
            control.should_training_stop = True

    def on_train_end(self, args, state, control, model, **kwargs):
        super().on_train_end(args, state, control, model, **kwargs)
        if adapter_fingerprints(Path(self.config["adapter_name_or_path"])) != self.source_fingerprints:
            raise RuntimeError("EXP014 adapter files changed.")
        if self.smoke:
            if self.start_step != 0 or self.final_step != 5 or len(self.steps) != 5:
                raise RuntimeError("Expected exactly five optimizer steps.")
            self.base_report.update(experiment_id="EXP015", optimizer_step_timings=self.steps,
                source_adapter_unchanged=True, optimizer="adamw_torch")

    def write_report(self, output_dir, started_at):
        # Trainer's reported sample count assumes the full schedule when a callback stops early.
        elapsed = next(log["train_runtime"] for log in self.losses if "train_runtime" in log)
        samples = sum(step["microbatches"] for step in self.steps)
        peak = self.gpu_memory.snapshot()["train"]["device_used_bytes"]
        total = self.gpu_memory.environment["gpu_total_bytes"]
        self.base_report.update(observed_throughput=dict(
            actual_samples=samples, train_runtime_seconds=elapsed,
            seconds_per_optimizer_step=elapsed / len(self.steps), samples_per_second=samples / elapsed),
            device_headroom_at_sampled_peak_mib=(total - peak) / 2**20)
        super().write_report(output_dir, started_at)
