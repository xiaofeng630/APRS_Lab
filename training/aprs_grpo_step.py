"""Run exactly one EXP009 GRPO update on the archived debug group."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from configs.paths import ROOT
from evaluation import write_json
from training.aprs_grpo_inputs import (
    MODEL,
    OUTPUT,
    ROLLOUT,
    SCORES,
    TEMPERATURE,
    verify_weights,
)
from training.runtime import setup_local_runtime

ADAPTERS = ("current", "old", "reference")


class NonfiniteGroup(RuntimeError):
    pass


def backend_probabilities_match(diagnostic):
    return (0 <= diagnostic["mean_abs_error"] <= 0.1 and 0 <= diagnostic["max_abs_error"] <= 1.0)


def parameter_groups(model):
    groups = {name: {} for name in ("base", *ADAPTERS)}
    for name, param in model.named_parameters():
        prefix, layer, adapter, suffix = name.rsplit(".", 3)
        if layer in ("lora_A", "lora_B") and adapter in ADAPTERS:
            groups[adapter][f"{prefix}.{layer}.{suffix}"] = param
        else:
            groups["base"][name] = param
    return groups


def select_adapter(model, groups, name):
    model.set_adapter(name)
    # PEFT set_adapter enables gradients on the selected adapter. Override that
    # behavior before any forward, including those of the frozen policies.
    for adapter in ADAPTERS:
        for param in groups[adapter].values():
            param.requires_grad_(adapter == "current")
    expected = {id(param) for param in groups["current"].values()}
    if {id(param) for param in model.parameters() if param.requires_grad} != expected:
        raise RuntimeError("Only Current LoRA may require gradients")


def parameter_digest(params):
    import torch

    digest = hashlib.sha256()
    for name, param in sorted(params.items()):
        digest.update(name.encode())
        digest.update(memoryview(param.detach().cpu().contiguous().view(torch.uint8).numpy()))
    return digest.hexdigest()


def restore_adapter(model, params, name, weights):
    from peft.utils import set_peft_model_state_dict

    if weights.keys() != params.keys():
        raise RuntimeError(f"Saved LoRA tensor keys do not match {name}")
    # PEFT can create additional adapters in the base dtype before copying
    # the checkpoint. Promote the slots first to preserve the FP32 source bytes.
    for param in params.values():
        param.data = param.data.float()
    result = set_peft_model_state_dict(model, weights, adapter_name=name)
    if result.unexpected_keys or any(f".lora_A.{name}." in key or f".lora_B.{name}." in key
                                     for key in result.missing_keys):
        raise RuntimeError(f"Could not restore all {name} LoRA weights")


def load_policies(base, adapter):
    import torch
    from peft import PeftConfig, get_peft_model
    from peft.utils import load_peft_weights
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda:0"}, local_files_only=True,
    )
    config = PeftConfig.from_pretrained(adapter)
    config.inference_mode = False
    model = get_peft_model(model, deepcopy(config), adapter_name="current")
    for name in ("old", "reference"):
        model.add_adapter(name, deepcopy(config))
    groups = parameter_groups(model)
    weights = load_peft_weights(adapter, device="cpu", local_files_only=True)
    for name in ADAPTERS:
        restore_adapter(model, groups[name], name, weights)
    if (not groups["current"] or any(model.peft_config[name].r != 64 for name in ADAPTERS)
            or any(param.device.type != "cuda" for group in groups.values() for param in group.values())
            or {param.dtype for param in groups["base"].values()} != {torch.bfloat16}
            or any(groups[name].keys() != groups["current"].keys() for name in ADAPTERS)):
        raise RuntimeError("Expected resident Rank 64 adapters and one frozen BF16 base")
    model.requires_grad_(False)
    select_adapter(model, groups, "current")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_policy_mode(model, training=True)
    return model, groups


def set_policy_mode(model, *, training):
    import torch

    model.train(training)
    # Match the sampling policy's deterministic logits while leaving decoder
    # blocks in training mode so non-reentrant checkpointing runs.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()


def decision_batch(path, *, device="cuda"):
    import torch

    return prepare_decision(torch.load(path, map_location="cpu", weights_only=True), device=device)


def prepare_decision(data, *, device="cuda"):
    import torch

    data = dict(data)
    labels, prompt = data.pop("generated").to(device), data.pop("prompt_length")
    inputs = {name: tensor.to(device) for name, tensor in data.items()}
    # Transformers 4.57 infers packed sequences from multimodal RoPE positions
    # if this mask is absent. This input is one contiguous, unpadded sequence.
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    start = prompt - 1
    inputs["logits_to_keep"] = torch.arange(start, start + labels.numel(), device=device)
    return inputs, labels


def token_logits(model, inputs):
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        return model(**inputs, use_cache=False).logits[0].float()


def chosen_logprobs(logits, labels, temperature):
    # Normalize over the full vocabulary, including at the EOS position.
    scaled = logits / temperature
    return scaled.gather(1, labels[:, None]).squeeze(1) - scaled.logsumexp(dim=-1)


def token_logprobs(model, inputs, labels):
    return chosen_logprobs(token_logits(model, inputs), labels, TEMPERATURE)


def cache_frozen_probabilities(model, inputs_dir, jobs):
    import torch

    old, raw_errors = [], []
    with torch.no_grad():
        for index, (step, _, _) in enumerate(jobs):
            inputs, labels = decision_batch(inputs_dir / step["file"])
            logits = token_logits(model, inputs)
            logprobs = chosen_logprobs(logits, labels, TEMPERATURE).cpu()
            raw = chosen_logprobs(logits, labels, 1.0).cpu()
            if not torch.isfinite(logprobs).all() or not torch.isfinite(raw).all():
                raise RuntimeError(f"Nonfinite Old logprob at decision {index + 1}")
            old.append(logprobs)
            raw_errors.append((raw - torch.tensor(step["diagnostic_vllm_raw_logprobs"])).abs())
            del inputs, labels, logits
            if (index + 1) % 10 == 0:
                print(f"[EXP009] frozen probabilities {index + 1}/{len(jobs)}", flush=True)
    errors = torch.cat(raw_errors)
    return old, {"mean_abs_error": errors.mean().item(), "max_abs_error": errors.max().item()}


@contextmanager
def phase(report, name):
    import torch

    print(f"[EXP009] {name}", flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        report["phases"][name] = {"seconds": monotonic() - started,
                                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                  "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        print(f"[EXP009] {name}: {report['phases'][name]}", flush=True)


def summarize(terms_records, beta, clip):
    totals = {"policy_loss": 0.0, "kl_loss": 0.0, "ratio_mean": 0.0, "ratio_min": math.inf,
              "ratio_max": -math.inf, "clip_fraction": 0.0, "generated_logprob_mean": 0.0}
    for terms, logprobs, weight in terms_records:
        totals["policy_loss"] += terms.policy.sum().item() * weight
        totals["kl_loss"] += terms.kl.sum().item() * weight
        totals["ratio_mean"] += terms.ratio.sum().item() * weight
        totals["ratio_min"] = min(totals["ratio_min"], terms.ratio.min().item())
        totals["ratio_max"] = max(totals["ratio_max"], terms.ratio.max().item())
        totals["clip_fraction"] += ((terms.ratio < 1 - clip) | (terms.ratio > 1 + clip)).sum().item() * weight
        totals["generated_logprob_mean"] += logprobs.sum().item() * weight
    totals["total_loss"] = totals["policy_loss"] + beta * totals["kl_loss"]
    return totals


def evaluate_group(model, inputs_dir, jobs, old, args, *, backward, reference=None, batch_loader=None, group_size=8,
                   monitor_behavior=False):
    import torch

    from training.aprs_grpo_loss import (
        Terms,
        behavior_statistics,
        decision_loss,
        grpo_terms,
    )

    records, timings = [], {"forward_seconds": 0.0, "backward_seconds": 0.0}
    sign_deltas = {name: [0.0, 0.0] for name in ("positive", "negative", "zero")}
    with torch.set_grad_enabled(backward):
        for index, (step, advantage, track_tokens) in enumerate(jobs):
            inputs, labels = batch_loader(step) if batch_loader else decision_batch(inputs_dir / step["file"])
            started = monotonic()
            current = token_logprobs(model, inputs, labels)
            frozen = old[index].to("cuda")
            ref = reference[index].to("cuda") if reference is not None else frozen
            terms = grpo_terms(current, frozen, ref, advantage, args.clip)
            loss = decision_loss(terms, args.beta, track_tokens, group_size)
            if not (torch.isfinite(loss) & torch.isfinite(terms.ratio).all()):
                raise NonfiniteGroup(f"Nonfinite loss or importance ratio at decision {index + 1}")
            torch.cuda.synchronize()
            timings["forward_seconds"] += monotonic() - started
            if backward:
                started = monotonic()
                loss.backward()
                torch.cuda.synchronize()
                timings["backward_seconds"] += monotonic() - started
            weight = 1 / (group_size * track_tokens)
            current_cpu = current.detach().cpu()
            records.append((Terms(*(item.detach().cpu() for item in (terms.policy, terms.kl, terms.ratio))),
                            current_cpu, weight))
            sign = "positive" if advantage > 0 else "negative" if advantage < 0 else "zero"
            sign_deltas[sign][0] += (current_cpu - old[index]).sum().item() * weight
            sign_deltas[sign][1] += labels.numel() * weight
            del inputs, labels, current, frozen, ref, terms, loss
            if (index + 1) % 10 == 0:
                print(f"[EXP009] {'forward/backward' if backward else 'post-update'} {index + 1}/{len(jobs)}", flush=True)
    deltas = {name: total / weight for name, (total, weight) in sign_deltas.items() if weight}
    metrics = summarize(records, args.beta, args.clip) | timings | {"logprob_delta_by_advantage_sign": deltas}
    if monitor_behavior:
        metrics.update(behavior_statistics([(values - frozen, weight)
                                             for (_, values, weight), frozen in zip(records, old, strict=True)]))
    return metrics


def gradient_norm(groups):
    import torch

    gradients = [param.grad for param in groups["current"].values()]
    if any(gradient is None for gradient in gradients) or any(
        param.grad is not None for name, params in groups.items() if name != "current" for param in params.values()
    ):
        raise RuntimeError("Missing Current gradient or unexpected frozen gradient")
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients))).item()
    if not math.isfinite(norm):
        raise NonfiniteGroup(f"Invalid Current gradient norm: {norm}")
    return norm


def update(args, inputs_dir, output, report):
    import torch
    from peft import PeftConfig
    from peft.utils import load_peft_weights

    manifest = json.loads((inputs_dir / "manifest.json").read_text())
    report["inputs"] = {key: value for key, value in manifest.items() if key != "trajectories"}
    base, source_adapter = Path(manifest["policy"]["base_path"]), args.model / "final_adapter"
    jobs = [(step, track["advantage"], sum(item["tokens"] for item in track["steps"]))
            for track in manifest["trajectories"] for step in track["steps"]]
    with phase(report, "load_policies"):
        model, groups = load_policies(base, source_adapter)
        initial = {name: parameter_digest(params) for name, params in groups.items()}
        if len({initial[name] for name in ADAPTERS}) != 1:
            raise RuntimeError("Initial adapter weights differ")
        report["initial_weights_sha256"] = initial
        report["parameters"] = {
            name: {"count": sum(p.numel() for p in params.values()),
                   "gpu_bytes": sum(p.numel() * p.element_size() for p in params.values()),
                   "dtype": str(next(iter(params.values())).dtype)}
            for name, params in groups.items()
        }
        report["parameters"]["base"]["checkpoint_bytes"] = sum(
            (base / name).stat().st_size for name in manifest["policy"]["base_sha256"] if name.endswith(".safetensors"))
        for name in ADAPTERS:
            report["parameters"][name]["initial_checkpoint_bytes"] = (source_adapter / "adapter_model.safetensors").stat().st_size
        original_current = {name: param.detach().cpu() for name, param in groups["current"].items()}
        optimizer = torch.optim.AdamW(groups["current"].values(), lr=args.learning_rate,
                                      weight_decay=0.0, foreach=False)
        if {id(param) for group in optimizer.param_groups for param in group["params"]} != {
                id(param) for param in groups["current"].values()}:
            raise RuntimeError("Optimizer must own exactly Current")
        # Exercise the Reference switch even though its logits can reuse Old.
        select_adapter(model, groups, "reference")
        select_adapter(model, groups, "old")
    with phase(report, "old_reference_logprobs"):
        old, diagnostic = cache_frozen_probabilities(model, inputs_dir, jobs)
        report["untempered_backend_diagnostic"] = diagnostic
        if not backend_probabilities_match(diagnostic):
            raise RuntimeError(f"Frozen HF vs vLLM logprobs mismatch before optimizer.step: {diagnostic}")
        report["old_reference_probability_reuse"] = True
        torch.save({"old": old, "reference_shares_old": True, "temperature": TEMPERATURE,
                    "decisions": [item[0]["file"] for item in jobs]}, output / "frozen_logprobs.pt")
    select_adapter(model, groups, "current")
    with phase(report, "current_forward_backward"):
        report["before_update"] = evaluate_group(model, inputs_dir, jobs, old, args, backward=True)
        before = report["before_update"]
        if max(abs(before["ratio_min"] - 1), abs(before["ratio_max"] - 1)) > 0.01 or before["kl_loss"] > 1e-4:
            raise RuntimeError("Initial ratio or KL disagrees with the identical frozen adapter")
        grad_norm = gradient_norm(groups)
        if grad_norm == 0:
            raise RuntimeError(f"Invalid Current gradient norm: {grad_norm}")
        report["gradient_norm"] = grad_norm
    with phase(report, "optimizer_step"):
        optimizer.step()
        report["optimizer_steps"] = 1
        optimizer.zero_grad(set_to_none=True)
        del optimizer
    with phase(report, "save_and_check_weights"):
        final = {name: parameter_digest(params) for name, params in groups.items()}
        if any(final[name] != initial[name] for name in ("base", "old", "reference")):
            raise RuntimeError("Frozen parameter bytes changed")
        changes = []
        for name, param in groups["current"].items():
            delta = param.detach().cpu() - original_current[name]
            changes.append((torch.linalg.vector_norm(delta.double()).item(), delta.abs().max().item(),
                            torch.count_nonzero(delta).item()))
        report["final_weights_sha256"] = final
        report["current_parameter_delta"] = {
            "l2_norm": math.sqrt(math.fsum(row[0] ** 2 for row in changes)),
            "max_abs": max(row[1] for row in changes), "changed_values": sum(row[2] for row in changes),
            "changed_tensors": sum(row[2] > 0 for row in changes),
        }
        if final["current"] == initial["current"] or not report["current_parameter_delta"]["changed_values"]:
            raise RuntimeError("Current adapter did not change")
        del original_current
        model.save_pretrained(output / "adapter", selected_adapters=["current"], safe_serialization=True,
                              save_embedding_layers=False)
        saved = output / "adapter/current"
        report["adapter_path"] = str(saved)
        report["parameters"]["current"]["updated_checkpoint_bytes"] = (saved / "adapter_model.safetensors").stat().st_size
    with phase(report, "post_update_probabilities"):
        report["after_update"] = evaluate_group(model, inputs_dir, jobs, old, args, backward=False)
        report["loss_change"] = {name: report["after_update"][name] - report["before_update"][name]
                                 for name in ("policy_loss", "kl_loss", "total_loss", "generated_logprob_mean")}
        if report["loss_change"]["total_loss"] >= 0:
            raise RuntimeError("One update did not reduce the archived group objective")
    with phase(report, "reload_adapter"), torch.no_grad():
        model.eval()
        inputs, labels = decision_batch(inputs_dir / jobs[0][0]["file"])
        expected = token_logprobs(model, inputs, labels)
        model.delete_adapter("current")
        del groups
        settings = PeftConfig.from_pretrained(saved)
        settings.inference_mode = False
        model.add_adapter("current", settings)
        groups = parameter_groups(model)
        restore_adapter(model, groups["current"], "current", load_peft_weights(saved, device="cpu"))
        select_adapter(model, groups, "current")
        model.eval()
        reloaded = token_logprobs(model, inputs, labels)
        if parameter_digest(groups["current"]) != final["current"] or not torch.equal(expected, reloaded):
            raise RuntimeError("Reloaded adapter differs in weights or first-decision forward")
        report["reload_verified"] = True
    verify_weights(manifest["policy"], base, source_adapter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, default=ROLLOUT)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.01)
    args = parser.parse_args()
    for name in ("rollout", "scores", "model", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if (not 0 < args.learning_rate < math.inf or not 0 <= args.beta < math.inf or not 0 < args.clip < 1
            or any(args.output.is_relative_to(source) or source.is_relative_to(args.output)
                   for source in (args.rollout, args.scores.parent, args.model))):
        parser.error("Invalid hyperparameters or overlapping input/output paths")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "optimizer_steps": 0, "phases": {},
              "config": {"learning_rate": args.learning_rate, "clip": args.clip, "kl_beta": args.beta,
                         "temperature": TEMPERATURE, "group_size": 8, "max_search_steps": 20,
                         "micro_batch_size": 1, "seed": 42, "gradient_checkpointing": "non_reentrant",
                         "precision": "BF16 compute, FP32 LoRA and optimizer", "optimizer": "AdamW",
                         "weight_decay": 0.0}}
    started = monotonic()
    try:
        with TemporaryDirectory(prefix=".prepared-", dir=args.output) as path:
            inputs_dir = Path(path) / "inputs"
            environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
            environment.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
            subprocess.run([sys.executable, "-B", "-m", "training.aprs_grpo_inputs", "--rollout", str(args.rollout),
                            "--scores", str(args.scores), "--model", str(args.model), "--output", str(inputs_dir)],
                           cwd=ROOT, env=environment, check=True)
            setup_local_runtime()
            import torch

            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("A BF16-capable CUDA GPU is required")
            torch.manual_seed(42)
            report["gpu"] = {"name": torch.cuda.get_device_name(),
                             "total_bytes": torch.cuda.get_device_properties(0).total_memory}
            update(args, inputs_dir, args.output, report)
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["total_seconds"] = monotonic() - started
        write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
