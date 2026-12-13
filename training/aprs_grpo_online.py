"""Train EXP009 online using one resident base, three adapters, and native sampling."""

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from training.aprs_grpo_inputs import MODEL
from training.runtime import setup_local_runtime

DATASET = Path("/home/xiaofeng/datasets/APRS/APRS_RL_SmallFOV")


def cursor(step, task_count):
    epoch, task_index = divmod(step, task_count)
    return {"epoch": epoch, "task_index": task_index}


def rng_state():
    import numpy as np
    import torch

    kind, keys, position, gaussian, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, keys.tolist(), position, gaussian, cached),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state()}


def restore_rng(state):
    import numpy as np
    import torch

    random.setstate(state["python"])
    kind, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"])


def adam_step(optimizer):
    if not optimizer.state:
        return 0
    steps = {int(state["step"].item()) for state in optimizer.state.values()}
    if len(steps) != 1:
        raise RuntimeError("Inconsistent AdamW step counters")
    return steps.pop()


def checkpoint_path(output, step):
    return output / f"checkpoint-{step:08d}"


def save_checkpoint(output, step, task_count, model, optimizer, current_digest):
    import torch

    destination = checkpoint_path(output, step)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=output, prefix=".checkpoint-") as temporary:
        stage = Path(temporary) / "checkpoint"
        model.save_pretrained(stage / "adapter", selected_adapters=["current"],
                              safe_serialization=True, save_embedding_layers=False)
        torch.save({"global_step": step, "cursor": cursor(step, task_count),
                    "optimizer": optimizer.state_dict(), "rng": rng_state(),
                    "current_sha256": current_digest}, stage / "trainer_state.pt")
        stage.rename(destination)


def load_checkpoint(output, task_count, model, groups, optimizer):
    import torch
    from peft.utils import load_peft_weights

    from training.aprs_grpo_step import parameter_digest, restore_adapter

    checkpoints = sorted(path for path in output.glob("checkpoint-*") if path.is_dir())
    if not checkpoints:
        raise FileNotFoundError("No completed checkpoint to resume")
    checkpoint = checkpoints[-1]
    saved = torch.load(checkpoint / "trainer_state.pt", map_location="cpu", weights_only=True)
    step = saved["global_step"]
    if checkpoint != checkpoint_path(output, step) or saved["cursor"] != cursor(step, task_count):
        raise RuntimeError("Checkpoint name, global step and task cursor disagree")
    restore_adapter(model, groups["current"], "current", load_peft_weights(checkpoint / "adapter/current", device="cpu"))
    if saved["current_sha256"] is not None and parameter_digest(groups["current"]) != saved["current_sha256"]:
        raise RuntimeError("Checkpoint Current adapter checksum mismatch")
    optimizer.load_state_dict(saved["optimizer"])
    if adam_step(optimizer) != step or len(optimizer.state) != len(groups["current"]):
        raise RuntimeError("Checkpoint AdamW counter or parameter coverage mismatch")
    stored_first = saved["optimizer"]["param_groups"][0]["params"][0]
    first = optimizer.param_groups[0]["params"][0]
    if any(not torch.equal(optimizer.state[first][key].cpu(), saved["optimizer"]["state"][stored_first][key])
           for key in ("exp_avg", "exp_avg_sq")):
        raise RuntimeError("Checkpoint AdamW moments did not restore")
    restore_rng(saved["rng"])
    restored = rng_state()
    if (restored["python"] != saved["rng"]["python"] or restored["numpy"] != saved["rng"]["numpy"]
            or not torch.equal(restored["torch_cpu"], saved["rng"]["torch_cpu"])
            or not torch.equal(restored["torch_cuda"], saved["rng"]["torch_cuda"])):
        raise RuntimeError("Checkpoint RNG state did not restore")
    return step


def snapshot_old(groups):
    import torch

    with torch.no_grad():
        for name, current in groups["current"].items():
            groups["old"][name].copy_(current)


def plan_for(args):
    from data_builder.aprs_small_fov_test import sha
    from evaluation.aprs_rl_reward import RewardConfig
    from evaluation.aprs_rl_rollout import TEMPLATE, load_tasks
    from evaluation.aprs_test import MAX_STEPS, verify_model, verify_training
    from training.aprs_grpo_inputs import GENERATION
    from training.aprs_grpo_sampling import GROUP_SIZE

    if json.loads(args.task_list.read_text())["split"] != "train":
        raise ValueError("Online GRPO training requires an RL Train task list")
    tasks, rows, fingerprint = load_tasks(args.dataset, args.task_list, args.limit_tasks)
    config = verify_training(MODEL)
    verify_model(MODEL, config)
    base = Path(config["model_name_or_path"]).resolve()
    if any(args.output.is_relative_to(root) or root.is_relative_to(args.output)
           for root in (MODEL, base, args.dataset)) or args.task_list.is_relative_to(args.output):
        raise ValueError("Output must be separate from training inputs")
    source = MODEL / "final_adapter"
    plan = {"schema_version": 1, "task_ids": list(tasks), "dataset_sha256": fingerprint,
            "task_list_sha256": sha(args.task_list), "base": str(base), "source_adapter": str(source),
            "source_adapter_sha256": sha(source / "adapter_model.safetensors"), "template_sha256": sha(TEMPLATE),
            "reward": asdict(RewardConfig()), "generation": GENERATION, "group_size": GROUP_SIZE,
            "max_search_steps": MAX_STEPS, "micro_batch_size": 1, "sampling_batch_size": args.sampling_batch_size,
            "seed": args.seed, "learning_rate": args.learning_rate, "clip": args.clip, "beta": args.beta,
            "archive": args.archive, "weight_decay": 0}
    return tasks, rows, plan


def score_group(documents, decisions, max_steps):
    from evaluation.aprs_rl_reward import (
        RewardConfig,
        normalize_advantages,
        score_trajectory,
    )

    scores = [score_trajectory(doc, RewardConfig(), max_steps=max_steps) for doc in documents]
    center, spread, advantages = normalize_advantages([score["total_reward"] for score in scores])
    jobs, logprobs = [], []
    for doc, steps, score, advantage in zip(documents, decisions, scores, advantages, strict=True):
        doc.update(reward=score, advantage=advantage)
        tokens = sum(old.numel() for _, old, _ in steps)
        jobs.extend((teacher, advantage, tokens) for teacher, _, _ in steps)
        logprobs.extend(old for _, old, _ in steps)
    moves = sum(doc["metrics"]["moves"] for doc in documents)
    stats = {"reward_mean": center, "reward_std": spread, "advantage": advantages,
             "advantage_min": min(advantages), "advantage_max": max(advantages),
             "success_rate": mean(doc["metrics"]["success"] for doc in documents),
             "detection_rate": mean(doc["metrics"]["detected"] for doc in documents),
             "mean_decisions": mean(doc["metrics"]["decisions"] for doc in documents),
             "revisit_rate": sum(doc["metrics"]["revisits"] for doc in documents) / moves if moves else 0.0,
             "decisions": len(jobs), "generated_tokens": sum(old.numel() for old in logprobs),
             "unique_action_sequences": len({json.dumps([step["action"] for step in doc["steps"]], sort_keys=True)
                                             for doc in documents})}
    return jobs, logprobs, stats


def train_group(args, plan, step, name, task, row, model, groups, optimizer, processor, previous_digest):
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    from data_builder.aprs_small_fov_test import sha
    from evaluation import write_json
    from training.aprs_grpo_sampling import sample_group
    from training.aprs_grpo_step import (
        evaluate_group,
        gradient_norm,
        parameter_digest,
        phase,
        prepare_decision,
        select_adapter,
        set_policy_mode,
        token_logprobs,
    )

    report = {"global_step": step, "task_id": name, "behavior_version": step - 1, "phases": {}}
    source = args.dataset / task["review_image"]
    if sha(source) != task["scene_sha256"]:
        raise ValueError(f"Panorama fingerprint mismatch: {name}")
    with Image.open(source) as image:
        panorama = np.asarray(image.convert("RGB"))
    cv2.setNumThreads(1)
    directory = args.output / "rollouts" / f"step-{step:08d}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    with phase(report, "rollout"):
        snapshot_old(groups)
        if args.archive == "debug":
            report["old_sha256"] = parameter_digest(groups["old"])
            if report["old_sha256"] != previous_digest:
                raise RuntimeError("Old does not match the expected Current policy snapshot")
        select_adapter(model, groups, "old")
        set_policy_mode(model, training=False)
        documents, decisions, native_seconds, calls = sample_group(
            model, processor, args.output, directory, name, task, row, panorama,
            args.sampling_batch_size, args.archive)
    jobs, old, stats = score_group(documents, decisions, plan["max_search_steps"])
    del decisions
    report.update(stats, native_generate_seconds=native_seconds, native_generate_calls=calls,
                  rollout_path=directory.relative_to(args.output).as_posix())
    write_json(directory / "group.json", {"global_step": step, "behavior_version": step - 1,
                                         "old_sha256": report.get("old_sha256"), "trajectories": documents})
    with phase(report, "reference_probabilities"), torch.no_grad():
        select_adapter(model, groups, "reference")
        # Cache-free teacher forcing matches Current's numerical path for KL.
        reference = []
        for batch, _, _ in jobs:
            inputs, labels = prepare_decision(batch)
            reference.append(token_logprobs(model, inputs, labels).cpu())
        del inputs, labels
    optimizer.zero_grad(set_to_none=True)
    select_adapter(model, groups, "current")
    set_policy_mode(model, training=True)
    with phase(report, "current_forward_backward"):
        values = evaluate_group(model, None, jobs, old, args, backward=True, reference=reference,
                                batch_loader=prepare_decision, group_size=plan["group_size"])
        # BF16 cached decoding and full teacher forcing can differ numerically.
        # Check before updating while Current is still exactly the sampled Old.
        if (abs(values["ratio_mean"] - 1) > 0.05 or values["ratio_min"] < 0.5 or values["ratio_max"] > 2):
            raise RuntimeError(f"Sampled behavior differs from teacher forcing before optimizer.step: {values}")
        report.update(values, gradient_norm=gradient_norm(groups))
    del jobs, old, reference
    with phase(report, "optimizer_step"):
        if adam_step(optimizer) != step - 1:
            raise RuntimeError("AdamW state was not carried forward from the preceding group")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if adam_step(optimizer) != step:
            raise RuntimeError("AdamW did not apply exactly one update")
        report["adamw_step"] = step
        if args.archive == "debug":
            report["current_sha256"] = parameter_digest(groups["current"])
    return report


def run(args):
    import numpy as np
    import torch
    from transformers import AutoProcessor

    from data_builder.teacher import lock_directory
    from evaluation import write_json
    from training.aprs_grpo_step import load_policies, parameter_digest

    tasks, rows, plan = plan_for(args)
    limit = len(tasks) * args.epochs
    if args.max_optimizer_steps is not None:
        limit = min(limit, args.max_optimizer_steps)
    started = monotonic()
    with lock_directory(args.output):
        manifest = args.output / "plan.json"
        if args.resume:
            if json.loads(manifest.read_text()) != plan:
                raise ValueError("Resume parameters or inputs changed")
        else:
            if any(path.name != ".lock" for path in args.output.iterdir()):
                raise FileExistsError("Use a new output directory or --resume")
            write_json(manifest, plan)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        model, groups = load_policies(Path(plan["base"]), Path(plan["source_adapter"]))
        initial_exp008 = parameter_digest(groups["current"])
        if parameter_digest(groups["reference"]) != initial_exp008:
            raise RuntimeError("Reference differs from the original EXP008")
        optimizer = torch.optim.AdamW(groups["current"].values(), lr=args.learning_rate, weight_decay=0, foreach=False)
        processor = AutoProcessor.from_pretrained(plan["base"], use_fast=True, local_files_only=True)
        start = load_checkpoint(args.output, len(tasks), model, groups, optimizer) if args.resume else 0
        previous_digest = parameter_digest(groups["current"]) if args.resume and args.archive == "debug" else initial_exp008
        if start > limit:
            raise ValueError("The requested global step limit precedes the checkpoint")
        if args.resume:
            verification = {"restored_step": start, "cursor": cursor(start, len(tasks)), "adamw_step": adam_step(optimizer),
                            "current_sha256": previous_digest if args.archive == "debug" else None,
                            "reference_sha256": initial_exp008, "rng_restored": True, "adamw_moments_verified": True,
                            "additional_steps": limit - start}
            write_json(args.output / "resume-verification.json", verification)
            print(f"[EXP009] restored step {start}, next task cursor {verification['cursor']}", flush=True)
        (args.output / "metrics").mkdir(exist_ok=True)
        names = list(tasks)
        for step in range(start + 1, limit + 1):
            location = cursor(step - 1, len(tasks))
            name = names[location["task_index"]]
            print(f"[EXP009] step {step}/{limit}, {name}, epoch {location['epoch'] + 1}", flush=True)
            report = train_group(args, plan, step, name, tasks[name], rows[name], model, groups,
                                 optimizer, processor, previous_digest)
            previous_digest = report.get("current_sha256")
            report["cursor"] = cursor(step, len(tasks))
            write_json(args.output / "metrics" / f"step-{step:08d}.json", report)
            if step % args.checkpoint_interval == 0 or step == limit:
                save_checkpoint(args.output, step, len(tasks), model, optimizer, previous_digest)
            print(json.dumps(report, ensure_ascii=False), flush=True)
        if parameter_digest(groups["reference"]) != initial_exp008 or adam_step(optimizer) != limit:
            raise RuntimeError("Reference changed or global optimizer step count mismatched")
        if limit > start:
            write_json(args.output / "summary.json",
                       {"status": "passed", "global_step": limit, "start_step": start,
                        "reference_sha256": initial_exp008, "current_sha256": previous_digest,
                        "base_loads_this_process": 1, "optimizer_instances_this_process": 1,
                        "cursor": cursor(limit, len(tasks)), "seconds": monotonic() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--task-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit-tasks", type=int)
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--sampling-batch-size", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archive", choices=("compact", "full", "debug"), default="compact")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ("dataset", "task_list", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if (any(value is not None and value < 1 for value in (
            args.epochs, args.limit_tasks, args.max_optimizer_steps, args.checkpoint_interval))
            or not 1 <= args.sampling_batch_size <= 8 or not 0 <= args.seed < 2**32
            or not 0 < args.learning_rate < math.inf or not 0 <= args.beta < math.inf or not 0 < args.clip < 1):
        parser.error("Invalid limits, sampling batch size or hyperparameters")
    setup_local_runtime()
    run(args)


if __name__ == "__main__":
    main()
