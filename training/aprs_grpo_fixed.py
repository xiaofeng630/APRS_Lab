"""Train EXP009 on a fixed EXP008 Rollout archive without sampling new trajectories."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from configs.paths import ROOT
from evaluation import write_json
from evaluation.aprs_rl_reward import (
    NORMALIZATION_EPSILON,
    RewardConfig,
    normalize_advantages,
)
from training.aprs_grpo_checkpoint import (
    adam_step,
    read_checkpoint,
    restore_checkpoint,
    write_checkpoint,
)
from training.aprs_grpo_inputs import (
    GENERATION,
    MODEL,
    TEMPERATURE,
    sha,
    verify_weights,
)
from training.runtime import setup_local_runtime

ROLLOUT = ROOT / "outputs/rollouts/EXP009_train300"
SCORES = ROOT / "outputs/rewards/EXP009_train300/scores.json"
OUTPUT = ROOT / "outputs/training/EXP009_fixed_rollout_train300"
GROUP_SIZE = 8
MAX_STEPS = 20


@dataclass(frozen=True)
class Progress:
    next_group: int = 0
    skipped_zero_variance: int = 0

    def consume(self, *, skipped=False):
        return Progress(self.next_group + 1, self.skipped_zero_variance + int(skipped))

    @property
    def optimizer_steps(self):
        return self.next_group - self.skipped_zero_variance


@dataclass(frozen=True)
class DriftLimits:
    max_behavior_kl: float = 0.02
    max_clip_fraction: float = 0.25
    min_effective_sample_fraction: float = 0.80

    def __post_init__(self):
        if (not 0 < self.max_behavior_kl < math.inf
                or not 0 < self.max_clip_fraction <= 1 or not 0 < self.min_effective_sample_fraction <= 1):
            raise ValueError("Invalid policy drift limits")

    def violations(self, metrics):
        fields = {"behavior_to_current_kl", "clip_fraction", "effective_sample_fraction"}
        if not all(math.isfinite(metrics[key]) for key in fields):
            return ["nonfinite_policy_drift"]
        return [label for label, violated in (
            ("behavior_to_current_kl", metrics["behavior_to_current_kl"] > self.max_behavior_kl),
            ("clip_fraction", metrics["clip_fraction"] > self.max_clip_fraction),
            ("effective_sample_fraction", metrics["effective_sample_fraction"] < self.min_effective_sample_fraction),
        ) if violated]


def checked_groups(plan, scores):
    if (plan["group_size"] != GROUP_SIZE or plan["max_steps"] != MAX_STEPS or plan["generation"] != GENERATION
            or scores["generation"] != GENERATION or scores["archived_logprobs_mode"] != "raw_logprobs"
            or scores["reward_config"] != asdict(RewardConfig()) or scores["distance_unit"] != "degrees"
            or scores["normalization"]["std"] != "population" or scores["normalization"]["ddof"] != 0
            or scores["normalization"]["epsilon"] != NORMALIZATION_EPSILON):
        raise ValueError("Expected EXP009 fixed-rollout and stage 3 reward settings")
    names = plan["task_ids"]
    reports = {item["task_id"]: item for item in scores["groups"]}
    rows = defaultdict(list)
    for row in scores["trajectories"]:
        rows[row["task_id"]].append(row)
    if (not names or len(names) != len(set(names)) or len(reports) != len(scores["groups"])
            or set(names) != reports.keys() or set(names) != rows.keys()):
        raise ValueError("Rollout and Reward task groups do not agree")
    files, groups = {"run.json"}, []
    for name in names:
        group_id = f"{name}-g0001"
        report = reports[name]
        members = sorted(rows[name], key=lambda item: item["group_slot"])
        if (not re.fullmatch(r"train-\d{6}", name) or report["group_id"] != group_id
                or report["size"] != GROUP_SIZE
                or [row["group_slot"] for row in members] != list(range(1, GROUP_SIZE + 1))):
            raise ValueError(f"Incomplete or inconsistent group: {name}")
        center, spread, advantages = normalize_advantages([row["total_reward"] for row in members])
        if not (math.isclose(center, report["reward_mean"], abs_tol=1e-12)
                and math.isclose(spread, report["reward_std"], rel_tol=1e-12, abs_tol=0.0)):
            raise ValueError(f"Invalid stage 3 group mean or standard deviation: {name}")
        for row, advantage in zip(members, advantages, strict=True):
            identity = f"{group_id}-t{row['group_slot']:02d}"
            if (row["group_id"] != group_id or row["trajectory_id"] != identity
                    or not 1 <= row["decisions"] <= MAX_STEPS or type(row["success"]) is not bool
                    or not math.isclose(row["advantage"], advantage, rel_tol=1e-12, abs_tol=0.0)):
                raise ValueError(f"Invalid stage 3 trajectory score: {identity}")
            files.add(f"groups/{group_id}/{identity}/trajectory.json")
        groups.append((report, members))
    if files != scores["source_sha256"].keys():
        raise ValueError("Reward fingerprints do not cover exactly the scored rollout files")
    return groups


def inspect_archive(args):
    from evaluation.aprs_test import verify_model, verify_training

    plan_file = args.rollout / "run.json"
    plan_bytes, scores_bytes = plan_file.read_bytes(), args.scores.read_bytes()
    plan, scores = json.loads(plan_bytes), json.loads(scores_bytes)
    plan_digest = hashlib.sha256(plan_bytes).hexdigest()
    if plan_digest != scores["source_sha256"]["run.json"]:
        raise ValueError("Rollout plan changed since grading")
    groups = checked_groups(plan, scores)
    policy = plan["policy"]
    config = verify_training(MODEL)
    base = Path(config["model_name_or_path"]).resolve()
    adapter = MODEL / "final_adapter"
    if (Path(policy["base_path"]).resolve() != base or policy["served_model"] != "aprs-exp008"
            or policy["backend"] != "vllm" or policy["version"] != "0.29.0"
            or policy["logprobs_mode"] != "raw_logprobs"):
        raise ValueError("Rollout policy must be the audited EXP008 backend")
    if (any(args.output.is_relative_to(path) or path.is_relative_to(args.output)
            for path in (args.rollout, MODEL, base)) or args.scores.is_relative_to(args.output)):
        raise ValueError("Fixed-rollout output must be separate from all input data and models")
    verify_model(MODEL, config)
    verify_weights(policy, base, adapter)
    if sha(args.rollout / "chat_template.jinja") != policy["template_sha256"]:
        raise ValueError("Archived chat template checksum mismatch")
    manifest = {"schema_version": 1, "mode": "fixed_rollout", "rollout": str(args.rollout),
                "rollout_sha256": plan_digest, "scores_sha256": hashlib.sha256(scores_bytes).hexdigest(),
                "group_count": len(groups), "base": str(base), "source_adapter": str(adapter),
                "policy": policy, "generation": GENERATION, "reward": scores["reward_config"],
                "normalization": scores["normalization"], "learning_rate": args.learning_rate,
                "clip": args.clip, "beta": args.beta, "weight_decay": 0, "group_size": GROUP_SIZE,
                "drift_limits": asdict(args.drift_limits)}
    return manifest, groups, scores["source_sha256"]


def archive_counts(groups):
    successes = [sum(row["success"] for row in rows) for _, rows in groups]
    return {"groups": len(groups), "trajectories": len(groups) * GROUP_SIZE,
            "decisions": sum(row["decisions"] for _, rows in groups for row in rows),
            "successful_trajectories": sum(successes), "mixed_groups": sum(0 < count < GROUP_SIZE for count in successes),
            "all_success_groups": successes.count(GROUP_SIZE), "all_failure_groups": successes.count(0),
            "zero_variance_groups": sum(group["reward_std"] == 0 for group, _ in groups)}


@contextmanager
def processor_worker(args):
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    command = [sys.executable, "-B", "-m", "training.aprs_grpo_inputs", "--group-worker",
               "--rollout", str(args.rollout), "--scores", str(args.scores)]
    with subprocess.Popen(command, cwd=ROOT, env=environment, text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as worker:
        try:
            yield worker
        finally:
            worker.stdin.close()
            worker.wait()


def prepare_jobs(worker, directory, rows):
    worker.stdin.write(json.dumps({"rows": rows, "output": str(directory)}) + "\n")
    worker.stdin.flush()
    if worker.stdout.readline().strip() != "ready":
        raise RuntimeError("Rollout input processor did not complete the group; see its error above")
    manifest = json.loads((directory / "manifest.json").read_text())
    jobs = [(step, track["advantage"], sum(item["tokens"] for item in track["steps"]))
            for track in manifest["trajectories"] for step in track["steps"]]
    return manifest, jobs


def frozen_logprobs(model, input_dir, jobs, manifest, cache_path):
    from importlib.metadata import version

    import torch

    from training.aprs_grpo_step import (
        backend_probabilities_match,
        cache_frozen_probabilities,
    )

    key = {"input_sha256": manifest["input_sha256"], "temperature": TEMPERATURE, "cache_version": 1,
           "torch": version("torch"), "transformers": version("transformers")}
    if cache_path.is_file():
        saved = torch.load(cache_path, map_location="cpu", weights_only=True)
        old, diagnostic = saved["logprobs"], saved["untempered_backend_diagnostic"]
        if (saved["key"] == key and backend_probabilities_match(diagnostic) and len(old) == len(jobs)
                and all(item.shape == (step["tokens"],) and item.dtype == torch.float32
                        and torch.isfinite(item).all() and (item <= 0).all()
                        for item, (step, _, _) in zip(old, jobs, strict=True))):
            return old, diagnostic, True
    old, diagnostic = cache_frozen_probabilities(model, input_dir, jobs)
    if backend_probabilities_match(diagnostic):
        cache_path.parent.mkdir(exist_ok=True)
        temporary = cache_path.with_suffix(".pending")
        try:
            torch.save({"key": key, "logprobs": old, "untempered_backend_diagnostic": diagnostic}, temporary)
            temporary.replace(cache_path)
        finally:
            temporary.unlink(missing_ok=True)
    return old, diagnostic, False


def fixed_checkpoint(output, progress):
    return output / f"checkpoint-{progress.optimizer_steps:08d}-group-{progress.next_group:06d}"


def save_progress(output, progress, model, optimizer, groups):
    from training.aprs_grpo_step import parameter_digest

    path = fixed_checkpoint(output, progress)
    if not path.exists():
        write_checkpoint(path, progress.optimizer_steps, asdict(progress), model, optimizer,
                         parameter_digest(groups["current"]))
    return path


def load_progress(output, groups, model, optimizer):
    paths = sorted(output.glob("checkpoint-*-group-*"))
    if not paths:
        return Progress()
    saved = read_checkpoint(paths[-1])
    progress = Progress(**saved["cursor"])
    if (not 0 <= progress.skipped_zero_variance <= progress.next_group or paths[-1] != fixed_checkpoint(output, progress)
            or saved["global_step"] != progress.optimizer_steps):
        raise ValueError("Invalid fixed-rollout optimizer step or group cursor in checkpoint")
    restore_checkpoint(paths[-1], saved, model, groups, optimizer)
    return progress


def train_group(args, model, groups, optimizer, worker, group, rows, index):
    from training.aprs_grpo_step import (
        NonfiniteGroup,
        backend_probabilities_match,
        evaluate_group,
        gradient_norm,
        phase,
        select_adapter,
    )

    report = {**group, "group_index": index, "phases": {}}
    with TemporaryDirectory(prefix=".prepared-", dir=args.output) as temporary:
        input_dir = Path(temporary) / "inputs"
        manifest, jobs = prepare_jobs(worker, input_dir, rows)
        report.update({key: manifest[key] for key in ("decisions", "generated_tokens", "preparation_seconds")})
        select_adapter(model, groups, "old")
        with phase(report, "old_reference_logprobs"):
            cache = args.output / "frozen_logprobs" / f"{group['group_id']}.pt"
            old, diagnostic, reused = frozen_logprobs(model, input_dir, jobs, manifest, cache)
        report.update(untempered_backend_diagnostic=diagnostic, cached_old_reference_logprobs=reused)
        if not backend_probabilities_match(diagnostic):
            return report | {"status": "stopped_backend_mismatch"}
        select_adapter(model, groups, "current")
        optimizer.zero_grad(set_to_none=True)
        with phase(report, "current_forward_backward"):
            try:
                metrics = evaluate_group(model, input_dir, jobs, old, args, backward=True,
                                         group_size=GROUP_SIZE, monitor_behavior=True)
                if any(not math.isfinite(value) for value in metrics.values() if isinstance(value, float)):
                    raise NonfiniteGroup("Nonfinite group metrics")
                violations = args.drift_limits.violations(metrics)
                report.update(metrics)
                if not violations:
                    report["gradient_norm"] = gradient_norm(groups)
            except NonfiniteGroup as error:
                optimizer.zero_grad(set_to_none=True)
                return report | {"status": "stopped_policy_drift", "violations": [str(error)]}
            if violations:
                optimizer.zero_grad(set_to_none=True)
                return report | {"status": "stopped_policy_drift", "violations": violations}
        with phase(report, "optimizer_step"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return report | {"status": "updated"}


def train(args, manifest, archive):
    import torch

    from data_builder.teacher import lock_directory
    from training.aprs_grpo_step import ADAPTERS, load_policies, parameter_digest

    started = monotonic()
    with lock_directory(args.output):
        plan = args.output / "plan.json"
        if args.resume:
            if json.loads(plan.read_text()) != manifest:
                raise ValueError("Fixed-rollout data, training settings or drift limits changed on resume")
        else:
            if any(path.name != ".lock" for path in args.output.iterdir()):
                raise FileExistsError("Use a new fixed-rollout output directory or --resume")
            write_json(plan, manifest)
        torch.manual_seed(42)
        model, groups = load_policies(manifest["base"], manifest["source_adapter"])
        original = parameter_digest(groups["old"])
        if any(parameter_digest(groups[name]) != original for name in ADAPTERS if name != "old"):
            raise RuntimeError("Initial policies do not share the original EXP008 weights")
        optimizer = torch.optim.AdamW(groups["current"].values(), lr=args.learning_rate, weight_decay=0, foreach=False)
        progress = load_progress(args.output, groups, model, optimizer) if args.resume else Progress()
        if (progress.next_group > len(archive)
                or progress.skipped_zero_variance != sum(group["reward_std"] == 0 for group, _ in archive[:progress.next_group]) or
                args.max_optimizer_steps is not None and args.max_optimizer_steps < progress.optimizer_steps):
            raise ValueError("Requested stop precedes the checkpoint state or cursor is outside the archive")
        (args.output / "metrics").mkdir(exist_ok=True)
        status, stopping_group = "completed", None
        with processor_worker(args) as worker:
            for index in range(progress.next_group, len(archive)):
                if progress.optimizer_steps == args.max_optimizer_steps:
                    status = "reached_optimizer_step_limit"
                    break
                group, rows = archive[index]
                if group["reward_std"] == 0:
                    report = {**group, "group_index": index, "status": "skipped_zero_variance"}
                else:
                    print(f"[EXP009 fixed] group {index + 1}/{len(archive)} {group['group_id']}", flush=True)
                    report = train_group(args, model, groups, optimizer, worker, group, rows, index)
                outcome = report["status"]
                if outcome == "updated":
                    progress = progress.consume()
                elif outcome == "skipped_zero_variance":
                    progress = progress.consume(skipped=True)
                else:
                    status, stopping_group = outcome, group["group_id"]
                if adam_step(optimizer) != progress.optimizer_steps:
                    raise RuntimeError("AdamW state did not follow actual optimizer updates")
                report.update(asdict(progress), optimizer_steps=progress.optimizer_steps)
                write_json(args.output / "metrics" / f"group-{index + 1:06d}.json", report)
                print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
                if stopping_group is not None:
                    break
                if outcome == "updated" and progress.optimizer_steps % args.checkpoint_interval == 0:
                    save_progress(args.output, progress, model, optimizer, groups)
        if any(parameter_digest(groups[name]) != original for name in ("old", "reference")):
            raise RuntimeError("Frozen policies no longer match the original EXP008")
        checkpoint = save_progress(args.output, progress, model, optimizer, groups)
        write_json(args.output / "summary.json", {"status": status, "stopping_group": stopping_group,
                   **asdict(progress), "optimizer_steps": progress.optimizer_steps, "available_groups": len(archive),
                   "checkpoint": checkpoint.name, "old_reference_sha256": original, "seconds": monotonic() - started})
        print(f"[EXP009 fixed] {status}, {progress.optimizer_steps} optimizer steps, "
              f"{progress.skipped_zero_variance} zero-variance skips. Checkpoint: {checkpoint}", flush=True)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, default=ROLLOUT)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--max-behavior-kl", type=float, default=0.02)
    parser.add_argument("--max-clip-fraction", type=float, default=0.25)
    parser.add_argument("--min-effective-sample-fraction", type=float, default=0.80)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="CPU-only archive, reward, and source-weight audit")
    args = parser.parse_args()
    for name in ("rollout", "scores", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if (not 0 < args.learning_rate < math.inf or not 0 <= args.beta < math.inf or not 0 < args.clip < 1
            or args.checkpoint_interval < 1 or (args.max_optimizer_steps is not None and args.max_optimizer_steps < 1)):
        parser.error("Invalid training settings")
    args.drift_limits = DriftLimits(args.max_behavior_kl, args.max_clip_fraction, args.min_effective_sample_fraction)
    setup_local_runtime()
    manifest, groups, fingerprints = inspect_archive(args)
    if args.check_only:
        for relative, digest in fingerprints.items():
            if sha(args.rollout / relative) != digest:
                raise ValueError(f"Rollout changed since rewards were computed: {relative}")
        print(json.dumps(archive_counts(groups), indent=2))
    elif train(args, manifest, groups) == "stopped_backend_mismatch":
        parser.exit(1, "Frozen EXP008 backend probability check failed; training stopped before updating the group.\n")


if __name__ == "__main__":
    main()
