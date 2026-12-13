"""Score completed EXP009 rollout groups using only their archived JSON."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

from configs.paths import ROOT
from evaluation import write_json

ROLLOUT = ROOT / "outputs/rollouts/EXP009_debug10_first"
OUTPUT = ROOT / "outputs/rewards/EXP009_debug10_first"
NORMALIZATION_EPSILON = 1e-8
FINAL_ACTION = {"model_stop": "stop", "step_limit": "move", "invalid_action": None}


@dataclass(frozen=True)
class RewardConfig:
    distance_weight: float = 0.02
    move_penalty: float = -0.1
    success_reward: float = 5.0
    failure_reward: float = -3.0
    stop_visibility: float = 0.8

    def __post_init__(self):
        if (not all(math.isfinite(value) for value in asdict(self).values())
                or self.distance_weight < 0 or self.move_penalty > 0
                or self.success_reward < 0 or self.failure_reward > 0
                or not 0 <= self.stop_visibility <= 1):
            raise ValueError("奖励配置须为有限值，增益非负，惩罚非正，可见率阈值在 [0, 1] 内")


def score_trajectory(doc, config, *, max_steps):
    """Use only executed MOVE transitions and apply one terminal reward."""
    steps, observations = doc["steps"], doc["observations"]
    reason = doc["end_reason"]
    if (reason not in FINAL_ACTION or not 1 <= len(steps) <= max_steps or not observations
            or (reason == "step_limit" and len(steps) != max_steps)):
        raise ValueError("轨迹未完整结束或终止原因无效")
    distances = [item["target_angle_error_deg"] for item in observations]
    visibility = observations[-1]["target_visible_fraction"]
    if not all(0 <= value <= 180 for value in distances) or not 0 <= visibility <= 1:
        raise ValueError("球面角距离或最终可见率超出范围")

    frame = 0
    improvements = []
    for index, step in enumerate(steps):
        action = step["action"]["action"] if step["action"] is not None else None
        expected = FINAL_ACTION[reason] if index == len(steps) - 1 else "move"
        next_frame = frame + int(action == "move")
        if (action != expected or step["observation_index"] != frame
                or step["result_observation_index"] != next_frame or next_frame >= len(distances)):
            raise ValueError(f"第 {index + 1} 步的动作、终止原因或观测索引不一致")
        if action == "move":
            improvements.append(distances[frame] - distances[next_frame])
        frame = next_frame
    if frame != len(observations) - 1:
        raise ValueError("存在未被执行动作引用的观测帧")

    success = reason == "model_stop" and visibility >= config.stop_visibility
    distance_reward = config.distance_weight * math.fsum(improvements)
    step_penalty = config.move_penalty * len(improvements)
    terminal_reward = config.success_reward if success else config.failure_reward
    return {
        "decisions": len(steps), "moves": len(improvements),
        "initial_angle_distance_deg": distances[0], "final_angle_distance_deg": distances[-1],
        "final_visible_fraction": visibility, "end_reason": reason, "success": success,
        "distance_reward": distance_reward, "step_penalty": step_penalty, "terminal_reward": terminal_reward,
        "total_reward": math.fsum((distance_reward, step_penalty, terminal_reward)),
    }


def normalize_advantages(rewards, *, epsilon=NORMALIZATION_EPSILON):
    if not rewards or not all(math.isfinite(value) for value in rewards) or not 0 < epsilon < math.inf:
        raise ValueError("组奖励须为非空的有限值，epsilon 须为正且有限")
    center, spread = mean(rewards), pstdev(rewards)
    advantages = [(value - center) / (spread + epsilon) for value in rewards] if spread else [0.0] * len(rewards)
    return center, spread, advantages


def score_rollout(rollout, config):
    fingerprints = {}

    def read_source(path):
        content = path.read_bytes()
        fingerprints[path.relative_to(rollout).as_posix()] = hashlib.sha256(content).hexdigest()
        return json.loads(content)

    plan = read_source(rollout / "run.json")
    task_ids = plan["task_ids"]
    group_size, max_steps = plan["group_size"], plan["max_steps"]
    if not task_ids or len(set(task_ids)) != len(task_ids) or group_size < 1 or max_steps < 1:
        raise ValueError("Rollout 清单中的任务、组大小或步数上限无效")
    groups = defaultdict(list)
    for path in sorted((rollout / "groups").glob("*/*/trajectory.json")):
        doc = read_source(path)
        if (doc["task_id"] not in task_ids or doc["group_id"] != path.parent.parent.name
                or doc["trajectory_id"] != path.parent.name or doc["policy"] != plan["policy"]
                or doc["generation"] != plan["generation"]):
            raise ValueError(f"轨迹身份、策略或采样参数与 Rollout 清单不一致：{path}")
        groups[doc["task_id"]].append(doc)

    rows, summaries = [], []
    seen_groups = set()
    for task_id in task_ids:
        docs = sorted(groups[task_id], key=lambda doc: doc["group_slot"])
        if ([doc["group_slot"] for doc in docs] != list(range(1, group_size + 1))
                or len({doc["group_id"] for doc in docs}) != 1):
            raise ValueError(f"{task_id} 的组不完整或槽位重复，期望槽位 1 至 {group_size}")
        group_id = docs[0]["group_id"]
        if group_id in seen_groups:
            raise ValueError(f"组 ID 重复：{group_id}")
        seen_groups.add(group_id)
        group_rows = []
        for doc in docs:
            try:
                score = score_trajectory(doc, config, max_steps=max_steps)
            except ValueError as error:
                raise ValueError(f"{doc['trajectory_id']}：{error}") from error
            group_rows.append({
                "task_id": task_id, "group_id": group_id, "trajectory_id": doc["trajectory_id"],
                "group_slot": doc["group_slot"], **score,
            })
        center, spread, advantages = normalize_advantages([row["total_reward"] for row in group_rows])
        for row, advantage in zip(group_rows, advantages, strict=True):
            row["advantage"] = advantage
        rows.extend(group_rows)
        summaries.append({"task_id": task_id, "group_id": group_id, "size": len(docs),
                          "reward_mean": center, "reward_std": spread})

    return {
        "schema_version": 1, "rollout": str(rollout), "source_sha256": fingerprints,
        "reward_config": asdict(config), "distance_unit": "degrees",
        "normalization": {"std": "population", "ddof": 0, "epsilon": NORMALIZATION_EPSILON,
                          "formula": "(reward - group_mean) / (group_std + epsilon)",
                          "zero_variance_advantage": 0.0},
        "generation": plan["generation"], "archived_logprobs_mode": plan["policy"]["logprobs_mode"],
        "groups": summaries, "trajectories": rows,
    }


def publish(output, report):
    if output.exists():
        raise FileExistsError(f"评分输出目录已存在：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = report["trajectories"]
    with TemporaryDirectory(dir=output.parent, prefix=".reward-") as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        write_json(stage / "scores.json", report)
        with (stage / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(output)


def print_scores(rows):
    print(f"{'Trajectory':27} {'Steps':>5} {'MOVE':>4} {'Start°':>8} {'End°':>8} {'Visible':>8} "
          f"{'End reason':15} {'Success':>7} {'Distance':>9} {'Step cost':>9} "
          f"{'Terminal':>9} {'Reward':>9} {'Advantage':>10}")
    for row in rows:
        print(f"{row['trajectory_id']:27} {row['decisions']:5d} {row['moves']:4d} "
              f"{row['initial_angle_distance_deg']:8.3f} {row['final_angle_distance_deg']:8.3f} "
              f"{row['final_visible_fraction']:8.2%} {row['end_reason']:15} "
              f"{('yes' if row['success'] else 'no'):>7} {row['distance_reward']:9.4f} "
              f"{row['step_penalty']:9.4f} {row['terminal_reward']:9.4f} "
              f"{row['total_reward']:9.4f} {row['advantage']:10.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, default=ROLLOUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    defaults = asdict(RewardConfig())
    for key, default in defaults.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=default)
    args = parser.parse_args()
    rollout, output = args.rollout.resolve(), args.output.resolve()
    if output.is_relative_to(rollout) or rollout.is_relative_to(output):
        parser.error("评分输出和原始 Rollout 必须位于独立目录")
    try:
        config = RewardConfig(**{name: getattr(args, name) for name in defaults})
        report = score_rollout(rollout, config)
        publish(output, report)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"评分失败：{error}\n")
    print_scores(report["trajectories"])
    print(f"\nJSON/CSV 已保存至 {output}")


if __name__ == "__main__":
    main()
