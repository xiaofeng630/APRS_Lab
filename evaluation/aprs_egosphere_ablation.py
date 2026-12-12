"""Run EXP010 on the frozen EXP008 Test200 tasks and compare saved trajectories."""

import argparse
import csv
from io import StringIO
from pathlib import Path

import requests

from camera.hikvision import pan_delta
from data_builder.hos_fov_pilot import file_hash
from tools.aprs_annotator.session import atomic_write, write_json
from tools.aprs_annotator.small_fov_session import read_json

from .aprs_test import BENCHMARK, OUTPUT, load_full_selection, run, summarize
from .hos_rollout import ratio

BASELINE = OUTPUT / "EXP008_smallfov_test200"
FORMAL = OUTPUT / "EXP010_smallfov_test200_black_egosphere"
SMOKE = OUTPUT / "EXP010_smallfov_smoke3_black_egosphere"
TIMEOUT = 120
OUTCOMES = {
    (True, True): "both_success",
    (True, False): "baseline_only_success",
    (False, True): "ablation_only_success",
    (False, False): "both_failure",
}
METRICS = (
    "sr_search", "tdr", "mean_steps", "as_search", "repeat_area_rate", "revisit_rate",
    "oscillations", "mean_oscillations", "mean_final_coverage", "wrong_stop_rate",
    "wrong_stop_rate_given_stop",
)


def same_pose(first, second):
    return abs(pan_delta(first["yaw"], second["yaw"])) < 1e-7 and abs(first["pitch"] - second["pitch"]) < 1e-7


def oscillations(doc):
    poses = doc["observations"]
    return sum(same_pose(a, c) and not same_pose(a, b) for a, b, c in zip(poses, poses[1:], poses[2:]))


def group_metrics(tracks):
    stats = summarize(tracks, len(tracks))
    total = sum(oscillations(doc) for doc in tracks.values())
    wrong_stops = sum(doc["metrics"]["wrong_stop"] for doc in tracks.values())
    stats.update(oscillations=total, mean_oscillations=ratio(total, len(tracks)),
                 wrong_stop_rate=ratio(wrong_stops, len(tracks)),
                 wrong_stop_rate_given_stop=ratio(wrong_stops, stats["stops"]))
    return {key: stats[key] for key in METRICS}


def load_tracks(directory, names):
    tracks = {}
    for name in names:
        doc = read_json(directory / "exp008" / name / "trajectory.json")
        if doc["task_id"] != name or doc["end_reason"] not in ("model_stop", "step_limit", "invalid_action"):
            raise ValueError(f"轨迹尚未完成或任务 ID 不匹配：{directory} / {name}")
        tracks[name] = doc
    return tracks


def paired_comparison(baseline, ablation, names):
    counts = dict.fromkeys(OUTCOMES.values(), 0)
    rows = []
    for name in names:
        original, black = baseline[name], ablation[name]
        if original["task"] != black["task"]:
            raise ValueError(f"配对轨迹的任务元数据不一致：{name}")
        outcome = OUTCOMES[original["metrics"]["success"], black["metrics"]["success"]]
        counts[outcome] += 1
        row = {"task_id": name, "category": original["task"]["category"], "outcome": outcome}
        for label, doc in (("baseline", original), ("ablation", black)):
            metrics = doc["metrics"]
            row[f"{label}_end_reason"] = doc["end_reason"]
            for key in ("success", "detected", "decisions", "moves", "revisits", "repeat_pixels",
                        "move_view_pixels", "final_coverage", "wrong_stop"):
                row[f"{label}_{key}"] = metrics[key]
            row[f"{label}_oscillations"] = oscillations(doc)
        rows.append(row)
    original = group_metrics(baseline)
    black = group_metrics(ablation)
    report = {
        "experiment_id": "EXP010", "paired_tasks": len(names), "outcomes": counts,
        "baseline": original, "ablation": black,
        "delta_ablation_minus_baseline": {
            key: black[key] - original[key] if black[key] is not None and original[key] is not None else None
            for key in METRICS
        },
    }
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "run", "compare"))
    args = parser.parse_args()
    output = SMOKE if args.mode == "smoke" else FORMAL
    try:
        baseline_manifest = BASELINE / "manifest.json"
        baseline = read_json(baseline_manifest)
        names = baseline["tasks"]
        if len(names) != 200 or len(set(names)) != 200 or baseline["selection"] != BENCHMARK:
            raise ValueError("基线必须是 200 条互异任务的 benchmark")
        original = load_tracks(BASELINE, names)
        if args.mode == "smoke":
            names = names[:3]
            original = {name: original[name] for name in names}
        if args.mode != "compare":
            dataset = Path(baseline["dataset"])
            model = Path(baseline["adapter_path"]).parent
            catalog = load_full_selection(dataset)
            report = run(dataset, output, model, baseline["endpoint"], BENCHMARK, catalog, {BENCHMARK: names},
                         TIMEOUT, concurrency=baseline["concurrency"], black_egosphere_baseline=BASELINE)
            if not report["complete"]:
                parser.exit(1, "仍有未评分任务，修复后可用原命令续跑。\n")

        source_hash = file_hash(baseline_manifest)
        plan = read_json(output / "manifest.json")
        expected = {**baseline, "tasks": names, "experiment_id": "EXP010", "egosphere_input": "black_rgb",
                    "baseline_manifest_sha256": source_hash, "timeout_seconds": TIMEOUT}
        if plan != expected:
            raise ValueError("全黑结果清单与基线不匹配")
        report, rows = paired_comparison(original, load_tracks(output, names), names)
        report.update(baseline_directory=str(BASELINE), baseline_manifest_sha256=source_hash)
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
        atomic_write(output / "paired_comparison.csv", stream.getvalue().encode("utf-8"))
        write_json(output / "paired_comparison.json", report)
        print(output / "paired_comparison.json")
        print(output / "paired_comparison.csv")
    except (OSError, KeyError, ValueError, RuntimeError, requests.RequestException) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
