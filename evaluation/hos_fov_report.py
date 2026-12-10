"""Summarize the six HOS FOV test runs and their common MOVE samples."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from models.actions import yaw_error
from . import write_json
from .hos_fov import MODELS, VIEWS, group_dir
from .metrics import summarize

METRICS = ("json_valid_rate", "usable_action_rate", "action_type_accuracy", "yaw_mae_deg", "pitch_mae_deg",
           "stop_precision", "stop_recall", "stop_f1", "mean_inference_seconds")


def angle_error(row):
    actual, expected = row["action"], row["expected"]
    if actual and actual["action"] == expected["action"] == "move":
        return {"yaw": yaw_error(actual["delta_theta"], expected["delta_theta"]),
                "pitch": abs(actual["delta_phi"] - expected["delta_phi"])}
    return None


def compile_report(suite):
    metrics, joined, settings, source_hashes, token_ranges = {}, {}, set(), {}, {}
    for view in VIEWS:
        for model in MODELS:
            name = f"{model}/{view}"
            directory = group_dir(suite, "full", view, model)
            if directory is None:
                raise ValueError(f"Missing full evaluation: {name}")
            summary = json.loads((directory / "summary.json").read_bytes())
            rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
            config = summary["evaluation_config"]
            if summary["status"] != "completed" or len(rows) != 231 or len({r["sample_id"] for r in rows}) != 231:
                raise ValueError(f"Incomplete evaluation: {name}")
            settings.add(json.dumps({k: v for k, v in config.items() if k not in
                                     ("dataset_dir", "ordered_image_sha256")}, sort_keys=True))
            digest = config["ordered_image_sha256"]
            if source_hashes.setdefault(view, digest) != digest:
                raise ValueError(f"Input image bytes differ between models: {view}")
            metrics[name] = summarize(rows)
            lengths = [row["usage"]["prompt_tokens"] for row in rows if row.get("usage")]
            token_ranges[name] = {
                "count": len(lengths), "min": min(lengths, default=None), "max": max(lengths, default=None),
            }
            for row in rows:
                if row["reported_model"] != summary["served_model"]:
                    raise ValueError(f"Wrong reported model: {name}")
                sample = joined.setdefault(row["sample_id"], {
                    "sample_id": row["sample_id"], "expected": row["expected"], "target": row["target"],
                    "orientation_deg": row["orientation_deg"], "predictions": {},
                })
                if any(sample[k] != row[k] for k in ("expected", "target", "orientation_deg")):
                    raise ValueError(f"Inconsistent sample: {row['sample_id']}")
                sample["predictions"][name] = {"action": row["action"], "angle_error_deg": angle_error(row)}
    if (len(settings) != 1 or len(set(source_hashes.values())) != 2 or len(joined) != 231
            or any(set(s["predictions"]) != set(metrics) for s in joined.values())):
        raise ValueError("Evaluation inputs, settings or sample IDs do not pair")

    def common(names):
        matched = [r for r in joined.values() if all(r["predictions"][n]["angle_error_deg"] is not None for n in names)]
        return {
            "count": len(matched), "sample_ids": [r["sample_id"] for r in matched],
            "mae_deg": {n: {axis: mean(r["predictions"][n]["angle_error_deg"][axis] for r in matched)
                            if matched else None for axis in ("yaw", "pitch")} for n in names},
        }

    cross = {}
    for model in MODELS:
        large, small = (f"{model}/{view}" for view in VIEWS)
        item = common((large, small))
        item["small_minus_large_deg"] = {
            axis: item["mae_deg"][small][axis] - item["mae_deg"][large][axis] if item["count"] else None
            for axis in ("yaw", "pitch")
        }
        counts = {"both": 0, "large_only": 0, "small_only": 0, "neither": 0}
        for sample in joined.values():
            expected, predictions = sample["expected"]["action"], sample["predictions"]
            a, b = (predictions[n]["angle_error_deg"] for n in (large, small))
            sample.setdefault("small_minus_large_deg", {})[model] = (
                {axis: b[axis] - a[axis] for axis in ("yaw", "pitch")} if a is not None and b is not None else None
            )
            flags = tuple(bool(predictions[n]["action"] and predictions[n]["action"]["action"] == expected)
                          for n in (large, small))
            counts[{(True, True): "both", (True, False): "large_only",
                    (False, True): "small_only", (False, False): "neither"}[flags]] += 1
        item["correct_action_type"] = counts
        cross[model] = item
    return {
        "metrics": metrics, "prompt_token_ranges": token_ranges,
        "common_move_all_six": common(tuple(metrics)), "paired_fov_by_model": cross,
        "common_move_by_fov": {v: common(tuple(f"{m}/{v}" for m in MODELS)) for v in VIEWS},
    }, joined


def plot(suite, report):
    from training.runtime import setup_local_runtime

    setup_local_runtime()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    shared = report["common_move_all_six"]
    for ax, key, label in zip(axes.flat, ("action_type_accuracy", "stop_f1", "yaw", "pitch"),
                              ("Action Type Accuracy (%)", "STOP F1 (%)", "Yaw MAE (°)", "Pitch MAE (°)"), strict=True):
        for i, view in enumerate(VIEWS):
            names = [f"{m}/{view}" for m in MODELS]
            data = ([100 * report["metrics"][n][key]["value"] for n in names] if key not in ("yaw", "pitch")
                    else [shared["mae_deg"][n][key] for n in names])
            if all(value is not None for value in data):
                ax.bar([x + (i - 0.5) * .36 for x in range(3)], data, .36, label=view)
        ax.set_xticks(range(3), ("Base 4B", "EXP006", "EXP007"))
        ax.set_ylabel(label)
        ax.set_title(f"Common correct MOVE (n={shared['count']})" if key in ("yaw", "pitch") else "HOS Test (n=231 per group)")
        if key not in ("yaw", "pitch"):
            ax.set_ylim(0, 100)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncol=2)
    fig.savefig(suite / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    suite = parser.parse_args().suite
    report, rows = compile_report(suite)
    write_json(suite / "comparison.json", report)
    with (suite / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "fov", "samples", *METRICS))
        for name, metrics in report["metrics"].items():
            writer.writerow((*name.split("/"), metrics["samples"], *(metrics[k]["value"] for k in METRICS)))
    with (suite / "paired_predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in rows.values():
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    plot(suite, report)


if __name__ == "__main__":
    main()
