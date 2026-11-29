"""Compare saved evaluations that share the same evaluation configuration."""

import argparse
import csv
import json
import re

from . import OUTPUT, SCHEMA_VERSION, model_id, new_run_dir, utc_now, write_json

RUN_ID = re.compile(r"\d{8}T\d{12}Z-[a-f0-9]{8}")
OFFLINE_METRICS = ("json_valid_rate", "usable_action_rate", "action_type_accuracy", "yaw_mae_deg",
                   "pitch_mae_deg", "stop_precision", "stop_recall", "mean_inference_seconds")
LIVE_METRICS = ("search_steps", "executed_moves", "yaw_travel_deg", "pitch_travel_deg", "total_rotation_deg",
                "search_seconds", "revisits", "final_coverage", "model_stopped")


def read_run(output, model, mode, run_id):
    parent = output / model_id(model) / mode
    if run_id is None:
        run_id = max((path.name for path in parent.iterdir() if path.is_dir() and RUN_ID.fullmatch(path.name)),
                     default=None) if parent.is_dir() else None
    if not run_id or not RUN_ID.fullmatch(run_id):
        raise ValueError(f"{model} 没有可读取的 {mode} 运行 ID")
    path = parent / run_id / "summary.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if ((record["schema_version"], record["model"], record["mode"], record["run_id"])
            != (SCHEMA_VERSION, model, mode, run_id) or record["status"] != "completed"):
        raise ValueError(f"运行未完成或记录不匹配：{path}")
    return record


def compare(models, mode, run_ids=None, *, output=OUTPUT):
    if len(set(models)) != len(models) or len(models) < 2:
        raise ValueError("至少指定两个不同的模型")
    if run_ids is not None and len(run_ids) != len(models):
        raise ValueError("--run-ids 数量须与 --models 一致")
    records = [read_run(output, model, mode, run_id)
               for model, run_id in zip(models, run_ids or [None] * len(models))]
    config = records[0]["evaluation_config"]
    for record in records[1:]:
        other = record["evaluation_config"]
        differences = sorted(key for key in config.keys() | other.keys() if config.get(key) != other.get(key))
        if differences:
            raise ValueError(f"{record['model']} 的评估配置不一致：{', '.join(differences)}")
    table = []
    for record in records:
        metrics = record["metrics"]
        row = {"model": record["model"], "served_model": record["served_model"], "run_id": record["run_id"]}
        if mode == "offline":
            if metrics["samples"] != config["samples"]:
                raise ValueError(f"{record['model']} 的预测条数与配置不符")
            row["samples"] = metrics["samples"]
            for name in OFFLINE_METRICS:
                row[name] = metrics[name]["value"]
                row[f"{name}_n"] = metrics[name]["denominator"]
        else:
            if not config["scene"]:
                raise ValueError("实机对比要求每次使用相同的 --scene")
            row.update({name: metrics[name] for name in LIVE_METRICS})
            row.update(human_confirmed_success=record["human_confirmed_success"], reason=record["reason"])
        table.append(row)

    directory = new_run_dir(output / "comparisons")
    write_json(directory / "comparison.json", {
        "schema_version": SCHEMA_VERSION, "created_at": utc_now(), "mode": mode,
        "evaluation_config": config, "source_runs": records, "rows": table,
    })
    with (directory / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("指标\t" + "\t".join(models))
    for key in list(table[0])[3:]:
        values = [row[key] for row in table]
        print(key + "\t" + "\t".join("—" if value is None else
                                      f"{value:.4f}" if isinstance(value, float) else str(value)
                                      for value in values))
    print(f"对比目录 {directory}", flush=True)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--run-ids", nargs="+", help="依次指定模型的运行 ID，默认各取最新一次")
    args = parser.parse_args()
    try:
        compare(args.models, args.mode, args.run_ids)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
