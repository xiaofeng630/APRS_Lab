"""Evaluate a served model against the existing scene-isolated HOS splits."""

import argparse
import json
from dataclasses import asdict
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from configs.paths import ACTION_DIR, image_path
from models.actions import parse_action
from models.inference import SYSTEM_PROMPT, check_service, infer_action
from . import (OUTPUT, add_model_args, error_info, finish_run, inference_settings, new_run,
               positive_int)
from .metrics import summarize

SPLIT_SIZES = {"test": 321, "val": 287}
USER_PREFIX = "Current observation: <image>\nEgoSphere: <image>\nReferring instruction: "


def load_split(dataset_dir, split, limit):
    registry = json.loads((dataset_dir / "dataset_info.json").read_text(encoding="utf-8"))
    registration = registry[f"hos_{split}"]
    if registration["formatting"] != "sharegpt":
        raise ValueError("HOS 评估需要 ShareGPT 注册项")
    columns = registration["columns"]
    manifest = dataset_dir / registration["file_name"]
    data = manifest.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    expected = SPLIT_SIZES[split]
    statistics = dataset_dir / "statistics.json"
    if statistics.is_file():
        info = json.loads(statistics.read_bytes())
        if info.get("scope") == "full paired HOS FOV":
            expected = info["splits"][split]["samples"]
    if len(rows) != expected:
        raise ValueError(f"{manifest} 预期 {expected} 条，实际 {len(rows)} 条")
    samples = []
    for row in rows[:limit]:
        user, assistant = row[columns["messages"]]
        prompt = user["value"]
        if (row[columns["system"]] != SYSTEM_PROMPT or user["from"] != "human"
                or assistant["from"] != "gpt" or not prompt.startswith(USER_PREFIX)):
            raise ValueError(f"样本与训练 Prompt 不一致：{row['trajectory_id']} / {row['step']}")
        target = prompt[len(USER_PREFIX):]
        images = row[columns["images"]]
        if len(images) != 2 or not target.strip() or "<image>" in target or "<|" in target:
            raise ValueError(f"无效双图输入：{row['trajectory_id']} / {row['step']}")
        samples.append({
            "sample_id": row.get("sample_id", f"{row['trajectory_id']}_step_{row['step']:03d}"),
            "scene_id": row["scene_id"], "trajectory_id": row["trajectory_id"], "step": row["step"],
            "orientation_deg": row["orientation_deg"], "target": target, "images": images,
            "expected": parse_action(assistant["value"]),
        })
    return samples, manifest, sha256(data).hexdigest()


def predict(sample, manifest, inference):
    row = dict(sample, action=None, json_action=None, raw_response=None, error=None, elapsed_seconds=None)
    try:
        images = []
        row["image_sha256"] = []
        for name in sample["images"]:
            path = Path(name)
            path = image_path(path) if path.is_absolute() else manifest.parent / path
            data = path.read_bytes()
            row["image_sha256"].append(sha256(data).hexdigest())
            with Image.open(BytesIO(data)) as image:
                images.append(np.asarray(image.convert("RGB")))
        pan, tilt = sample["orientation_deg"]
        result = infer_action(*images, sample["target"], pan=pan, tilt=tilt, **inference)
        row.update(action=asdict(result.action) if result.action else None,
                   raw_response=result.raw_response, elapsed_seconds=result.elapsed_seconds,
                   diagnostics=result.diagnostics, usage=result.usage, reported_model=result.model)
        if result.action is not None:
            row["json_action"] = {"action": result.action.action}
            if result.action.action == "move":
                row["json_action"].update(delta_theta=result.action.delta_theta, delta_phi=result.action.delta_phi)
        elif result.diagnostics["response_accepted"]:
            try:
                row["json_action"] = parse_action(result.diagnostics["content"])
            except (ValueError, TypeError):
                pass
        if result.validation_error is not None:
            kind = ("model_mismatch" if result.diagnostics["model_mismatch"] else
                    "response_error" if not result.diagnostics["response_received"] else
                    "incomplete_response" if not result.diagnostics["response_accepted"] else
                    "invalid_json_action" if row["json_action"] is None else "invalid_pose_action")
            row["error"] = {"type": kind, "message": result.validation_error}
    except (OSError, ValueError) as error:
        row["error"] = error_info(error, inference["api_key"])
        row["error"]["type"] = "input_error"
    return row


def run(args, *, output=OUTPUT):
    config, connection = inference_settings(args)
    samples, manifest, manifest_hash = load_split(args.dataset_dir, args.split, args.limit)
    config.update(split=args.split, samples=len(samples), manifest_sha256=manifest_hash,
                  dataset_dir=str(manifest.parent.resolve()),
                  selection="manifest_prefix")
    resume = getattr(args, "resume", None)
    if resume:
        directory = resume.resolve(strict=True)
    else:
        directory, _ = new_run(args, "offline", config, connection, output)
    with (directory / ".lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        record = json.loads((directory / "summary.json").read_bytes())
        expected_record = {k: connection[k] for k in ("backend", "base_url", "served_model")}
        expected_record.update(model=args.model, model_revision=args.model_revision, mode="offline")
        previous_config = {k: v for k, v in record["evaluation_config"].items() if k != "ordered_image_sha256"}
        if previous_config != config or any(record.get(k) != v for k, v in expected_record.items()):
            raise ValueError(f"续跑配置与原评测不一致：{directory}")
        return run_samples(args, connection, config, directory, record, samples, manifest)


def run_samples(args, connection, config, directory, record, samples, manifest):
    journal = directory / "predictions.jsonl"
    rows = []
    if journal.exists():
        with journal.open("rb+") as file:
            while raw := file.readline():
                if not raw.endswith(b"\n"):
                    file.truncate(file.tell() - len(raw))
                    break
                rows.append(json.loads(raw))
    if len(rows) > len(samples) or any(
        any(row.get(key) != value for key, value in sample.items())
        for row, sample in zip(rows, samples)
    ):
        raise ValueError(f"已有预测与清单顺序不一致：{journal}")
    if (record["status"] == "completed" and len(rows) == len(samples)
            and "ordered_image_sha256" in record["evaluation_config"]):
        return "completed"
    status, failure = "completed", None
    images_hash = sha256()
    for row in rows:
        for digest in row.get("image_sha256", []):
            images_hash.update(bytes.fromhex(digest))
    try:
        if len(rows) < len(samples):
            check_service(**connection)
        inference = dict(connection, **config["generation"], timeout=args.timeout, strict_response=True)
        with journal.open("a", encoding="utf-8") as file:
            for sample in samples[len(rows):]:
                row = predict(sample, manifest, inference)
                if getattr(args, "retry_service_errors", False) and row["error"] and row["error"]["type"] in (
                    "response_error", "input_error", "model_mismatch"
                ):
                    status, failure = "failed", row["error"]
                    break
                rows.append(row)
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                file.flush()
                for digest in row.get("image_sha256", []):
                    images_hash.update(bytes.fromhex(digest))
                label = f"{row['trajectory_id']}/{row['step']}"
                elapsed = row["elapsed_seconds"]
                seconds = f"{elapsed:.2f}s" if elapsed is not None else "无耗时"
                outcome = row["error"]["message"] if row["error"] else row["action"]
                print(f"[{len(rows)}/{len(samples)}] {label} {seconds} {outcome}", flush=True)
                if row["error"] and row["error"]["type"] in ("input_error", "model_mismatch"):
                    status, failure = "failed", row["error"]
                    break
    except KeyboardInterrupt as error:
        status, failure = "interrupted", error_info(error, connection["api_key"])
    except Exception as error:
        status, failure = "failed", error_info(error, connection["api_key"])
    metrics = summarize(rows)
    # An unavailable service cannot produce a comparable evaluation.
    if status == "completed" and metrics["errors"].get("response_error") == len(samples):
        status, failure = "failed", {"type": "response_error", "message": "所有请求均未正常完成"}
    config["ordered_image_sha256"] = images_hash.hexdigest()
    record["evaluation_config"] = config
    finish_run(directory, record, status=status, manifest=str(manifest), error=failure, metrics=metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    if failure:
        print(f"{status}: {failure['message']}", flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--split", choices=tuple(SPLIT_SIZES), default="test")
    parser.add_argument("--limit", type=positive_int, help="按清单顺序只取前 N 条")
    parser.add_argument("--dataset-dir", type=Path, default=ACTION_DIR)
    parser.add_argument("--resume", type=Path, help="原评测目录。核对配置后继续写入预测")
    try:
        status = run(parser.parse_args())
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    return {"completed": 0, "failed": 1, "interrupted": 130}[status]


if __name__ == "__main__":
    raise SystemExit(main())
