"""Construct resumable, unfiltered APRS teacher trajectories. See --help."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import pyarrow.parquet as pq

from .aprs_manual_queue import read_queue
from .aprs_search import (
    HEIGHT, HFOV, MAX_MOVES, MEMORY_SIZE, PITCH_DELTAS, PROMPT,
    STOP_VISIBLE_FRACTION, VFOV, WIDTH, YAW_DELTAS, run_search,
)
from .aprs_visibility import box_angles
from .teacher import accumulate, atomic_write, json_line, lock_directory
from .token_plan import BASE_URL, prompt_key, stream_step, token_plan_client

DEFAULT_MODEL = "qwen3.8-max"
SOURCE = Path("/home/xiaofeng/datasets/APRS_dataset")
OUTPUT = Path("/home/xiaofeng/datasets/APRS_Trajectories")
BUCKETS = ("pending", "success", "failed", "timed_out")
PAUSE_KINDS = ("quota", "rate_limited", "service_rejected")


def save(path, value):
    atomic_write(path, json_line(value))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class RequestJournal:
    def __init__(self, directory, client, key, timeout):
        self.directory = directory
        self.client = client
        self.key = key
        self.timeout = timeout
        self.calls = sum(1 for _ in directory.glob("step-*/request-*.json"))

    def __call__(self, _session, folder, body):
        fingerprint = sha256(json_line(body).encode()).hexdigest()
        files = sorted(folder.glob("request-*.json"))
        saved = [read(path) for path in files]
        if any(attempt["request_sha256"] != fingerprint for attempt in saved):
            raise ValueError("Resumed request does not match the saved prompt, model, or image bytes")
        if any(attempt["state"] == "started" for attempt in saved):
            return {"model": body["model"], "requested": False, "usage": None, "elapsed_seconds": None,
                    "kind": "interrupted", "error": "Request outcome unknown after interruption; not resent"}
        if saved and (saved[-1]["record"].get("kind") not in PAUSE_KINDS or self.calls >= MAX_MOVES):
            return self.restore(folder, saved[-1])
        if self.calls >= MAX_MOVES:
            return {"model": body["model"], "requested": False, "usage": None, "elapsed_seconds": None,
                    "kind": "budget_exhausted", "error": f"Reached the {MAX_MOVES}-request budget"}

        path = folder / f"request-{len(saved) + 1:02d}.json"
        attempt = {"state": "started", "request_sha256": fingerprint, "model": body["model"],
                   "timeout_seconds": self.timeout, "timeout_retries": 0}
        save(path, attempt)
        self.calls += 1
        record, raw = stream_step(self.client, f"{self.directory.name}/{folder.name}", body, self.key)
        if record["reasoning_content"]:
            record["reasoning_content"] = [record["reasoning_content"]]
        else:
            record.pop("reasoning_content")
        attempt.update(state="finished", record=record, raw_response=raw)
        save(path, attempt)
        return self.restore(folder, attempt)

    @staticmethod
    def restore(folder, attempt):
        path = folder / "raw_response.txt"
        if attempt["raw_response"] is not None:
            atomic_write(path, attempt["raw_response"])
        else:
            path.unlink(missing_ok=True)
        return attempt["record"].copy()


def task_name(index):
    return f"row-{index:06d}"


def scan_tasks(split_dir, reserved=()):
    tasks = {}
    for bucket in ("success", "pending", "failed", "timed_out"):
        for directory in sorted((split_dir / bucket).glob("row-*")):
            index = int(directory.name.removeprefix("row-"))
            if index in reserved and bucket != "success":
                continue
            previous = tasks.get(index)
            if previous and previous[1]["status"] in ("success", "failed"):
                continue
            marker = directory / "task.json"
            if marker.exists():
                record = read(marker)
            elif bucket in ("pending", "failed"):
                record = {"status": bucket}
            else:
                raise ValueError(f"Missing task record: {marker}")
            if bucket == "success" and record["status"] != "success":
                raise ValueError(f"Invalid success marker: {marker}")
            if bucket == "failed":
                tasks[index] = directory, {**record, "status": "failed"}
                continue
            if (bucket == "pending" and record["status"] != "success"
                    and (split_dir / "failed" / directory.name).is_dir()):
                continue
            if previous:
                if previous[0] == directory:
                    continue
                if previous[1].get("retry_priority") and bucket == "timed_out":
                    continue
                if previous[1] != {"status": "pending"}:
                    raise ValueError(f"Duplicate task row: {index}")
                # A crash can leave an empty pending folder before its retry marker is saved.
                if any(previous[0].iterdir()):
                    raise ValueError(f"Duplicate task row: {index}")
            expected = split_dir / record["status"] / directory.name
            if expected != directory:
                if expected.exists():
                    raise ValueError(f"Duplicate task directory: {expected}")
                directory.rename(expected)
                directory = expected
            tasks[index] = directory, record
    return tasks


def progress(split_dir, split, row_count, tasks, reserved=()):
    counts = Counter(record["status"] for _, record in tasks.values())
    manual_reserved = len(set(reserved) - tasks.keys())
    counts["pending"] += row_count - len(tasks) - manual_reserved
    summary = {bucket: counts[bucket] for bucket in BUCKETS}
    if manual_reserved:
        summary["manual_reserved"] = manual_reserved
    save(split_dir / "progress.json", {
        "split": split, "total_rows": row_count,
        "counts": summary,
        "tasks": {f"{split}:{index}": {**state, "directory": str(directory.relative_to(split_dir))}
                  for index, (directory, state) in sorted(tasks.items())},
    })
    return counts


def generation_config(model, template, endpoint):
    return {
        "model": model, "endpoint": endpoint, "prompt_sha256": sha256(template.encode()).hexdigest(),
        "camera": {"hfov_deg": HFOV, "vfov_deg": VFOV, "width": WIDTH, "height": HEIGHT},
        "egosphere": {"width": MEMORY_SIZE[0], "height": MEMORY_SIZE[1]},
        "action_space": {"delta_theta": list(YAW_DELTAS), "delta_phi": list(PITCH_DELTAS)},
        "max_api_calls": MAX_MOVES, "stop_visible_fraction": STOP_VISIBLE_FRACTION,
        "enable_thinking": True, "api": "chat/completions", "stream": True, "max_retries": 0,
    }


def finish_task(split_dir, split, index, directory, result):
    frames = result["steps"]
    api = frames[-1]["api"] if frames else None
    kind = (api or {}).get("kind")
    usage = Counter(requests=0, responses_with_usage=0, requests_without_usage=0)
    elapsed = 0.0
    models = set()
    for path in sorted(directory.glob("step-*/request-*.json")):
        attempt = read(path)
        record = attempt.get("record")
        if record is None:
            usage["requests"] += 1
            usage["requests_without_usage"] += 1
        else:
            accumulate(usage, record)
            if record.get("response_model"):
                models.add(record["response_model"])
            elapsed += record["elapsed_seconds"] or 0
    if result["status"] == "stopped":
        status = "success"
    elif kind == "timeout":
        status = "timed_out"
    elif kind in PAUSE_KINDS and usage["requests"] < MAX_MOVES:
        status = "pending"
    else:
        status = "failed"
    state = {
        "id": f"{split}:{index}", "split": split, "parquet_row_index": index, "status": status,
        "outcome": result["status"], "error": result["error"], "failure_kind": kind,
        "moves": result["moves"], "usage": dict(usage), "api_seconds": round(elapsed, 3),
        "models": sorted(models),
        "review_status": result["review_status"],
        "max_visible_fraction": max((f["box_visible_fraction"] for f in frames), default=None),
    }
    marker = directory / "task.json"
    if status == "pending" and marker.exists() and (priority := read(marker).get("retry_priority")):
        state["retry_priority"] = priority
    save(directory / "trajectory.json", {**result, "id": state["id"], "split": split,
                                         "models": state["models"]})
    save(directory / "task.json", state)
    destination = split_dir / status / directory.name
    if destination != directory:
        directory.rename(destination)
    return destination, state


def choose_rows(row_count, tasks, rows, batch_size, reserved=()):
    candidates = list(dict.fromkeys(rows)) if rows else range(row_count)
    eligible = []
    for index in candidates:
        if index in reserved:
            continue
        _, record = tasks.get(index, (None, {"status": "pending"}))
        status = record["status"]
        if status in ("success", "failed"):
            continue
        if status == "timed_out":
            priority = 1
        elif record.get("usage", {}).get("requests", 0) >= MAX_MOVES:
            continue
        else:
            priority = record.get("retry_priority", 3 if index in tasks else 4)
        eligible.append((priority, index))
    return [index for _, index in sorted(eligible, key=lambda item: item[0])[:batch_size]]


def start_task(split_dir, index, tasks):
    name = task_name(index)
    directory = split_dir / "pending" / name
    directory.mkdir(exist_ok=True)
    if index in tasks and tasks[index][1]["status"] == "timed_out":
        save(directory / "task.json", {"status": "pending", "retry_priority": 1})
    # Once the pending marker is durable, archive the previous timeout.
    previous = split_dir / "timed_out" / name
    if previous.exists():
        history = split_dir / ".retry-history"
        history.mkdir(exist_ok=True)
        archive = Path(mkdtemp(prefix=f"{name}-", dir=history))
        previous.rename(archive / "timed_out")
    return directory


def run(args):
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output must be separate directories")
    parquet = source / "data" / f"{args.split}.parquet"
    table = pq.read_table(parquet)
    if args.row and any(not 0 <= index < table.num_rows for index in args.row):
        raise ValueError("--row must be a zero-based Parquet index in the selected split")
    split_dir = output / args.split
    with lock_directory(split_dir):
        for bucket in BUCKETS:
            (split_dir / bucket).mkdir(exist_ok=True)
        origin = {"parquet": str(parquet), "sha256": sha256(parquet.read_bytes()).hexdigest(),
                  "rows": table.num_rows}
        source_record = split_dir / "source.json"
        if source_record.exists() and read(source_record) != origin:
            raise ValueError("Source Parquet changed since this split was initialized")
        if not source_record.exists():
            save(source_record, origin)

        manual_queue = read_queue(output)
        reserved = {item["parquet_row_index"] for item in (manual_queue or {}).get("tasks", [])
                    if item["split"] == args.split}
        tasks = scan_tasks(split_dir, reserved)
        queue = choose_rows(table.num_rows, tasks, args.row, args.batch_size, reserved)
        progress(split_dir, args.split, table.num_rows, tasks, reserved)
        if not queue:
            print("No eligible tasks. No teacher requests sent.", flush=True)
            return 0
        key = prompt_key()
        template = PROMPT.read_text(encoding="utf-8")
        config = generation_config(args.model, template, BASE_URL)
        config["timeout_seconds"] = args.timeout
        print(f"{args.split} rows {queue} · {args.model}", flush=True)
        with token_plan_client(key, args.timeout) as client:
            for index in queue:
                directory = start_task(split_dir, index, tasks)
                config_path = directory / "configuration.json"
                if config_path.exists() and read(config_path) != config:
                    raise ValueError(f"{args.split}:{index} must resume with its original model, endpoint and prompt")
                if not config_path.exists():
                    save(config_path, config)
                row = table.slice(index, 1).to_pylist()[0]
                journal = RequestJournal(directory, client, key, args.timeout)
                try:
                    if not row["image_path"] or not row["Description"] or not (source / row["image_path"]).is_file():
                        raise ValueError("Missing image or instruction")
                    yaw, pitch = row["Pt_Theta"], row["Pt_Phi"]
                    if yaw is None or pitch is None or not (-180 <= yaw <= 180 and -90 <= pitch <= 90):
                        raise ValueError("Invalid initial camera orientation")
                    box = box_angles(row)
                except (TypeError, ValueError) as error:
                    save(directory / "metadata.json", row)
                    result = {"steps": [], "status": "invalid_annotation", "error": str(error),
                              "moves": 0, "review_status": None}
                else:
                    result = run_search(directory, index + 1, row, box, template, key, args.model, journal,
                                        dataset=source, index=index, tag=f"[{args.split}:{index}]")
                tasks[index] = finish_task(split_dir, args.split, index, directory, result)
                _, state = tasks[index]
                progress(split_dir, args.split, table.num_rows, tasks, reserved)
                print(f"{state['id']} {state['status']} | {state['usage']['requests']} API calls", flush=True)
                if state["failure_kind"] in PAUSE_KINDS:
                    print(f"Paused batch: {state['failure_kind']}. Remaining rows were not requested.", flush=True)
                    return 2
                if state["failure_kind"] == "interrupted":
                    return 130
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--row", type=int, action="append", help="Only process this row (repeatable)")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.model = args.model.strip()
    if args.batch_size < 1 or not math.isfinite(args.timeout) or args.timeout <= 0 or not args.model:
        parser.error("Invalid batch size, model or timeout")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("Interrupted. Saved responses will be replayed when the batch resumes.", flush=True)
        return 130
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
