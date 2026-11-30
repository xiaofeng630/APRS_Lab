"""Construct resumable, unfiltered APRS teacher trajectories. See --help."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from .aprs_search import (
    DEFAULT_MODEL, HEIGHT, HFOV, MAX_MOVES, MEMORY_SIZE, PITCH_DELTAS, PROMPT,
    STOP_VISIBLE_FRACTION, VFOV, WIDTH, YAW_DELTAS, request_once, run_search,
)
from .aprs_visibility import box_angles
from .teacher import accumulate, atomic_write, json_line, lock_directory, remote_connection

SOURCE = Path("/home/xiaofeng/datasets/APRS_dataset")
OUTPUT = Path("/home/xiaofeng/datasets/APRS_Trajectories")
BUCKETS = ("pending", "success", "failed", "timed_out")
PAUSE_KINDS = ("quota", "rate_limited", "service_rejected")


def save(path, value):
    atomic_write(path, json_line(value))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def provider_details(raw, record):
    if raw is None:
        record["kind"] = "timeout" if (record.get("error") or "").endswith("Timeout") else "transport"
        return
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    reasoning = []

    def collect(value):
        if isinstance(value, dict):
            if value.get("reasoning_content") is not None:
                reasoning.append(value["reasoning_content"])
            for part in value.values():
                collect(part)
        elif isinstance(value, list):
            for part in value:
                collect(part)

    collect(payload)
    if reasoning:
        record["reasoning_content"] = reasoning
    if isinstance(payload.get("output"), list):
        items = [item for item in payload["output"] if isinstance(item, dict) and item.get("type") == "reasoning"]
        if items:
            record["provider_reasoning"] = items

    status = record.get("http_status")
    error = payload.get("error")
    if not error and record.get("error"):
        error = {key: payload[key] for key in ("code", "message") if key in payload}
    if error:
        record["provider_error"] = error
    # Match non-success error payloads only. A successful model can mention these words.
    words = str(error).lower().replace("_", "").replace("-", "").replace(" ", "")
    if record.get("error") and (status == 402 or any(term in words for term in (
        "insufficientbalance", "insufficientquota", "balanceinsufficient", "quotaexceeded",
        "quotaexhausted", "arrearage", "overdue", "freequota", "余额不足", "欠费", "额度耗尽",
    ))):
        record["kind"] = "quota"
    elif status == 429:
        record["kind"] = "rate_limited"
    elif status == 408:
        record["kind"] = "timeout"
    elif status in (401, 403, 404):
        record["kind"] = "service_rejected"
    elif record.get("error"):
        record["kind"] = "response_error"


class RequestJournal:
    def __init__(self, directory, endpoint, key, timeout, timeout_retries, retry_timeouts):
        self.directory = directory
        self.endpoint = endpoint
        self.key = key
        self.timeout = timeout
        self.timeout_retries = timeout_retries
        self.retry_timeouts = retry_timeouts
        self.calls = sum(1 for _ in directory.glob("step-*/request-*.json"))

    def __call__(self, session, folder, body):
        fingerprint = sha256(json_line(body).encode()).hexdigest()
        files = sorted(folder.glob("request-*.json"))
        saved = [read(path) for path in files]
        if any(attempt["request_sha256"] != fingerprint for attempt in saved):
            raise ValueError("Resumed request does not match the saved prompt, model, or image bytes")
        if any(attempt["state"] == "started" for attempt in saved):
            return {"model": body["model"], "requested": False, "usage": None, "elapsed_seconds": None,
                    "kind": "interrupted", "error": "Request outcome unknown after interruption; not resent"}
        last = saved[-1]["record"] if saved else None
        if last is not None and last.get("kind") not in ("timeout", *PAUSE_KINDS):
            return self.restore(folder, saved[-1])

        timeout_count = sum(attempt["record"].get("kind") == "timeout" for attempt in saved)
        allowance = 1 + self.timeout_retries
        if not self.retry_timeouts:
            allowance -= timeout_count
        while self.calls < MAX_MOVES and allowance > 0:
            path = folder / f"request-{len(saved) + 1:02d}.json"
            attempt = {"state": "started", "request_sha256": fingerprint, "model": body["model"],
                       "timeout_seconds": self.timeout, "timeout_retries": self.timeout_retries}
            save(path, attempt)
            self.calls += 1
            record, raw = request_once(session, self.endpoint, self.key, body, self.timeout)
            provider_details(raw, record)
            attempt.update(state="finished", record=record, raw_response=raw)
            save(path, attempt)
            saved.append(attempt)
            allowance -= 1
            if record.get("kind") != "timeout":
                break
            print(f"{self.directory.name}/{folder.name} timeout ({self.calls}/{MAX_MOVES} API calls)", flush=True)
        if saved:
            return self.restore(folder, saved[-1])
        return {"model": body["model"], "requested": False, "usage": None, "elapsed_seconds": None,
                "kind": "budget_exhausted", "error": f"Reached the {MAX_MOVES}-request budget"}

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


def scan_tasks(split_dir):
    tasks = {}
    for bucket in BUCKETS:
        for directory in sorted((split_dir / bucket).glob("row-*")):
            index = int(directory.name.removeprefix("row-"))
            marker = directory / "task.json"
            if marker.exists():
                record = read(marker)
                expected = split_dir / record["status"] / directory.name
                if expected != directory:
                    if expected.exists():
                        raise ValueError(f"Duplicate task directory: {expected}")
                    directory.rename(expected)
                    directory = expected
            elif bucket == "pending":
                record = {"status": "pending"}
            else:
                raise ValueError(f"Missing task record: {marker}")
            previous = tasks.get(index)
            if previous is not None and previous[0] != directory:
                raise ValueError(f"Duplicate task row: {index}")
            tasks[index] = directory, record
    return tasks


def progress(split_dir, split, row_count, tasks):
    counts = Counter(record["status"] for _, record in tasks.values())
    counts["pending"] += row_count - len(tasks)
    save(split_dir / "progress.json", {
        "split": split, "total_rows": row_count,
        "counts": {bucket: counts[bucket] for bucket in BUCKETS},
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
        "enable_thinking": True, "reasoning": {"summary": "auto"},
    }


def finish_task(split_dir, split, index, directory, result):
    frames = result["steps"]
    api = frames[-1]["api"] if frames else None
    kind = (api or {}).get("kind")
    usage = Counter(requests=0, responses_with_usage=0, requests_without_usage=0)
    elapsed = 0.0
    for path in sorted(directory.glob("step-*/request-*.json")):
        attempt = read(path)
        record = attempt.get("record")
        if record is None:
            usage["requests"] += 1
            usage["requests_without_usage"] += 1
        else:
            accumulate(usage, record)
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
        "review_status": result["review_status"],
        "max_visible_fraction": max((f["box_visible_fraction"] for f in frames), default=None),
    }
    save(directory / "trajectory.json", {**result, "id": state["id"], "split": split})
    save(directory / "task.json", state)
    destination = split_dir / status / directory.name
    if destination != directory:
        directory.rename(destination)
    return destination, state


def choose_rows(row_count, tasks, rows, batch_size, retry_timeouts):
    if rows:
        candidates = list(dict.fromkeys(rows))
    else:
        candidates = sorted(tasks)
        if not retry_timeouts:
            candidates.extend(index for index in range(row_count) if index not in tasks)
    target = "timed_out" if retry_timeouts else "pending"
    selected = []
    for index in candidates:
        _, record = tasks.get(index, (None, {"status": "pending"}))
        if record["status"] == target and record.get("usage", {}).get("requests", 0) < MAX_MOVES:
            selected.append(index)
            if len(selected) == batch_size:
                break
    return selected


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

        tasks = scan_tasks(split_dir)
        queue = choose_rows(table.num_rows, tasks, args.row, args.batch_size, args.retry_timeouts)
        progress(split_dir, args.split, table.num_rows, tasks)
        if not queue:
            print("No eligible tasks. No teacher requests sent.", flush=True)
            return 0
        endpoint, key = remote_connection(args.api_config, args.base_url)
        template = PROMPT.read_text(encoding="utf-8")
        config = generation_config(args.model, template, endpoint)
        print(f"{args.split} rows {queue} · {args.model}", flush=True)
        for index in queue:
            directory, state = tasks.get(index, (split_dir / "pending" / task_name(index), {"status": "pending"}))
            directory.mkdir(exist_ok=True)
            config_path = directory / "configuration.json"
            if config_path.exists() and read(config_path) != config:
                raise ValueError(f"{args.split}:{index} must resume with its original model, endpoint and prompt")
            if not config_path.exists():
                save(config_path, config)
            if state["status"] == "timed_out":
                save(directory / "task.json", {**state, "status": "pending"})
                pending = split_dir / "pending" / directory.name
                directory.rename(pending)
                directory = pending
            row = table.slice(index, 1).to_pylist()[0]
            journal = RequestJournal(directory, endpoint, key, args.timeout, args.timeout_retries,
                                     args.retry_timeouts)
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
            progress(split_dir, args.split, table.num_rows, tasks)
            print(f"{state['id']} {state['status']} | {state['usage']['requests']} API calls", flush=True)
            if state["failure_kind"] in PAUSE_KINDS:
                print(f"Paused batch: {state['failure_kind']}. Remaining rows were not requested.", flush=True)
                return 2
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--row", type=int, action="append", help="Only process this row (repeatable)")
    parser.add_argument("--retry-timeouts", action="store_true", help="Only resume timed-out rows with budget")
    parser.add_argument("--timeout-retries", type=int, default=1, help="Extra attempts at a timed-out step")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", help="HTTPS API base including /v1")
    parser.add_argument("--api-config", type=Path, help="Existing JSON credentials")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.model = args.model.strip()
    if (args.batch_size < 1 or not 0 <= args.timeout_retries < MAX_MOVES
            or not math.isfinite(args.timeout) or args.timeout <= 0 or not args.model):
        parser.error("Invalid batch size, model, timeout or retry count")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("Interrupted. Saved responses will be replayed when the batch resumes.", flush=True)
        return 130
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
