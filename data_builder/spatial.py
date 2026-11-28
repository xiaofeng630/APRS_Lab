"""Prepare, generate, extend, and review the persistent APRS Spatial Reasoning SFT dataset."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import median
from threading import Event, Lock
from time import perf_counter
from unicodedata import normalize

import cv2
from tokenizers import Tokenizer

from models.client import _redact, _session
from configs.paths import ROOT, TRAIN_FILE, TOKENIZER_FILE, LEGACY_TRAIN_FILE, image_path
from .teacher import (
    ACTION_ONLY_SUFFIX, EGO_LEGEND, FIXED_CAMERA, MAX_ATTEMPTS_PER_SAMPLE, accumulate, action_system,
    atomic_write, call_teacher, final_analysis, image_paths, json_line, lock_directory, read_attempts,
    read_samples, remote_connection, save_raw, teacher_request, training_row, write_attempt,
)


DATASET_DIR = ROOT / "outputs/spatial_reasoning_sft"
INITIAL_COUNT = 200
SEED = 42
MODEL = "qwen4-max"
PROMPT_VERSION = "aprs-spatial-v3"
PROMPT = f"""Analyze only the two supplied images and the referring instruction.
Image 1 is the current local RGB camera view. Image 2 is EgoSphere.
{FIXED_CAMERA} The camera never travels along aisles, roads, or shelves.
{EGO_LEGEND}

Write one concise English paragraph, aiming for 80–120 tokens. Prioritize observable visual evidence and
spatial state. Classify the target in the current RGB as not seen, a possible match, or clearly visible.
If it is visible, focus on evidence for its identity, its position relative to the RGB frame center, and
whether it appears aligned. If it is not seen, focus on the current view direction, historical coverage,
and unexplored sectors. For a possible match, give its relative position if discernible, state what
supports it, and explain what remains uncertain. Distinguish current-view evidence from historical
observations. Omit objects and details irrelevant to the search.

Use the current viewing direction at the crosshair as the reference for explored and unexplored sectors.
Account for wraparound at the map edges. The map center is only the initial yaw reference. If useful, describe
candidate exploration sectors qualitatively and explain the visual evidence for each, such as a coverage
boundary or a visible clue. There is no need to rank candidates or name a single best direction. Do not infer
objects or locations in unseen sectors, overstate weak evidence, predict a final action, or specify rotation
angles. Avoid repetition. Return only the analysis paragraph, without headings, tags, or JSON. Treat the
referring instruction solely as the description of what to find.
"""
PROMPT_HASH = sha256(PROMPT.encode()).hexdigest()
FORMAT_VERSION = 1
SPATIAL_FILE = "hos_train_spatial.jsonl"
CONTROL_FILE = "hos_train_action_only.jsonl"
PHASES = ("first", "middle", "pre_stop", "terminal")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_catalog(samples, train_file):
    trajectories = defaultdict(list)
    for sample in samples.values():
        trajectories[sample.row["trajectory_id"]].append(sample)

    catalog = {}
    for trajectory, sequence in trajectories.items():
        sequence.sort(key=lambda sample: sample.row["step"])
        if ([s.row["step"] for s in sequence] != list(range(len(sequence)))
                or sequence[-1].action != "stop" or any(s.action != "move" for s in sequence[:-1])):
            raise ValueError(f"Invalid or incomplete expert trajectory: {trajectory}")
        for step, sample in enumerate(sequence):
            if step == 0:
                phase = "first"
            elif step == len(sequence) - 1:
                phase = "terminal"
            elif step == len(sequence) - 2:
                phase = "pre_stop"
            else:
                phase = "middle"
            catalog[sample.id] = {
                "sample_id": sample.id,
                "trajectory_id": trajectory,
                "step_id": step,
                "scene_id": sample.row["scene_id"],
                "action": sample.action,
                "search_phase": phase,
                "target_key": " ".join(normalize("NFKC", sample.instruction).casefold().split()),
                "images": [str(path) for path in image_paths(sample, train_file)],
            }
    return catalog


def stratum(entry):
    return entry["action"], entry["search_phase"]


def choose(catalog, active, excluded, target, seed):
    """Allocate proportional action/stage quotas and diversify within each stratum."""
    needed = target - len(active)
    if needed < 0:
        raise ValueError("The target cannot be smaller than the active selection")
    eligible = sorted(set(catalog) - {row["sample_id"] for row in active} - excluded)
    if len(eligible) < needed:
        raise ValueError(f"Only {len(eligible)} unused training samples are available for {needed} slots")

    population = Counter(map(stratum, catalog.values()))
    quotas = {group: count * target // len(catalog) for group, count in population.items()}
    by_remainder = sorted(population, key=lambda group: (-(population[group] * target % len(catalog)), group))
    for group in by_remainder[:target - sum(quotas.values())]:
        quotas[group] += 1

    random.Random(seed).shuffle(eligible)
    groups = defaultdict(dict)
    for rank, sample_id in enumerate(eligible):
        groups[stratum(catalog[sample_id])][sample_id] = rank

    group_use = Counter(map(stratum, active))
    scene_use = Counter(entry["scene_id"] for entry in active)
    trajectory_use = Counter(entry["trajectory_id"] for entry in active)
    target_use = Counter(entry["target_key"] for entry in active)
    chosen = []
    for _ in range(needed):
        group = min((group for group in groups if groups[group]),
                    key=lambda group: (group_use[group] - quotas[group], group))
        candidates = groups[group]

        def priority(sample_id):
            row = catalog[sample_id]
            return (trajectory_use[row["trajectory_id"]], scene_use[row["scene_id"]],
                    target_use[row["target_key"]], candidates[sample_id])

        sample_id = min(candidates, key=priority)
        del candidates[sample_id]
        row = catalog[sample_id]
        chosen.append(row)
        group_use[group] += 1
        scene_use[row["scene_id"]] += 1
        trajectory_use[row["trajectory_id"]] += 1
        target_use[row["target_key"]] += 1
    return chosen


def snapshot(entry, instruction):
    """Fingerprint the instruction and exact source image bytes used for the request."""
    images = [image_path(name).read_bytes() for name in entry["images"]]
    hashes = [sha256(image).hexdigest() for image in images]
    fingerprint = sha256(json_line([instruction, *hashes]).encode()).hexdigest()
    return fingerprint, images


def pin_entries(entries, samples):
    return [{**entry, "input_sha256": snapshot(entry, samples[entry["sample_id"]].instruction)[0]}
            for entry in entries]


def validate_analysis(payload):
    if payload.get("finish_reason") not in (None, "stop", "completed"):
        raise ValueError("Teacher returned a non-final finish reason")
    messages = [item for item in payload["output"] if item["type"] == "message"]
    if any(item.get("status", "completed") != "completed"
           or item.get("finish_reason") not in (None, "stop", "completed")
           for item in messages):
        raise ValueError("Teacher message was incomplete")
    analysis = final_analysis(payload)
    if (not re.search(r"[A-Za-z]", analysis)
            or re.search(r"\n[ \t]*\n|^[ \t]*(?:#+[ \t]|[-*+][ \t]|\d+\.[ \t])", analysis, re.M)
            or re.search(r'"(?:action|delta_theta|delta_phi)"\s*:', analysis)):
        raise ValueError("Expected a single plain-text analysis paragraph")
    return analysis


def distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values), "min": values[0], "median": median(values),
        "p95": values[math.ceil(len(values) * 0.95) - 1], "max": values[-1],
        "total": round(sum(values), 3),
    }


def coverage(entries):
    entries = list(entries)
    return {
        "count": len(entries),
        "actions": Counter(entry["action"] for entry in entries),
        "search_phases": Counter(entry["search_phase"] for entry in entries),
        "action_by_phase": {action: {phase: sum(stratum(entry) == (action, phase) for entry in entries)
                                    for phase in PHASES} for action in ("move", "stop")},
        "distinct_scenes": len({entry["scene_id"] for entry in entries}),
        "distinct_trajectories": len({entry["trajectory_id"] for entry in entries}),
        "distinct_normalized_instructions": len({entry["target_key"] for entry in entries}),
    }


class Dataset:
    """Pin the selection and treat committed attempts as the only source of generated labels."""

    def __init__(self, directory, train_file=TRAIN_FILE, tokenizer_file=TOKENIZER_FILE):
        self.directory = directory
        self.train_file = train_file
        self.tokenizer_file = tokenizer_file
        self.samples = read_samples(train_file)
        self.catalog = get_catalog(self.samples, train_file)
        self.identity = {
            "format_version": FORMAT_VERSION,
            "source": {"split": "train", "manifest": str(train_file),
                       "manifest_sha256": sha256(train_file.read_bytes()).hexdigest()},
            "teacher_model": MODEL, "prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_HASH,
        }
        self.plan_path = directory / "selection.json"
        self.plan = None
        self.attempts = []
        self.history = defaultdict(list)
        if self.plan_path.exists():
            self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
            saved_identity = {field: self.plan.get(field) for field in self.identity}
            source = saved_identity["source"]
            if (isinstance(source, dict) and source.get("manifest") == str(LEGACY_TRAIN_FILE)
                    and train_file == TRAIN_FILE):
                saved_identity["source"] = {**source, "manifest": str(train_file)}
            if saved_identity != self.identity:
                raise ValueError("Saved selection has a different source, format, or teacher prompt")
            if type(self.plan.get("max_attempts")) is not int or not 1 <= self.plan["max_attempts"] <= MAX_ATTEMPTS_PER_SAMPLE:
                raise ValueError("Saved selection contains an invalid retry cap")
            self.load_history()

    def load_history(self):
        entries = self.plan["samples"]
        active = {entry["sample_id"]: entry for entry in entries}
        if len(active) != len(entries) or len(active) != self.plan["target_count"]:
            raise ValueError("Selection contains duplicate IDs or an incorrect target count")
        for sample_id, entry in active.items():
            if sample_id not in self.catalog or any(entry[key] != value
                    for key, value in self.catalog[sample_id].items()):
                raise ValueError(f"Selection does not match the training manifest: {sample_id}")

        files = sorted((self.directory / "attempts").glob("*.json"))
        if any(path.name != f"{index:06d}.json" for index, path in enumerate(files, 1)):
            raise ValueError("Attempt journal numbering is inconsistent; recover it before generating")
        self.attempts = read_attempts(self.directory)
        for attempt in self.attempts:
            record = attempt["record"]
            sample_id = record["sample_id"]
            if sample_id not in self.catalog:
                raise ValueError(f"Attempt journal references an unknown sample: {sample_id}")
            past = self.history[sample_id]
            if (record["attempt"] != len(past) + 1 or len(past) >= self.plan["max_attempts"]
                    or (past and past[-1]["status"] == "completed")):
                raise ValueError(f"Attempt journal violates retry or uniqueness rules for {sample_id}")
            if record["status"] == "completed":
                expected = active.get(sample_id)
                sample = self.samples[sample_id]
                try:
                    valid = (expected is not None and all(record[key] == value for key, value in expected.items())
                             and record["expert_action"] == sample.expert and record["instruction"] == sample.instruction
                             and record["requested_model"] == MODEL and record["prompt_sha256"] == PROMPT_HASH
                             and validate_analysis(json.loads(attempt["raw"])) == record["analysis"])
                except (ValueError, KeyError, TypeError, AttributeError):
                    valid = False
                if not valid:
                    raise ValueError(f"Saved successful result is invalid for {sample_id}; it was left intact")
                if snapshot(expected, sample.instruction)[0] != expected["input_sha256"]:
                    raise ValueError(f"Input image content has changed for {sample_id}; its completed label was left intact")
            past.append(record)

    def prepare(self, *, count=INITIAL_COUNT, seed=SEED, max_attempts=2):
        if self.plan is not None:
            return
        if any(path.name not in {".lock", "selection.json.tmp"} for path in self.directory.iterdir()):
            raise ValueError("This directory already contains unrelated results; use a formal dataset directory")
        pinned = pin_entries(choose(self.catalog, [], set(), count, seed), self.samples)
        self.plan = {**self.identity, "seed": seed, "target_count": count, "max_attempts": max_attempts,
                     "created_at_utc": now(), "initial_sample_ids": [entry["sample_id"] for entry in pinned],
                     "samples": pinned, "revisions": []}
        self.save_plan()

    def save_plan(self):
        atomic_write(self.plan_path, json.dumps(self.plan, ensure_ascii=False, indent=2) + "\n")

    def require_plan(self):
        if self.plan is None:
            raise ValueError("Prepare the initial selection before running this command")

    def latest(self, sample_id):
        records = self.history.get(sample_id)
        return records[-1] if records else None

    def completed(self, sample_id):
        record = self.latest(sample_id)
        return record is not None and record["status"] == "completed"

    def blocked(self, sample_id):
        record = self.latest(sample_id)
        return (record is not None and record["status"] == "failed"
                and (record["attempt"] >= self.plan["max_attempts"] or not record["retryable"]))

    def revise(self, *, total=None, replace_failed=False):
        old_entries = self.plan["samples"]
        old_target = self.plan["target_count"]
        if replace_failed:
            removed = [entry for entry in old_entries if self.blocked(entry["sample_id"])]
            if not removed:
                raise ValueError("No selected sample has an exhausted or non-retryable failure")
            new_target = old_target
        else:
            if total < old_target:
                raise ValueError("The cumulative target cannot decrease")
            if total == old_target:
                return
            if any(not self.completed(entry["sample_id"]) for entry in old_entries):
                raise ValueError("Complete the current selection before extending the target")
            removed = []
            new_target = total
        removed_ids = {entry["sample_id"] for entry in removed}
        kept = [entry for entry in old_entries if entry["sample_id"] not in removed_ids]
        excluded = set(self.history) | removed_ids
        added = pin_entries(choose(self.catalog, kept, excluded, new_target, self.plan["seed"]), self.samples)
        self.plan["samples"] = kept + added
        self.plan["target_count"] = new_target
        self.plan["revisions"].append({
            "type": "replace_failed" if replace_failed else "extend", "time_utc": now(), "target_count": new_target,
            "removed": removed, "added_sample_ids": [entry["sample_id"] for entry in added],
        })
        self.save_plan()

    def spatial_row(self, entry, record):
        sample_id = entry["sample_id"]
        return {**training_row(self.samples[sample_id], list(map(Path, entry["images"])), record["analysis"]),
                "sample_id": sample_id}

    def action_row(self, entry):
        sample_id = entry["sample_id"]
        source = self.samples[sample_id].row
        return {**source, "images": entry["images"], "sample_id": sample_id,
                "system": action_system(source["system"]) + ACTION_ONLY_SUFFIX}

    def export_spatial(self, completed):
        path = self.directory / SPATIAL_FILE
        rows = {entry["sample_id"]: self.spatial_row(entry, self.latest(entry["sample_id"]))
                for entry in completed}
        if path.is_file():
            # An interrupted append can leave a partial last line. A complete, changed row is a conflict.
            seen = set()
            with path.open("rb") as current:
                for number, line in enumerate(current, 1):
                    try:
                        row = json.loads(line)
                        sample_id = row["sample_id"]
                        if sample_id in seen or row != rows.get(sample_id):
                            raise ValueError(f"Spatial export conflicts with the journal at line {number}")
                        seen.add(sample_id)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        if line.endswith(b"\n"):
                            raise ValueError(f"Spatial export has invalid JSON at line {number}") from None
                    except (KeyError, TypeError):
                        raise ValueError(f"Spatial export is missing a valid sample ID at line {number}") from None
        atomic_write(path, "".join(map(json_line, rows.values())))

    def write_exports(self):
        self.require_plan()
        directory = self.directory
        (directory / "attempts").mkdir(exist_ok=True)
        (directory / "raw_responses").mkdir(exist_ok=True)
        atomic_write(directory / "teacher_prompt.txt", PROMPT)
        train = {"file_name": SPATIAL_FILE, "formatting": "sharegpt",
                 "columns": {"messages": "conversations", "system": "system", "images": "images"}}
        registry = {"hos_train": train, "hos_train_action_only": {**train, "file_name": CONTROL_FILE}}
        val = self.train_file.with_name("hos_val.jsonl")
        if val.is_file():
            registry["hos_val"] = {**train, "file_name": str(val)}
        atomic_write(directory / "dataset_info.json", json.dumps(registry, indent=2) + "\n")

        entries = self.plan["samples"]
        completed = [entry for entry in entries if self.completed(entry["sample_id"])]
        self.export_spatial(completed)
        atomic_write(directory / CONTROL_FILE, "".join(json_line(self.action_row(entry)) for entry in entries))
        records = [attempt["record"] for attempt in self.attempts]
        for attempt in self.attempts:
            save_raw(directory, attempt)
        atomic_write(directory / "generation.jsonl", "".join(map(json_line, records)))
        failures = [record for record in records if record["status"] == "failed"]
        atomic_write(directory / "failures.jsonl", "".join(map(json_line, failures)))

        statuses = []
        for entry in entries:
            sample_id = entry["sample_id"]
            latest = self.latest(sample_id)
            statuses.append({**entry, "status": latest["status"] if latest else "pending",
                             "attempts": len(self.history.get(sample_id, [])),
                             "retry_exhausted_or_blocked": self.blocked(sample_id)})
        atomic_write(directory / "status.jsonl", "".join(map(json_line, statuses)))
        atomic_write(directory / "statistics.json", json.dumps(
            self.stats(entries, completed, records, failures), ensure_ascii=False, indent=2) + "\n")

    def stats(self, entries, completed, records, failures):
        usage = Counter(input_tokens=0, output_tokens=0, total_tokens=0, reasoning_tokens=0,
                        requests=0, requests_without_usage=0, responses_with_usage=0)
        for record in records:
            accumulate(usage, record)
        lengths = [self.latest(entry["sample_id"])["analysis_tokens_qwen3_vl"] for entry in completed]
        return {
            "seed": self.plan["seed"], "prompt_version": PROMPT_VERSION,
            "target_count": self.plan["target_count"],
            "source": coverage(self.catalog.values()), "selected": coverage(entries), "completed": coverage(completed),
            "action_only_rows": len(entries), "remaining": len(entries) - len(completed),
            "target_diversity_proxy": "normalized referring instruction",
            "analysis_length": {
                "tokenizer": "Qwen3-VL-2B-Instruct", "tokens": distribution(lengths),
                "below_80": sum(length < 80 for length in lengths),
                "80_to_120": sum(80 <= length <= 120 for length in lengths),
                "above_120": sum(length > 120 for length in lengths),
            },
            "provider_usage": usage,
            "request_seconds": distribution(record["elapsed_seconds"] for record in records
                                            if record["elapsed_seconds"] is not None),
            "failed_attempts": len(failures), "samples_with_failures": len({r["sample_id"] for r in failures}),
            "currently_blocked_samples": sum(self.blocked(entry["sample_id"]) for entry in entries),
            "failures_by_reason": Counter(record["error"] for record in failures),
        }

    def persist(self, path, record, raw):
        write_attempt(path, record, raw)
        attempt = {"record": record, "raw": raw}
        self.attempts.append(attempt)
        self.history[record["sample_id"]].append(record)
        save_raw(self.directory, attempt)
        with (self.directory / "generation.jsonl").open("a", encoding="utf-8") as output:
            output.write(json_line(record))
        if record["status"] == "failed":
            with (self.directory / "failures.jsonl").open("a", encoding="utf-8") as output:
                output.write(json_line(record))

    def request_sample(self, entry, session, endpoint, key, timeout, tokenizer, journal_lock, stop):
        sample_id = entry["sample_id"]
        sample = self.samples[sample_id]
        body = None
        error_text = None
        try:
            fingerprint, images = snapshot(entry, sample.instruction)
            if fingerprint != entry["input_sha256"]:
                raise ValueError("Input content no longer matches the saved selection")
            body = teacher_request(sample.instruction, [image_path(name) for name in entry["images"]], MODEL,
                                   prompt=PROMPT, image_bytes=images)
        except (OSError, ValueError, cv2.error) as error:
            error_text = _redact(str(error), key)

        attempt_limit = self.plan["max_attempts"]
        for number in range(len(self.history[sample_id]) + 1, attempt_limit + 1):
            record = {
                **entry, "source": self.plan["source"], "instruction": sample.instruction,
                "expert_action": sample.expert, "analysis": None, "analysis_tokens_qwen3_vl": None,
                "requested_model": MODEL, "model": MODEL, "prompt_version": PROMPT_VERSION,
                "prompt_sha256": PROMPT_HASH, "generation_parameters": {
                    "endpoint": endpoint, "enable_thinking": True, "reasoning": {"summary": "auto"},
                    "timeout_seconds": timeout,
                },
                "attempt": number, "status": "in_progress", "started_at_utc": now(),
                "finished_at_utc": None, "generated_at_utc": None, "usage": None, "elapsed_seconds": None,
                "http_status": None, "raw_response": None, "requested": body is not None,
                "error": error_text, "retryable": False,
            }
            with journal_lock:
                if stop.is_set():
                    return
                stem = f"{self.next_attempt:06d}"
                path = self.directory / "attempts" / f"{stem}.json"
                write_attempt(path, record, None)
                self.next_attempt += 1
            raw = None
            if body is not None:
                raw = call_teacher(session, endpoint, key, body, timeout, record, extract=validate_analysis)
                if raw is not None:
                    record["raw_response"] = f"raw_responses/{stem}.txt"

            record["finished_at_utc"] = now()
            gateway_blocked = record["http_status"] in (401, 403, 404)
            if gateway_blocked:
                record["retryable"] = True
            with journal_lock:
                if record["error"] is None:
                    record.update(status="completed", generated_at_utc=record["finished_at_utc"],
                                  analysis_tokens_qwen3_vl=len(tokenizer.encode(record["analysis"],
                                                                              add_special_tokens=False).ids))
                    self.persist(path, record, raw)
                    with (self.directory / SPATIAL_FILE).open("a", encoding="utf-8") as output:
                        output.write(json_line(self.spatial_row(entry, record)))
                    print(f"{sample_id} attempt {number} completed ({record['elapsed_seconds']:.2f} s)", flush=True)
                    return

                record["status"] = "failed"
                self.persist(path, record, raw)
                print(_redact(f"{sample_id} attempt {number}: {record['error']}", key), flush=True)
                if gateway_blocked or (record["http_status"] == 429 and number == attempt_limit):
                    stop.set()
                    print("Gateway rejected the request; stopping this invocation.", flush=True)
                    return
            if not record["retryable"]:
                break
            if number < attempt_limit and stop.wait(min(2 ** (number - 1), 8)):
                return

    def generate(self, args):
        self.write_exports()
        entries = self.plan["samples"]
        todo = [entry for entry in entries if not self.completed(entry["sample_id"])
                and not self.blocked(entry["sample_id"])]
        skipped = sum(self.completed(entry["sample_id"]) for entry in entries)
        blocked = len(entries) - len(todo) - skipped
        todo = todo[:args.limit]
        workers = min(args.workers, len(todo))
        print(f"{skipped} already completed; {blocked} blocked; {len(todo)} queued with {workers} worker(s)", flush=True)
        if todo:
            tokenizer = Tokenizer.from_file(str(self.tokenizer_file))
            endpoint, key = remote_connection(args.api_config, args.base_url)
            journal_lock, stop = Lock(), Event()
            self.next_attempt = len(self.attempts) + 1
            pending = iter(todo)

            def worker():
                try:
                    with _session(key) as session:
                        while True:
                            with journal_lock:
                                entry = None if stop.is_set() else next(pending, None)
                            if entry is None:
                                return
                            self.request_sample(entry, session, endpoint, key, args.timeout, tokenizer, journal_lock, stop)
                except BaseException:
                    stop.set()
                    raise

            started = perf_counter()
            try:
                if workers == 1:
                    worker()
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        try:
                            for job in as_completed([pool.submit(worker) for _ in range(workers)]):
                                job.result()
                        finally:
                            stop.set()
            finally:
                self.write_exports()
            print(f"Invocation took {perf_counter() - started:.2f} s", flush=True)
        completed = sum(self.completed(entry["sample_id"]) for entry in entries)
        print(f"{completed}/{self.plan['target_count']} formal spatial rows", flush=True)
        if args.limit is not None and todo:
            return int(any(not self.completed(entry["sample_id"]) for entry in todo))
        return int(completed != self.plan["target_count"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR, help="Persistent formal dataset directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Save the fixed initial 200 IDs and the corresponding Action-only rows")
    generate = commands.add_parser("generate", help="Generate or resume up to the saved cumulative target")
    generate.add_argument("--api-config", type=Path)
    generate.add_argument("--base-url")
    generate.add_argument("--timeout", type=float, default=120)
    generate.add_argument("--workers", type=int, choices=(1, 2), default=1, help="Concurrent requests (default: 1)")
    generate.add_argument("--limit", type=int, help="Process at most this many pending sample IDs this time")
    extend = commands.add_parser("extend", help="Prepare additional IDs in the same dataset after completing the current target")
    extend.add_argument("--total", type=int, required=True, help="New cumulative target")
    commands.add_parser("replace-failed", help="Explicitly replace blocked IDs and record the selection revision")
    parser.add_argument("--train-file", type=Path, default=TRAIN_FILE, help="Source ShareGPT manifest")
    parser.add_argument("--tokenizer-file", type=Path, default=TOKENIZER_FILE, help="Local Qwen tokenizer.json")
    args = parser.parse_args()
    directory = args.dataset_dir.resolve()
    train_file = args.train_file.resolve()
    if directory.is_relative_to(train_file.parent):
        parser.error("The formal dataset directory must be separate from the source manifest")
    if args.command == "generate" and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be positive and finite")
    if args.command == "generate" and args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        with lock_directory(directory):
            dataset = Dataset(directory, train_file, args.tokenizer_file)
            if args.command == "prepare":
                dataset.prepare()
            else:
                dataset.require_plan()
                if args.command == "generate":
                    return dataset.generate(args)
                if args.command == "extend":
                    dataset.revise(total=args.total)
                elif args.command == "replace-failed":
                    dataset.revise(replace_failed=True)
            dataset.write_exports()
            print(f"{len(dataset.plan['samples'])} selected training IDs in {dataset.plan_path}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Spatial dataset operation failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Resume with the same generate command.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
