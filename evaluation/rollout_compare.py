"""Compare two saved Dog rollout runs by sample_id. No inference is performed."""

import argparse
import json
import math
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from camera.hikvision import Observation, pan_delta
from memory.projection import perspective_to_erp
from tools.aprs_annotator.geometry import box_visibility
from tools.aprs_annotator.samples import SAMPLE_NAME

from . import OUTPUT, model_id, write_json

THRESHOLD = 0.80
GRID = (720, 360)
ROLLOUT_REQUEST_DEFAULTS = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 64, "strict_response": True,
                            "image_min_pixels": 65536, "image_max_pixels": 737280}
ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError)
OUTCOMES = ("both_success", "left_only", "right_only", "both_failed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def unique_fields(items):
        result = dict(items)
        require(len(result) == len(items), f"duplicate JSON keys in {path}")
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def number(value, minimum, maximum):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def pt(value):
    yaw, pitch = value["yaw_deg"], value["pitch_deg"]
    require(number(yaw, -180, 180) and number(pitch, -90, 90), "invalid PT")
    return yaw, pitch


def same_pt(a, b):
    return abs(pan_delta(a[0], b[0])) <= 1e-8 and abs(a[1] - b[1]) <= 1e-8


def load_run(directory, tag, sft_override):
    manifest = read_json(directory / "manifest.json")
    require(tag in manifest["models"], f"{tag} missing in {directory}/manifest.json")
    limit = manifest["max_steps"]
    require(type(limit) is int and limit > 0, f"invalid step limit in {directory}")
    samples = manifest["samples"]
    require(samples and all(SAMPLE_NAME.fullmatch(name) for name in samples), f"invalid samples in {directory}")
    require(manifest["selection"]["selected_samples"] == len(samples), f"wrong selected_samples in {directory}")
    sft = sft_override or Path(manifest["sft"])
    stats = read_json(sft / "statistics.json")
    registry = read_json(sft / "dataset_info.json")
    splits, panoramas = {}, {}
    for split in ("train", "val", "test"):
        for panorama in stats["splits"][split]["panorama_files"]:
            require(panorama not in panoramas, f"split panorama duplicated: {panorama}")
            panoramas[panorama] = split
        if split == "train":
            continue
        path = sft / registry[f"dog_{split}"]["file_name"]
        names = {json.loads(line)["trajectory_id"].removeprefix("local_")
                 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
        require(len(names) == stats["splits"][split]["trajectories"], f"wrong trajectory count in {path}")
        for name in names:
            require(SAMPLE_NAME.fullmatch(name) and name not in splits, f"invalid split ID: {name}")
            splits[name] = split
    camera = {key: stats["camera"][key] for key in ("hfov_deg", "vfov_deg", "rgb_size", "egosphere_size")}
    require(all(number(camera[key], 0, 180) and 0 < camera[key] < 180
                for key in ("hfov_deg", "vfov_deg")), f"invalid FOV in {sft}")
    return manifest, splits, panoramas, camera


def sample_metadata(source, name, entry, camera):
    path = Path(source) / name / "meta.json"
    if not path.is_file():
        return None
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == entry["metadata_sha256"], "source metadata hash changed")
    meta = json.loads(raw)
    require(meta["sample_id"] == name and meta["image_name"] == entry["panorama"], "source identity mismatch")
    require(all(meta[key] == camera[key] for key in ("hfov_deg", "vfov_deg", "rgb_size")),
            "source camera disagrees with SFT statistics")
    return meta


def visibility(observation, orientation, meta, camera):
    fraction = observation.get("box_visible_fraction")
    rebuilt = fraction is None
    if rebuilt:
        if meta is None:
            return None, False
        x0, y0, x1, y1 = meta["bbox_xyxy"]
        width, height = meta["panorama_size"]
        fraction = box_visibility({"Box_X": x0, "Box_Y": y0, "Box_W": x1 - x0, "Box_H": y1 - y0,
                                   "Img_W": width, "Img_H": height}, *orientation,
                                  hfov=camera["hfov_deg"], vfov=camera["vfov_deg"])
    require(number(fraction, 0, 1), "invalid box_visible_fraction")
    require(observation.get("visibility_threshold_met", fraction >= THRESHOLD) is (fraction >= THRESHOLD),
            "saved visibility threshold disagrees")
    return fraction, rebuilt


def exploration(poses, camera, first_hit):
    width, height = GRID
    edges = np.linspace(np.pi / 2, -np.pi / 2, height + 1)
    weights = -np.diff(np.sin(edges))
    seen = np.zeros((height, width), dtype=bool)
    pixel = np.zeros((1, 1, 3), dtype=np.uint8)
    before, after = [], []
    for index, (yaw, pitch) in enumerate(poses):
        # A single dummy pixel suffices: the frustum mask is independent of RGB and source resolution.
        view = Observation(pixel, yaw + 180, pitch, 1.0, camera["hfov_deg"], camera["vfov_deg"], 1, 1, "", index)
        _, mask = perspective_to_erp(view, width, height)
        if index:
            total = np.count_nonzero(mask, axis=1) @ weights
            overlap = float((np.count_nonzero(mask & seen, axis=1) @ weights) / total) if total else None
            (after if first_hit is not None and index > first_hit else before).append(overlap)
        seen |= mask
    return before, after


def complete_mean(values):
    return mean(values) if values and None not in values else None


def task_metrics(doc, name, limit, camera, meta):
    require(doc["sample_id"] == name, "trajectory sample_id differs from directory")
    initial, target = pt(doc["initial_orientation"]), pt(doc["target_orientation"])
    if meta:
        require(same_pt(initial, (meta["initial_yaw_deg"], meta["initial_pitch_deg"])),
                "initial PT differs from source")
        require(same_pt(target, (meta["final_yaw_deg"], meta["final_pitch_deg"]))
                and doc["scene_id"] == meta["source_sha256"] and doc["instruction"] == meta["description"],
                "trajectory target differs from source")
    observations, steps = doc["observations"], doc["steps"]
    require(observations and 0 < len(steps) <= limit, "empty or over-budget trajectory")
    poses, fractions, rebuilt_count = [], [], 0
    for index, obs in enumerate(observations):
        require(obs["index"] == index, "observation indices are not contiguous")
        position = pt(obs["orientation"])
        fraction, rebuilt = visibility(obs, position, meta, camera)
        poses.append(position)
        fractions.append(fraction)
        rebuilt_count += rebuilt
    require(same_pt(initial, poses[0]), "first observation differs from initial PT")
    reason = doc["end_reason"]
    endings = {"model_stop": "stop", "step_limit": "move", "invalid_action": None, "api_error": None}
    require(reason in endings, f"unknown end_reason: {reason}")
    require(reason != "step_limit" or len(steps) == limit, "step_limit before decision cap")
    moves, stops, times, rotations = 0, 0, [], []
    for index, step in enumerate(steps):
        action = (step["action"] or {}).get("action")
        expected = "move" if index < len(steps) - 1 else endings[reason]
        require(action == expected, f"unexpected action at decision {index}")
        require(step["index"] == index and step["observation_index"] == moves
                and same_pt(pt(step["before"]), poses[moves]), f"invalid before PT/index at decision {index}")
        previous = moves
        moves += action == "move"
        stops += action == "stop"
        require(step["result_observation_index"] == moves and moves < len(poses)
                and same_pt(pt(step["after"]), poses[moves]), f"invalid result PT/index at decision {index}")
        if action == "move":
            rotations.append((abs(pan_delta(poses[moves][0], poses[previous][0])),
                              abs(poses[moves][1] - poses[previous][1])))
        api = step.get("api") or {}
        require(api.get("requested", True) is True, f"unrequested decision {index}")
        elapsed = api.get("elapsed_seconds")
        times.append(elapsed if number(elapsed, 0, math.inf) else None)
    require(moves + 1 == len(poses), "unreferenced observations")
    first = next((i for i, v in enumerate(fractions) if v is not None and v >= THRESHOLD), None)
    discovered = True if first is not None else (None if None in fractions else False)
    hit_known = None not in fractions[:first]
    success = (fractions[-1] >= THRESHOLD if fractions[-1] is not None else None) if stops else False
    wrong_stop = (not success if success is not None else None) if stops else False
    saved = doc.get("metrics", {})
    expected_metrics = {"moves": moves, "model_requests": len(steps), "first_80pct_step": first,
                        "success": success, "valid_stop": success, "wrong_stop": wrong_stop,
                        "final_box_visible_fraction": fractions[-1], "end_reason": reason}
    for key, expected in expected_metrics.items():
        if (key == "first_80pct_step" and not hit_known
                or key in {"success", "valid_stop", "wrong_stop", "final_box_visible_fraction"} and expected is None):
            continue
        require(key not in saved or saved[key] == expected, f"saved metrics.{key} disagrees with steps")
    api_timeout = reason == "api_error" and bool(re.search(r"timed?\s*out|timeout|超时", str(steps[-1].get("error", "")),
                                                          re.IGNORECASE))
    before, after = exploration(poses, camera, first) if hit_known else (None, None)
    search_rotation = rotations[:first] if hit_known else []
    post_hit_rotation = rotations[first:] if hit_known and first is not None else []
    return {
        "initial": initial, "target": target, "scene_id": doc["scene_id"], "instruction": doc["instruction"],
        "moves": moves, "decisions": len(steps), "stops": stops, "success": success, "discovered": discovered,
        "first_hit_move": first if hit_known else None,
        "hit_timing_known": hit_known, "highest_visibility": max(fractions) if None not in fractions else None,
        "initial_visibility": fractions[0],
        "final_visibility": fractions[-1], "end_reason": reason, "wrong_stop": wrong_stop, "api_timeout": api_timeout,
        "failure_type": None if success is not False else ("wrong_stop" if wrong_stop else "api_timeout" if api_timeout else reason),
        "search_moves": len(before) if before is not None else None, "post_hit_moves": len(after) if after is not None else None,
        "search_overlap": complete_mean(before), "post_hit_overlap": complete_mean(after),
        "yaw_deg": sum(yaw for yaw, _ in rotations), "pitch_deg": sum(pitch for _, pitch in rotations),
        "search_yaw_deg": sum(yaw for yaw, _ in search_rotation) if hit_known else None,
        "search_pitch_deg": sum(pitch for _, pitch in search_rotation) if hit_known else None,
        "post_hit_yaw_deg": sum(yaw for yaw, _ in post_hit_rotation) if hit_known else None,
        "post_hit_pitch_deg": sum(pitch for _, pitch in post_hit_rotation) if hit_known else None,
        "inference_total_seconds": sum(times) if None not in times else None,
        "inference_step_seconds": complete_mean(times), "timed_decisions": sum(v is not None for v in times),
        "visibility": fractions, "visibility_rebuilt": rebuilt_count, "source_metadata_verified": meta is not None,
    }


def average(rows, field):
    return complete_mean([row[field] for row in rows])


def total(rows, field):
    values = [row[field] for row in rows]
    return sum(values) if None not in values else None


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def model_summary(rows, shared):
    successful = [r for r in rows if r["success"]]
    found = [r for r in rows if r["discovered"]]
    successes, discoveries, stops = (total(rows, key) for key in ("success", "discovered", "stops"))
    metrics = {
        "tasks": len(rows),
        "successful_tasks": successes,
        "discovered_tasks": discoveries,
        "initially_discovered": sum(v >= THRESHOLD for v in (r["initial_visibility"] for r in rows))
        if all(r["initial_visibility"] is not None for r in rows) else None,
        "sr": ratio(successes, len(rows)),
        "tdr": ratio(discoveries, len(rows)),
        "mean_highest_visibility": average(rows, "highest_visibility"),
        "mean_first_hit_move": average(found, "first_hit_move") if discoveries is not None else None,
        "stops": stops,
        "stop_precision": ratio(successes, stops),
        "success_after_discovery": ratio(successes, discoveries),
        "wrong_stops": total(rows, "wrong_stop"),
        "step_limit": sum(r["end_reason"] == "step_limit" for r in rows),
        "api_timeouts": total(rows, "api_timeout"),
        "invalid_actions": sum(r["end_reason"] == "invalid_action" for r in rows),
        "other_api_errors": sum(r["end_reason"] == "api_error" and not r["api_timeout"] for r in rows),
        "timed_decisions": total(rows, "timed_decisions"),
        "decisions": total(rows, "decisions"),
        "mean_step_inference_seconds": ratio(total(rows, "inference_total_seconds"), total(rows, "decisions")),
        "mean_task_inference_seconds": average(rows, "inference_total_seconds"),
    }
    for field in ("moves", "decisions"):
        metrics[f"mean_{field}"] = average(rows, field)
        metrics[f"mean_{field}_success"] = average(successful, field) if successes is not None else None
        metrics[f"mean_{field}_shared_success"] = average(shared, field)
    for phase in ("search", "post_hit"):
        count = f"{phase}_moves"
        overlap = f"{phase}_overlap"
        phase_moves = total(rows, count)
        available = [r for r in rows if r[count] and r[overlap] is not None]
        metrics[f"{phase}_moves"] = phase_moves
        metrics[f"{phase}_overlap_measured_moves"] = total(available, count)
        metrics[f"mean_{phase}_moves"] = average(rows, count)
        weighted = sum(r[overlap] * r[count] for r in available)
        metrics[f"mean_{overlap}"] = ratio(weighted, phase_moves) if total(available, count) == phase_moves else None
    for phase in ("", "search_", "post_hit_"):
        for axis in ("yaw_deg", "pitch_deg"):
            key = f"{phase}{axis}"
            metrics[f"total_{key}"] = total(rows, key) if rows else None
            metrics[f"mean_{key}"] = average(rows, key)
    return metrics


def compare(runs, tags, sft_overrides):
    records = [load_run(path, tag, override) for path, tag, override in zip(runs, tags, sft_overrides)]
    (a, split_a, pano_a, cam_a), (b, split_b, pano_b, cam_b) = records
    settings = []
    for manifest, camera in ((a, cam_a), (b, cam_b)):
        settings.append({
            "max_steps": manifest["max_steps"], "camera_from_sft_statistics": camera,
            "success_condition": f"model_stop and final visibility >= {THRESHOLD}",
            "inference_as_recorded": manifest.get("inference"),
            "legacy_inference_from_rollout_code": ROLLOUT_REQUEST_DEFAULTS,
            "legacy_default_timeout_seconds": 120,
            "system_prompt_sha256": manifest.get("system_prompt_sha256"),
            "legacy_prompt_note": "Original Dog rollout used the default SYSTEM; no runtime hash was saved."
            if "system_prompt_sha256" not in manifest else None,
            "egosphere_mode": manifest.get("egosphere_mode", "raw"),
        })
    mismatches = []
    if a["max_steps"] != b["max_steps"]:
        mismatches.append("decision caps differ")
    if cam_a != cam_b:
        mismatches.append("camera configurations differ")
    if split_a != split_b or pano_a != pano_b:
        mismatches.append("SFT split mappings differ")
    if a.get("inference") is not None and b.get("inference") is not None and a["inference"] != b["inference"]:
        mismatches.append("recorded inference settings differ")
    saved_dirs = [{p.name for p in (path / tag).iterdir() if p.is_dir()} if (path / tag).is_dir() else set()
                  for path, tag in zip(runs, tags)]
    ids = set(a["samples"]) | set(b["samples"]) | set(split_a) | set(split_b) | set.union(*saved_dirs)
    pairs = []
    for name in sorted(ids):
        entries = [manifest["samples"].get(name) for manifest in (a, b)]
        problems = list(mismatches)
        if entries[0] != entries[1]:
            problems.append("manifest entries differ")
        split = split_a.get(name, split_b.get(name, "other_nontrain"))
        panorama = next((entry["panorama"] for entry in entries if entry is not None), None)
        panorama_split = pano_a.get(panorama, pano_b.get(panorama, "unassigned"))
        if split in ("val", "test") and panorama is not None and split != panorama_split:
            problems.append("sample split disagrees with panorama split")
        if panorama_split == "train":
            problems.append("training panorama in the evaluation cohort")
        tasks = []
        for (manifest, _, _, camera), path, tag, entry in zip(records, runs, tags, entries):
            task = None
            trajectory = path / tag / name / "trajectory.json"
            if entry is None:
                problems.append(f"{tag}: unplanned trajectory" if trajectory.is_file() else f"{tag}: not in manifest")
            else:
                try:
                    doc = read_json(trajectory)
                    meta = sample_metadata(manifest["source"], name, entry, camera)
                    task = task_metrics(doc, name, manifest["max_steps"], camera, meta)
                except ERRORS as error:
                    problems.append(f"{tag}: {error}")
            tasks.append(task)
        if all(task is not None for task in tasks):
            left, right = tasks
            for key in ("scene_id", "instruction", "initial_visibility"):
                if left[key] != right[key] and None not in (left[key], right[key]):
                    problems.append(f"different {key}")
            for key in ("initial", "target"):
                if not same_pt(left[key], right[key]):
                    problems.append(f"different {key} PT")
        outcome = None
        if not problems and None not in (tasks[0]["success"], tasks[1]["success"]):
            outcome = OUTCOMES[2 * (not tasks[0]["success"]) + (not tasks[1]["success"])]
        pairs.append({"sample_id": name, "split": split, "panorama": panorama, "panorama_split": panorama_split,
                      "issues": problems, "outcome": outcome, "models": dict(zip(tags, tasks))})
    scopes = {
        "val": lambda p: p["split"] == "val",
        "test": lambda p: p["split"] == "test",
        "val+test": lambda p: p["split"] in {"val", "test"},
        "other_nontrain": lambda p: p["split"] == "other_nontrain",
        "all_nontrain": lambda p: True,
    }
    groups = {}
    for scope, included in scopes.items():
        cohort = [p for p in pairs if included(p)]
        valid = [p for p in cohort if not p["issues"]]
        outcomes = Counter(p["outcome"] for p in valid)
        groups[scope] = {"expected_pairs": len(cohort), "valid_pairs": len(valid), "excluded_pairs": len(cohort) - len(valid),
                         "unclassified_outcomes": outcomes[None], "outcomes": {k: outcomes[k] for k in OUTCOMES},
                         "models": {tag: model_summary([p["models"][tag] for p in valid],
                                                       [p["models"][tag] for p in valid if p["outcome"] == "both_success"])
                                    for tag in tags}}
    return {
        "schema_version": 1, "models": tags, "inputs": dict(zip(tags, map(str, runs))),
        "checks": {
            "equal_planned_sample_ids": a["samples"].keys() == b["samples"].keys(),
            "equal_manifest_entries": a["samples"] == b["samples"],
            "equal_step_limit": a["max_steps"] == b["max_steps"], "equal_camera": cam_a == cam_b,
            "equal_split_mapping": split_a == split_b and pano_a == pano_b,
            "equal_recorded_inference_settings": (a["inference"] == b["inference"])
            if a.get("inference") is not None and b.get("inference") is not None else None,
            "equal_recorded_prompt_hash": (a["system_prompt_sha256"] == b["system_prompt_sha256"])
            if a.get("system_prompt_sha256") and b.get("system_prompt_sha256") else None,
            "initial_pt_mismatch_ids": [p["sample_id"] for p in pairs if "different initial PT" in p["issues"]],
            "source_metadata_verified_tasks": {tag: sum(bool(p["models"][tag] and
                                                              p["models"][tag]["source_metadata_verified"])
                                                         for p in pairs) for tag in tags},
            "inference_note": ("Legacy manifests do not record actual request parameters, HTTP timeout or serving "
                               "configuration. Rollout code fixes temperature, top_p, max_tokens and strict_response. "
                               "Raw versus overlay is an input difference; compare complete experiment configurations."),
            "per_run": dict(zip(tags, settings)), "blocking_mismatches": mismatches,
            "task_issues": {p["sample_id"]: p["issues"] for p in pairs if p["issues"]},
        },
        "visibility_threshold": THRESHOLD, "overlap_grid": list(GRID), "groups": groups,
    }, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-run", type=Path, default=OUTPUT / "exp004/nontrain")
    parser.add_argument("--right-run", type=Path, default=OUTPUT / "exp005/nontrain")
    parser.add_argument("--left-model", type=model_id, default="exp004")
    parser.add_argument("--right-model", type=model_id, default="exp005")
    parser.add_argument("--left-sft", type=Path, help="Override the archived manifest's SFT directory")
    parser.add_argument("--right-sft", type=Path, help="Override the archived manifest's SFT directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    runs = [args.left_run.resolve(), args.right_run.resolve()]
    tags = [args.left_model, args.right_model]
    output = args.output.resolve()
    if tags[0] == tags[1]:
        parser.error("model labels must be distinct")
    if output.exists() or any(output.is_relative_to(path) for path in runs):
        parser.error("--output must be a new directory outside both saved runs")

    from .rollout_compare_report import publish

    try:
        summary, pairs = compare(runs, tags, [args.left_sft, args.right_sft])
        output.mkdir(parents=True)
        write_json(output / "summary.json", summary)
        publish(output, summary, pairs)
    except ERRORS as error:
        parser.error(str(error))
    print(output)
    issues = summary["checks"]["task_issues"]
    if issues:
        parser.exit(1, f"{len(issues)} sample(s) with pairing/trajectory issues. See {output / 'summary.json'}\n")


if __name__ == "__main__":
    main()
