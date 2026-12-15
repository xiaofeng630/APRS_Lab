"""Run the paired EXP006/EXP007 HOS closed-loop evaluation and review saved runs."""

import argparse
from collections import Counter
from functools import partial
import json
from math import isfinite, radians
from pathlib import Path
from random import Random
import re
from shutil import copyfile
from statistics import mean
from time import monotonic

import cv2
import numpy as np
from PIL import Image

from configs.paths import LEGACY_RAW_ROOT
from data_builder.aprs_visibility import EPS, box_angles, box_mask, fit_pose, frame_margin, frustum_planes, visible_fraction
from data_builder.hos_fov_pilot import CAMERAS, ERP_SIZE, file_hash, read_jsonl
from data_builder.teacher import lock_directory
from evaluation.dog_rollout import read_json
from evaluation.replay_frames import Frames, pixel_hash
from models.inference import check_service, infer_action
from models.prompts import SYSTEM
from tools.aprs_annotator.session import atomic_write, write_json

VIEWS = {"exp006": "SmallFOV", "exp007": "LargeFOV"}
SERVED = {model: f"aprs-{model}" for model in VIEWS}
GENERATION = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 64}
THRESHOLD = 0.8
CR_STEP_LIMIT = 10


def load_tasks(root, limit):
    path = Path("trajectories/test.jsonl")
    small, large = (root / f"HOS_SFT_{view}" / path for view in VIEWS.values())
    if file_hash(small) != file_hash(large):
        raise ValueError("HOS Test trajectory metadata differs between FOVs")
    tasks = {}
    for row in read_jsonl(small):
        name = row["trajectory_id"]
        yaw, pitch = row["initial_pose_deg"]
        panorama = row["panorama"]
        relative = Path(panorama["path"])
        if (not re.fullmatch(r"hos_\d+_\d+", name) or name in tasks or row["split"] != "test"
                or relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 3
                or not 0 <= yaw < 360 or not -90 <= pitch <= 90):
            raise ValueError(f"Invalid HOS Test task: {name}")
        tasks[name] = {key: row[key] for key in ("scene_id", "instruction", "initial_pose_deg", "panorama")}
    if len(tasks) != 78 or len({t["panorama"]["decoded_rgb_sha256"] for t in tasks.values()}) != 18:
        raise ValueError("Expected 78 HOS Test tasks across 18 original panoramas")
    names = sorted(tasks)
    if limit is not None:
        names = Random(42).sample(names, limit)
    return {name: tasks[name] for name in names}


def track_loop(output, name, task, panorama, max_steps, *, camera, numbered=False, folder=None, record=None):
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    frames = Frames(panorama, camera, ERP_SIZE, numbered)
    doc = record if record is not None else {}
    doc.update(task_id=name, observations=[], steps=[])
    yaw, pitch = task["initial_pose_deg"]

    def capture(yaw, pitch):
        index = len(doc["observations"])
        rgb, ego, observation = frames.capture(yaw, pitch)
        observation.update(rgb_sha256=pixel_hash(rgb), egosphere_sha256=pixel_hash(ego))
        if folder is not None:
            for kind, pixels in (("rgb", rgb), ("egosphere", ego)):
                path = folder / f"{index:02d}_{kind}.png"
                Image.fromarray(pixels).save(path, compress_level=3)
                observation[kind] = path.relative_to(output).as_posix()
        doc["observations"].append(observation)
        return rgb, ego

    rgb, ego = capture(yaw, pitch)
    reason = "step_limit"
    for index in range(max_steps):
        reply = yield rgb, ego, task["instruction"], yaw, pitch
        step = {
            "observation_index": index, "result_observation_index": index, "action": None,
            "raw_response": reply.diagnostics.get("content") or reply.raw_response,
            "model_raw_response": reply.raw_response,
            "diagnostics": reply.diagnostics,
            "pose_before_deg": [yaw, pitch], "pose_after_deg": [yaw, pitch],
            "parsed_action": reply.diagnostics.get("parsed_action"), "executed_action": None,
            "finish_reason": reply.diagnostics.get("finish_reason"),
            "inference_seconds": reply.elapsed_seconds, "usage": reply.usage,
        }
        doc["steps"].append(step)
        if "api_attempts" in reply.diagnostics:
            step["api_attempts"] = reply.diagnostics["api_attempts"]
        if reply.validation_error is not None:
            step["error"] = reply.validation_error
            reason = ("invalid_action" if reply.diagnostics.get("response_received")
                      and not reply.diagnostics.get("model_mismatch") else "api_error")
            break
        action = reply.action
        step["action"] = {"action": action.action}
        step["parsed_action"] = {"action": action.action, "delta_theta": action.delta_theta,
                                 "delta_phi": action.delta_phi}
        step["executed_action"] = {"action": action.action}
        if action.action == "stop":
            reason = "model_stop"
            break
        step["action"].update(delta_theta=action.delta_theta, delta_phi=action.delta_phi)
        step["executed_action"] = dict(step["action"])
        yaw, pitch = action.target_pan, action.target_tilt
        step["pose_after_deg"] = [yaw, pitch]
        rgb, ego = capture(yaw, pitch)
        step["result_observation_index"] = index + 1

    doc["end_reason"] = reason
    return doc


def run_track(output, model, name, task, panorama, max_steps, request, *, camera=None, numbered=False,
              attempt_dir=None, save_images=True):
    folder = attempt_dir or output / model / name
    folder.mkdir(parents=True, exist_ok=True)
    record = {}
    track = track_loop(output, name, task, panorama, max_steps, camera=camera or CAMERAS[VIEWS[model]],
                       numbered=numbered, folder=folder if save_images else None, record=record)
    pending = next(track)
    while True:
        rgb, ego, instruction, yaw, pitch = pending
        request_started = monotonic()
        try:
            reply = request(rgb, ego, instruction, pan=yaw, tilt=pitch)
        except Exception as error:
            record.update(end_reason="task_error", exception=f"{type(error).__name__}: {error}",
                          exception_inference_seconds=monotonic() - request_started)
            if not save_images:
                for i, obs in enumerate(record["observations"]):
                    for kind in ("rgb", "egosphere"):
                        obs[kind] = (folder / f"{i:02d}_{kind}.png").relative_to(output).as_posix()
            write_json(folder / "partial_trajectory.json", record)
            raise
        try:
            pending = track.send(reply)
        except StopIteration as finished:
            doc = finished.value
            if not save_images:
                for i, obs in enumerate(doc["observations"]):
                    for kind in ("rgb", "egosphere"):
                        obs[kind] = (folder / f"{i:02d}_{kind}.png").relative_to(output).as_posix()
            write_json(folder / "trajectory.json", doc)
            return doc


def search_completed(doc):
    return doc["end_reason"] == "model_stop" and len(doc["steps"]) < CR_STEP_LIMIT


def review_track(doc, camera, box):
    hfov, vfov, _ = camera
    observations = doc["observations"]
    repeated = observations[1:]
    end = doc["end_reason"]
    decisions = len(doc["steps"])
    metrics = {
        "success": None, "detected": None, "wrong_stop": None, "fits_fov": None,
        "search_completed": search_completed(doc),
        "final_visible_fraction": None, "final_fully_in_frame": None, "first_detection_frame": None,
        "decisions": decisions, "final_coverage": observations[-1]["coverage"],
        "repeat_pixels": sum(o["repeat_pixels"] for o in repeated),
        "move_view_pixels": sum(o["view_pixels"] for o in repeated),
        "inference_seconds": sum(s["inference_seconds"] for s in doc["steps"]),
        "failure_reason": end if end != "model_stop" else None,
    }
    if box is not None:
        mask = box_mask(box, 0, *ERP_SIZE)
        # Use the same ERP pixel-center sampling and frustum as the APRS evaluator.
        if mask.any():
            width, height = ERP_SIZE
            rows, cols = np.nonzero(mask)
            lat = np.pi * (0.5 - (rows + 0.5) / height)
            lon = np.pi * (2 * (cols + 0.5) / width - 1)
            rays = np.column_stack((np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)))
        else:
            rays = None
        fractions = []
        for obs in observations:
            planes = frustum_planes(radians(obs["yaw"]), radians(obs["pitch"]), hfov, vfov)
            fraction = (float(np.all(rays @ planes.T >= -EPS, axis=1).mean()) if rays is not None
                        else visible_fraction(box, mask, mask, planes))
            obs.update(target_visible_fraction=fraction, target_fully_in_frame=frame_margin(box, planes) >= -EPS)
            fractions.append(fraction)
        full = any(o["target_fully_in_frame"] for o in observations)
        witness, explanation = (None, None) if full else fit_pose(box, hfov, vfov)
        success = end == "model_stop" and fractions[-1] >= THRESHOLD
        metrics.update(
            success=success, detected=max(fractions) >= THRESHOLD,
            wrong_stop=end == "model_stop" and not success,
            final_visible_fraction=fractions[-1], final_fully_in_frame=observations[-1]["target_fully_in_frame"],
            first_detection_frame=next((i for i, fraction in enumerate(fractions) if fraction >= THRESHOLD), None),
            fits_fov=(None if explanation and "unresolved" in explanation else full or witness is not None),
            failure_reason=(None if success else "wrong_stop" if end == "model_stop" else end),
        )
    doc["metrics"] = metrics


def average(values):
    values = list(values)
    return mean(values) if values else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(tracks, planned):
    metrics = [doc["metrics"] for doc in tracks.values()]
    reviewed = sum(m["success"] is not None for m in metrics)
    stops = sum(doc["end_reason"] == "model_stop" for doc in tracks.values())
    scored_stops = sum(doc["end_reason"] == "model_stop" and doc["metrics"]["success"] is not None
                       for doc in tracks.values())
    successes = [m for m in metrics if m["success"]]
    completed_searches = [m for m in metrics if m["search_completed"]]
    return {
        "planned": planned, "completed": len(metrics), "reviewed": reviewed,
        "search_completions": len(completed_searches), "search_failures": len(metrics) - len(completed_searches),
        "cr": ratio(len(completed_searches), planned) if len(metrics) == planned else None,
        "mean_completed_steps": average(m["decisions"] for m in completed_searches),
        "step_distribution": dict(sorted(Counter(m["decisions"] for m in metrics).items())),
        "stops": stops, "scored_stops": scored_stops, "successes": len(successes),
        "sr": ratio(len(successes), planned) if reviewed == planned else None,
        "tdr": ratio(sum(m["detected"] is True for m in metrics), planned) if reviewed == planned else None,
        "mean_success_steps": average(m["decisions"] for m in successes) if reviewed == planned else None,
        "mean_steps": average(m["decisions"] for m in metrics),
        "wrong_stop_rate": ratio(sum(m["wrong_stop"] is True for m in metrics), stops) if stops == scored_stops else None,
        "repeat_rate": ratio(sum(m["repeat_pixels"] for m in metrics), sum(m["move_view_pixels"] for m in metrics)),
        "mean_final_coverage": average(m["final_coverage"] for m in metrics),
        "mean_inference_seconds": average(m["inference_seconds"] for m in metrics),
        "end_reasons": dict(Counter(doc["end_reason"] for doc in tracks.values())),
    }


def load_boxes(path, tasks):
    if not path.exists():
        return {}, {}
    records = read_json(path)
    if not isinstance(records, dict):
        raise ValueError("Target annotations must map HOS task IDs to panorama-bound boxes")
    boxes = {}
    for name, record in records.items():
        # A pilot annotation file may be reused by the full suite, and vice versa.
        if name not in tasks:
            continue
        x, y, width, height = record["box"]
        if (record["panorama_sha256"] != tasks[name]["panorama"]["sha256"]
                or not 0 <= x < 1 or not all(isfinite(v) for v in (x, y, width, height))):
            raise ValueError(f"Invalid target box or panorama fingerprint: {name}")
        boxes[name] = box_angles(dict(Img_W=1, Img_H=1, Box_X=x, Box_Y=y, Box_W=width, Box_H=height))
    return {name: records[name] for name in boxes}, boxes


def paired_outcomes(tasks, tracks, metric, both):
    pairs = {both: 0, "only_large": 0, "only_small": 0, "both_failed": 0, "pending": 0}
    outcomes = {(True, True): both, (False, True): "only_large",
                (True, False): "only_small", (False, False): "both_failed"}
    for name in tasks:
        results = tuple(tracks[m].get(name, {}).get("metrics", {}).get(metric) for m in VIEWS)
        pairs[outcomes.get(results, "pending")] += 1
    return pairs


def publish(output, plan, completed, records):
    tasks = plan["tasks"]
    report = {
        "max_steps": plan["max_steps"], "annotations": len(records), "cr_step_limit": CR_STEP_LIMIT,
        "paired": paired_outcomes(tasks, completed, "success", "both_success"),
        "paired_completion": paired_outcomes(tasks, completed, "search_completed", "both_completed"),
        "summaries": {model: summarize(tracks, len(tasks)) for model, tracks in completed.items()},
        "results": {model: {name: doc["metrics"] for name, doc in tracks.items()}
                    for model, tracks in completed.items()},
    }
    write_json(output / "summary.json", report)
    tasks = {name: {**task, "review_image": f"panoramas/{task['panorama']['sha256']}.jpg"}
             for name, task in plan["tasks"].items()}
    view = dict(tasks=tasks, tracks=completed, report=report, annotations=records, cameras=plan["cameras"])
    write_page(output, view, "HOS 双 FOV 闭环评测")


def write_page(output, view, title, fragments=None):
    template = Path(__file__).with_name("hos_rollout.html").read_text(encoding="utf-8")
    for marker, content in (fragments or {}).items():
        template = template.replace(marker, content)
    payload = json.dumps(view, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = template.replace("__PAGE_TITLE__", title).replace("__TRAJECTORY_DATA__", payload)
    atomic_write(output / "index.html", html.encode("utf-8"))


def make_plan(args):
    revisions = read_json(args.revisions)
    return {
        "version": 1, "source": str(args.source.resolve(strict=True)), "base_url": args.base_url,
        "revisions": {model: revisions[model] for model in VIEWS}, "models": SERVED,
        "cameras": {model: list(CAMERAS[view][:2]) + [list(CAMERAS[view][2])] for model, view in VIEWS.items()},
        "tasks": load_tasks(args.dataset_root, args.limit), "max_steps": args.max_steps,
        "selection_seed": 42, "generation": GENERATION, "system_prompt": SYSTEM,
        "chat_template_sha256": file_hash(Path(__file__).with_name("aprs_qwen3_vl.jinja")),
    }


def run(args):
    output = args.output.resolve()
    path = output / "manifest.json"
    annotations = args.annotations or output / "targets.json"
    if args.review_only:
        if not path.is_file():
            raise ValueError(f"No rollout manifest in {output}")
    else:
        for protected in (args.source.resolve(), args.dataset_root.resolve() / "HOS_SFT_SmallFOV",
                          args.dataset_root.resolve() / "HOS_SFT_LargeFOV"):
            if output.is_relative_to(protected) or protected.is_relative_to(output):
                raise ValueError("Keep output separate from the source datasets")
    with lock_directory(output):
        if args.review_only:
            plan = read_json(path)
        else:
            plan = make_plan(args)
            if path.exists():
                if read_json(path) != plan:
                    raise ValueError("Existing rollout configuration differs; use another --output")
            else:
                if any(p.name != ".lock" for p in output.iterdir()):
                    raise ValueError("New rollout requires an empty output directory")
                write_json(path, plan)
        records, boxes = load_boxes(annotations, plan["tasks"])
        completed = {model: {} for model in plan["models"]}
        for model, tracks in completed.items():
            for name in plan["tasks"]:
                result = output / model / name / "trajectory.json"
                if result.exists():
                    doc = read_json(result)
                    box = None if doc["end_reason"] == "api_error" else boxes.get(name)
                    review_track(doc, plan["cameras"][model], box)
                    tracks[name] = doc
        if not args.review_only:
            (output / "panoramas").mkdir(exist_ok=True)
            for task in plan["tasks"].values():
                panorama = task["panorama"]
                source = Path(plan["source"]) / panorama["path"]
                dest = output / "panoramas" / f"{panorama['sha256']}.jpg"
                if not dest.exists() or file_hash(dest) != panorama["sha256"]:
                    if file_hash(source) != panorama["sha256"]:
                        raise ValueError(f"Original panorama changed: {source}")
                    copyfile(source, dest)
        publish(output, plan, completed, records)
        if args.review_only:
            return
        cv2.setNumThreads(1)
        for model, tracks in completed.items():
            missing = [name for name in plan["tasks"] if tracks.get(name, {}).get("end_reason") in (None, "api_error")]
            if not missing:
                continue
            connection = {"base_url": plan["base_url"], "served_model": plan["models"][model]}
            check_service(**connection)
            request = partial(infer_action, **connection, **plan["generation"], timeout=args.timeout,
                              system_prompt=plan["system_prompt"], strict_response=True)
            for name in missing:
                task = plan["tasks"][name]
                with Image.open(output / "panoramas" / f"{task['panorama']['sha256']}.jpg") as image:
                    panorama = np.asarray(image.convert("RGB"))
                doc = run_track(output, model, name, task, panorama, plan["max_steps"], request)
                if doc["end_reason"] == "api_error":
                    raise RuntimeError(f"{model}/{name}: {doc['steps'][-1]['error']}. Re-run to retry this task.")
                review_track(doc, plan["cameras"][model], boxes.get(name))
                tracks[name] = doc
                publish(output, plan, completed, records)
                print(model, name, doc["end_reason"], len(doc["steps"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=LEGACY_RAW_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=LEGACY_RAW_ROOT.parent)
    parser.add_argument("--revisions", type=Path, help="Model revision JSON from the single-step suite")
    parser.add_argument("--base-url", default="http://127.0.0.1:9016/v1")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--limit", type=int, help="Select N complete tasks from the sorted Test IDs using seed 42")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--annotations", type=Path, help="Target boxes JSON (default: <output>/targets.json)")
    parser.add_argument("--review-only", action="store_true", help="Score and rebuild the page without inference")
    args = parser.parse_args()
    if (not args.review_only and args.revisions is None) or args.max_steps < 1 or (
            args.limit is not None and not 1 <= args.limit <= 78) or not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Provide --revisions for inference, positive --max-steps/--timeout and --limit in [1, 78]")
    try:
        run(args)
        print(args.output.resolve() / "index.html", flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
