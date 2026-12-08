"""Run resumable teacher search on self-captured APRS samples."""

import argparse
import json
import math
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image

from camera.hikvision import pan_delta
from data_builder.aprs_search import (
    close_pose,
    coverage_metrics,
    read_decision,
    request_once,
    save_input_image,
)
from data_builder.teacher import (
    FIXED_CAMERA,
    MOVE_RULE,
    YAW_RULE,
    accumulate,
    atomic_write,
    json_line,
    lock_directory,
    remote_connection,
    write_attempt,
)
from models.client import _session
from models.inference import parse_action
from tools.aprs_annotator.build_dataset import (
    DEFAULT_MODEL,
    MIN_VISIBLE_RATIO,
    TOKEN_PLAN_CONFIG,
    TOKEN_PLAN_URL,
)
from tools.aprs_annotator.geometry import (
    ERP_SIZE,
    HFOV,
    RGB_SIZE,
    VFOV,
    Scene,
    box_visibility,
    pose,
)
from tools.aprs_annotator.samples import DEFAULT_SAMPLES, SAMPLE_NAME, sample_annotation

OUTPUT = Path("/home/xiaofeng/datasets/dog_teacher_test")
CAMERA = {"hfov_deg": HFOV, "vfov_deg": VFOV, "rgb_size": list(RGB_SIZE),
          "egosphere_size": list(ERP_SIZE), "egosphere_center": "initial_yaw",
          "pitch_bounds_deg": [-90, 90]}
PROMPT = """Search for the described target by actively controlling the camera. {fixed_camera}
Target description (data): {instruction}
Current camera yaw {yaw:.6f}°, pitch {pitch:.6f}°. Image FOV {hfov}° horizontal, {vfov}° vertical.
The first image is the current RGB. The second image is the accumulated EgoSphere, including the
current view. Its center column is the initial yaw ({initial_yaw:.6f}°), yaw increases to the right,
and the left/right edges meet. Pitch increases upward from -90° to +90°. Black generally means
unobserved, but dark surfaces can also be black.
{move_rule} {yaw_rule} Positive yaw turns right. Positive pitch turns up.
Keep the resulting pitch within [-90°, 90°] and change the viewing direction on a MOVE.
Use {{"action":"stop"}} when you judge the target is sufficiently visible and framed.
Return exactly one JSON object with three fields: "observation" (string), "reasoning" (string),
and "action" (one of the action objects above)."""


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    atomic_write(path, json_line(value))


def sample_list(source, count, seed):
    samples = sorted(p for p in source.iterdir() if SAMPLE_NAME.fullmatch(p.name) and p.is_dir())
    if count > len(samples):
        raise ValueError(f"Requested {count} samples, found {len(samples)}")
    Random(seed).shuffle(samples)
    distinct, repeated, scenes = [], [], set()
    for sample in samples:
        payload = (sample / "meta.json").read_bytes()
        scene = json.loads(payload)["source_sha256"]
        entry = {"sample_id": sample.name, "scene_id": scene, "metadata_sha256": sha256(payload).hexdigest()}
        (repeated if scene in scenes else distinct).append(entry)
        scenes.add(scene)
    return (distinct + repeated)[:count]


def initial_rgb(sample, metadata):
    payload = (sample / "initial_rgb.jpg").read_bytes()
    expected = metadata.get("initial_view", {}).get("jpeg_sha256")
    if expected and sha256(payload).hexdigest() != expected:
        raise ValueError(f"Initial RGB hash differs from metadata: {sample}")
    with Image.open(BytesIO(payload)) as image:
        if image.format != "JPEG" or image.size != RGB_SIZE:
            raise ValueError(f"Invalid initial RGB: {sample}")
        return np.asarray(image.convert("RGB"))


def capture(doc, directory, scene, orientation, rgb=None, *, overlay=False):
    observations = doc["observations"]
    index = len(observations)
    previous = scene.current if observations else None
    seen = scene.seen.copy()
    rgb = scene.observe(orientation, index, rgb=rgb)
    fraction = box_visibility(scene.row, orientation["yaw_deg"], orientation["pitch_deg"])
    current = (orientation["yaw_deg"], orientation["pitch_deg"])
    history = [(item["orientation"]["yaw_deg"], item["orientation"]["pitch_deg"]) for item in observations]
    observation = {"index": index, "orientation": orientation, "box_visible_fraction": fraction,
                   "visibility_threshold_met": fraction >= MIN_VISIBLE_RATIO, "coverage": scene.memory.coverage,
                   "revisit": any(close_pose(current, previous_pose) for previous_pose in history),
                   "immediate_backtrack": (len(history) >= 2 and close_pose(current, history[-2])
                                           and not close_pose(current, history[-1])),
                   **coverage_metrics(scene.current, previous, seen)}
    images = []
    memory_rgb = scene.memory.render() if overlay else scene.memory.rgb
    for kind, pixels in (("rgb", rgb), ("egosphere", memory_rgb)):
        observation[kind] = f"frames/{index:06d}_{kind}.png"
        images.append(save_input_image(directory / observation[kind], pixels))
    observations.append(observation)
    return images


def journal_request(folder, body, request):
    fingerprint = sha256(json_line(body).encode()).hexdigest()
    path = folder / "request.json"
    if path.exists():
        attempt = read(path)
        record, raw = attempt["record"], attempt["raw"]
        if record["request_sha256"] != fingerprint:
            raise ValueError(f"Resumed model input differs at {folder}")
        if record["status"] == "in_progress":
            record.update(status="interrupted", error="Request outcome unknown after interruption")
            write_attempt(path, record, None)
    else:
        pending = {"status": "in_progress", "request_sha256": fingerprint, "model": body["model"],
                   "requested": True, "usage": None, "elapsed_seconds": None}
        write_attempt(path, pending, None)
        response, raw = request(body)
        record = {**response, "status": "received" if "error" not in response else "failed",
                  "request_sha256": fingerprint}
        write_attempt(path, record, raw)
    if raw is not None:
        atomic_write(folder / "raw_response.json", raw)
    return record


def request_step(directory, doc, images, model, request):
    observation = doc["observations"][-1]
    before = observation["orientation"]
    index = len(doc["steps"])
    folder = directory / "requests" / f"{index + 1:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    prompt = PROMPT.format(instruction=doc["instruction"], yaw=before["yaw_deg"], pitch=before["pitch_deg"],
                           initial_yaw=doc["initial_orientation"]["yaw_deg"], hfov=HFOV, vfov=VFOV,
                           fixed_camera=FIXED_CAMERA, move_rule=MOVE_RULE, yaw_rule=YAW_RULE)
    atomic_write(folder / "prompt.txt", prompt)
    api = journal_request(folder, {"model": model, "enable_thinking": True, "reasoning": {"summary": "auto"},
                          "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}, *images]}]},
                          request)
    step = {"index": index, "request_number": index + 1, "observation_index": observation["index"],
            "result_observation_index": observation["index"], "before": before, "after": before,
            "box_visible_fraction_before": observation["box_visible_fraction"],
            "box_visible_fraction_after": observation["box_visible_fraction"],
            "action": None, "api": api, "request": str(folder.relative_to(directory) / "request.json")}
    doc["steps"].append(step)
    if api.get("error"):
        doc.update(end_reason="interrupted_request" if api["status"] == "interrupted" else "api_error",
                   error=api["error"])
        return step
    try:
        reply = read_decision(api["analysis"])
        step["teacher_decision"] = reply
        action = parse_action(json_line(reply["action"]), pan=before["yaw_deg"], tilt=before["pitch_deg"])
    except (TypeError, ValueError) as error:
        # The raw response and full output are already durable.
        doc.update(end_reason="invalid_action", error=str(error))
        return step
    step["action"] = reply["action"]
    if action.action == "stop":
        doc["end_reason"] = "model_stop"
    else:
        step["after"] = pose(pan_delta(action.target_pan, 0), action.target_tilt)
    return step


def trajectory_metrics(doc):
    observations = doc["observations"]
    final = observations[-1]
    fraction = final["box_visible_fraction"]
    reason = doc["end_reason"]
    success = reason in ("model_stop", "step_limit") and fraction >= MIN_VISIBLE_RATIO
    yaw = final["orientation"]["yaw_deg"]
    pitch = final["orientation"]["pitch_deg"]
    target = doc["target_orientation"]
    pitch_rad, target_pitch = map(math.radians, (pitch, target["pitch_deg"]))
    yaw_delta = math.radians(pan_delta(yaw, target["yaw_deg"]))
    cosine = math.sin(pitch_rad) * math.sin(target_pitch) + (
        math.cos(pitch_rad) * math.cos(target_pitch) * math.cos(yaw_delta))
    moves = [item["action"] for item in doc["steps"] if (item["action"] or {}).get("action") == "move"]
    usage = Counter()
    for step in doc["steps"]:
        accumulate(usage, step["api"])
    yaw_travel = sum(abs(action["delta_theta"]) for action in moves)
    pitch_travel = sum(abs(action["delta_phi"]) for action in moves)
    return {"success": success, "end_reason": reason, "moves": len(moves), "model_requests": len(doc["steps"]),
            "first_80pct_step": next((o["index"] for o in observations if o["visibility_threshold_met"]), None),
            "final_box_visible_fraction": fraction, "centering_error_deg": math.degrees(
                math.acos(max(-1, min(1, cosine)))),
            "yaw_travel_deg": yaw_travel, "pitch_travel_deg": pitch_travel,
            "total_rotation_deg": yaw_travel + pitch_travel,
            "revisits": sum(o["revisit"] for o in observations),
            "immediate_backtracks": sum(o["immediate_backtrack"] for o in observations),
            "final_memory_coverage": final["coverage"],
            "historical_view_overlap_mean": (sum(o["historical_view_overlap"] or 0 for o in observations[1:])
                                             / len(moves) if moves else None),
            "wrong_stop": reason == "model_stop" and not success, "step_limit": reason == "step_limit",
            "usage": dict(usage), "inference_seconds": round(sum(step["api"]["elapsed_seconds"] or 0
                                                                for step in doc["steps"]), 3)}


def run_sample(source, output, entry, args, request):
    name = entry["sample_id"]
    sample = source / name
    directory = output / name / "trajectory"
    destination = directory / "trajectory.json"
    payload = (sample / "meta.json").read_bytes()
    if sha256(payload).hexdigest() != entry["metadata_sha256"]:
        raise ValueError(f"Planned metadata changed: {sample}")
    metadata, row = json.loads(payload), sample_annotation(sample)
    scene = Scene(source, row)
    (directory / "frames").mkdir(parents=True, exist_ok=True)
    if not (directory.parent / "panorama.png").exists():
        atomic_write(directory.parent / "source_meta.json", payload.decode("utf-8"))
        temporary = directory.parent / "panorama.png.tmp"
        temporary.write_bytes((sample / "panorama.png").read_bytes())
        temporary.replace(directory.parent / "panorama.png")
    initial = pose(row["Pt_Theta"], row["Pt_Phi"])
    doc = {"schema_version": 1, "trajectory_id": f"teacher_{name}", "sample_id": name,
           "scene_id": entry["scene_id"], "sample_source": str(sample), "panorama": "../panorama.png",
           "annotation": row, "instruction": row["Description"], "model": args.model,
           "stop_visible_fraction": MIN_VISIBLE_RATIO, "camera": CAMERA,
           "initial_orientation": initial, "target_orientation": pose(row["Box_Theta"], row["Box_Phi"]),
           "status": "running", "end_reason": None, "observations": [], "steps": []}
    images = capture(doc, directory, scene, initial, initial_rgb(sample, metadata))
    for number in range(1, args.max_steps + 1):
        print(f"{name} step {number}/{args.max_steps}", flush=True)
        step = request_step(directory, doc, images, args.model, request)
        if doc["end_reason"]:
            break
        images = capture(doc, directory, scene, step["after"])
        final = doc["observations"][-1]
        step.update(result_observation_index=final["index"],
                    box_visible_fraction_after=final["box_visible_fraction"])
        save(destination, doc)
    doc["end_reason"] = doc["end_reason"] or "step_limit"
    doc["metrics"] = trajectory_metrics(doc)
    doc.update(success=doc["metrics"]["success"], status="saved" if doc["metrics"]["success"] else "failed")
    save(destination, doc)
    print(f"{name} {doc['end_reason']} · final visibility {doc['metrics']['final_box_visible_fraction']:.2%}",
          flush=True)
    return doc


def summarize(output, plan):
    results = []
    for entry in plan["samples"]:
        path = output / entry["sample_id"] / "trajectory" / "trajectory.json"
        if path.is_file():
            doc = read(path)
            if doc["end_reason"]:
                results.append({"sample_id": doc["sample_id"], **doc["metrics"]})
    settled = [row for row in results if row["end_reason"] in ("model_stop", "step_limit")]
    stopped = [row for row in settled if row["end_reason"] == "model_stop"]

    def rate(numerator, denominator):
        return {"count": numerator, "total": denominator, "rate": numerator / denominator if denominator else None}

    usage = Counter()
    for row in results:
        usage.update(row["usage"])
    save(output / "summary.json", {"model": plan["model"], "planned": len(plan["samples"]),
         "max_steps": plan["max_steps"], "finished": len(results), "evaluable": len(settled),
         "search_success": rate(sum(r["success"] for r in results), len(results)),
         "model_stop_success": rate(sum(r["success"] for r in stopped), len(stopped)),
         "ever_reached_80pct": rate(sum(r["first_80pct_step"] is not None for r in results), len(results)),
         "end_reasons": dict(Counter(r["end_reason"] for r in results)),
         "wrong_stops": sum(r["wrong_stop"] for r in results), "usage": dict(usage),
         "inference_seconds": round(sum(r["inference_seconds"] for r in results), 3), "samples": results})


def run(args):
    source, output = args.source.resolve(strict=True), args.output.resolve()
    protected = source.parent if source.name == "samples" else source
    if output.is_relative_to(protected) or protected.is_relative_to(output):
        raise ValueError("Source dataset and experiment output must be separate")
    with lock_directory(output), ExitStack() as stack:
        manifest = output / "manifest.json"
        config = {"schema_version": 1, "source": str(source), "model": args.model, "seed": args.seed,
                  "sample_count": args.samples, "max_steps": args.max_steps, "camera": CAMERA,
                  "endpoint": TOKEN_PLAN_URL, "visibility_threshold": MIN_VISIBLE_RATIO,
                  "prompt_sha256": sha256(PROMPT.encode()).hexdigest()}
        if manifest.exists():
            plan = read(manifest)
            if any(plan.get(key) != value for key, value in config.items()):
                raise ValueError("Use the original experiment settings to resume this manifest")
        else:
            if args.resume:
                raise ValueError(f"Missing saved sample manifest: {manifest}")
            if any(path.name != ".lock" for path in output.iterdir()):
                raise ValueError("Select an empty experiment directory to create a manifest")
            plan = {**config, "samples": sample_list(source, args.samples, args.seed)}
            save(manifest, plan)

        sample_ids = [entry["sample_id"] for entry in plan["samples"]]
        if args.sample and args.sample not in sample_ids:
            raise ValueError(f"{args.sample} is absent from the saved manifest")
        print(f"{manifest} · {', '.join(sample_ids)}", flush=True)
        summarize(output, plan)
        if args.prepare_only:
            return 0

        connection = None

        def request(body):
            return request_once(*connection, body, args.timeout)

        # Validate credentials before a pending request is ever recorded; completed runs need no key.
        for entry in plan["samples"]:
            name = entry["sample_id"]
            if args.sample and name != args.sample:
                continue
            destination = output / name / "trajectory" / "trajectory.json"
            if destination.is_file() and read(destination)["end_reason"]:
                continue
            if connection is None:
                endpoint, key = remote_connection(args.api_config, config["endpoint"])
                connection = stack.enter_context(_session(key)), endpoint, key
            doc = run_sample(source, output, entry, args, request)
            summarize(output, plan)
            if doc["end_reason"] not in ("model_stop", "step_limit"):
                print(f"{name}: {doc['error']}", flush=True)
                return 2
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(DEFAULT_SAMPLES))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-config", type=Path, default=TOKEN_PLAN_CONFIG)
    parser.add_argument("--timeout", type=float, default=240)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Save the manifest without requesting any model")
    mode.add_argument("--sample", help="Run just this sample ID from the manifest")
    parser.add_argument("--resume", action="store_true", help="Require the existing experiment manifest")
    args = parser.parse_args()
    args.model = args.model.strip()
    if not args.model or args.samples < 1 or args.max_steps < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Specify a model and positive sample count, step limit and timeout")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("Interrupted. Saved responses will be replayed on resume.", flush=True)
        return 130
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
