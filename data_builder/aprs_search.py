"""The verified APRS camera, visibility, and closed-loop action execution."""

import base64
import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from camera.hikvision import Observation, pan_delta
from data_builder.teacher import FIXED_CAMERA, atomic_write, call_teacher, json_line
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective
from models.actions import parse_action
from models.client import _image_part, _redact, _session
from .aprs_visibility import EPS, box_mask, frame_margin, frustum_planes, visible_fraction

DEFAULT_MODEL = "qwen3.8-max-0902"
PROMPT = Path(__file__).with_name("aprs_teacher_step_prompt.txt")
MAX_MOVES = 6
STOP_VISIBLE_FRACTION = 0.95
REVISIT_DEG = 5
HFOV, VFOV = 120.0, 90.0
WIDTH, HEIGHT = 1024, 768
MEMORY_SIZE = (1920, 960)
YAW_DELTAS = (-120, -60, -30, 0, 30, 60, 120, 180)
PITCH_DELTAS = (-90, -60, -30, 0, 30, 60, 90)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def observation(rgb, yaw, pitch, step):
    return Observation(rgb, yaw, pitch, 1.0, HFOV, VFOV, WIDTH, HEIGHT, "", step)


def response_text(payload):
    if payload["status"] != "completed":
        raise ValueError(f"response status: {payload['status']}")
    blocks = [part["text"] for item in payload["output"]
              if item["type"] == "message" and item.get("role") == "assistant"
              and item.get("status", "completed") == "completed"
              for part in item["content"] if part["type"] == "output_text"]
    if not blocks:
        raise ValueError("missing final assistant text")
    return "\n".join(blocks)


def parse_json(text):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate JSON fields")
        return fields

    def reject_constant(value):
        raise ValueError(f"invalid JSON constant {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("numeric value exceeds floating-point range")
        return number

    return json.loads(text, object_pairs_hook=unique_fields, parse_constant=reject_constant,
                      parse_float=finite_float)


def request_once(session, endpoint, key, body, timeout):
    record = {"model": body["model"], "requested": True, "usage": None, "elapsed_seconds": None}
    raw = call_teacher(session, endpoint, key, body, timeout, record, extract=response_text)
    return record, raw


def save_input_image(path, rgb):
    url = _image_part(rgb)["image_url"]["url"]
    pixels = base64.b64decode(url.split(",", 1)[1])
    if path.exists():
        if path.read_bytes() != pixels:
            raise ValueError(f"Replayed image differs from the saved observation: {path}")
    else:
        temporary = path.with_suffix(".png.tmp")
        temporary.write_bytes(pixels)
        temporary.replace(path)
    return {"type": "input_image", "image_url": url}


def read_decision(text):
    reply = parse_json(text)
    if (not isinstance(reply, dict) or reply.keys() != {"observation", "reasoning", "action"}
            or any(not isinstance(reply[k], str) or not reply[k].strip() for k in ("observation", "reasoning"))):
        raise ValueError("expected observation, reasoning and action fields")
    return reply


def close_pose(first, second):
    return abs(pan_delta(first[0], second[0])) <= REVISIT_DEG and abs(first[1] - second[1]) <= REVISIT_DEG


def parse_move(action):
    action = parse_action(json.dumps(action, allow_nan=False))
    if action["action"] != "move":
        raise ValueError("teacher must return MOVE")
    yaw, pitch = action["delta_theta"], action["delta_phi"]
    if yaw not in YAW_DELTAS or pitch not in PITCH_DELTAS:
        raise ValueError(f"MOVE ({yaw}, {pitch}) is outside the discrete action space")
    if yaw == pitch == 0:
        raise ValueError("MOVE cannot have both offsets zero")
    return action


def coverage_metrics(current, previous, history):
    current_count = np.count_nonzero(current)
    history_count = np.count_nonzero(history)
    known_count = np.count_nonzero(current & history)
    new_count = current_count - known_count
    return {
        "memory_coverage_before": history_count / history.size,
        "memory_coverage": (history_count + new_count) / history.size,
        "new_panorama_coverage": new_count / history.size,
        "previous_view_overlap": np.count_nonzero(current & previous) / current_count
        if previous is not None and current_count else None,
        "historical_view_overlap": known_count / current_count if current_count else None,
        "new_view_fraction": new_count / current_count if current_count else None,
    }


def run_search(directory, number, row, box, template, key, model, request, *,
               dataset, index, tag):
    source = dataset / row["image_path"]
    directory.mkdir(parents=True, exist_ok=True)
    result = {"task": number, "category": row["Category"], "parquet_row_index": index,
              "instruction": row["Description"], "directory": directory.name, "status": "running",
              "moves": 0, "error": None, "review_status": None, "steps": []}
    print(f"{tag} {row['Description']} → {directory}", flush=True)
    try:
        write_json(directory / "metadata.json", row)
        with Image.open(source) as image:
            jpeg = image.format == "JPEG"
            panorama = image.convert("RGB")
        if panorama.size != (row["Img_W"], row["Img_H"]):
            raise ValueError("panorama dimensions differ from the annotation")
        if jpeg:
            shutil.copyfile(source, directory / "panorama.jpg")
        else:
            panorama.save(directory / "panorama.jpg", quality=95)
        pixels = np.asarray(panorama)
        initial_yaw, initial_pitch = row["Pt_Theta"], row["Pt_Phi"]
        yaw, pitch = initial_yaw, initial_pitch
        memory = EgoSphere(*MEMORY_SIZE, center_on_initial_pan=True)
        mask = box_mask(box, math.radians(initial_yaw), *MEMORY_SIZE)
        history = []
        previous_mask = None
        with _session(key) as session:
            for step in range(1, MAX_MOVES + 2):
                folder = directory / f"step-{step:02d}"
                folder.mkdir(exist_ok=True)
                rgb, _, _ = erp_to_perspective(pixels, yaw, pitch, WIDTH, HEIGHT, HFOV, VFOV)
                poses = memory.trajectory
                history_mask = memory.mask
                view = observation(rgb, yaw, pitch, step)
                _, current_mask = memory.update(view)
                coverage = coverage_metrics(current_mask, previous_mask, history_mask)
                previous_mask = current_mask
                planes = frustum_planes(math.radians(yaw), math.radians(pitch), view.hfov, view.vfov)
                margin = frame_margin(box, planes)
                fully = margin >= -EPS
                fraction = visible_fraction(box, mask, current_mask, planes)
                reached_threshold = fraction >= STOP_VISIBLE_FRACTION
                state = {"step": step, "yaw_deg": yaw, "pitch_deg": pitch,
                         "box_visible_fraction": fraction, "visibility_threshold_met": reached_threshold,
                         "box_fully_visible": fully, "containment_margin": margin,
                         **coverage,
                         "revisit": any(close_pose((yaw, pitch), pose) for pose in poses),
                         "immediate_backtrack": (len(poses) >= 2 and close_pose((yaw, pitch), poses[-2])
                                                 and not close_pose((yaw, pitch), poses[-1])),
                         "api": None, "action": None}
                result["steps"].append(state)
                current_part = save_input_image(folder / "rgb.png", rgb)
                memory_part = save_input_image(folder / "egosphere.png", memory.render())
                print(f"{tag} step {step:02d} yaw/pitch={yaw:+.2f}/{pitch:+.2f}° "
                      f"box={state['box_visible_fraction']:.2%} full={fully} "
                      f"coverage={state['memory_coverage']:.2%} "
                      f"new={state['new_panorama_coverage']:.2%} revisit={state['revisit']}", flush=True)
                if reached_threshold:
                    state.update(action={"action": "stop"}, action_source="visibility_threshold",
                                 review_status="pending_manual_review")
                    write_json(folder / "action.json", state["action"])
                    result.update(status="stopped", review_status="pending_manual_review")
                elif result["moves"] == MAX_MOVES:
                    result["status"] = "move_limit"
                else:
                    prompt = template.format(
                        fixed_camera=FIXED_CAMERA,
                        yaw_deltas=", ".join(map(str, YAW_DELTAS)), pitch_deltas=", ".join(map(str, PITCH_DELTAS)),
                        instruction=row["Description"], initial_yaw=initial_yaw, initial_pitch=initial_pitch,
                        yaw=yaw, pitch=pitch, hfov=HFOV, vfov=VFOV, step=step, moves=result["moves"],
                        max_moves=MAX_MOVES, history=json.dumps(history, separators=(",", ":")),
                    )
                    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
                    body = {"model": model, "input": [{"role": "user", "content": [
                        {"type": "input_text", "text": prompt}, current_part, memory_part,
                    ]}], "enable_thinking": True, "reasoning": {"summary": "auto"}}
                    api = request(session, folder, body)
                    state["api"] = api
                    if api.get("error"):
                        result.update(status="api_error", error=api["error"])
                    else:
                        try:
                            reply = read_decision(api.pop("analysis"))
                            action = reply["action"]
                            state.update(teacher_decision=reply, action_source="teacher")
                            action = parse_move(action)
                            next_yaw = pan_delta(yaw + action["delta_theta"], 0)
                            next_pitch = pitch + action["delta_phi"]
                            state["commanded_yaw_pitch_deg"] = [next_yaw, next_pitch]
                            if not -90 <= next_pitch <= 90:
                                raise ValueError(f"commanded pitch {next_pitch:g}° outside [-90°, 90°]")
                            state["action"] = action
                            write_json(folder / "action.json", action)
                            yaw, pitch = next_yaw, next_pitch
                            history.append(action)
                            result["moves"] += 1
                        except (TypeError, ValueError) as error:
                            result.update(status="invalid_action", error=_redact(str(error), key))
                if state.get("teacher_decision"):
                    decision = state["teacher_decision"]
                    print(f"{tag} step {step:02d} teacher {decision['action']} · {decision['reasoning']}", flush=True)
                write_json(folder / "state.json", state)
                atomic_write(directory / "trajectory.json", json_line(result))
                if state["action"] and state["action"]["action"] == "move":
                    print(f"{tag} step {step:02d} MOVE executed → {yaw:+.2f}/{pitch:+.2f}°", flush=True)
                else:
                    print(f"{tag} step {step:02d} {result['status']} {result['error'] or ''}", flush=True)
                    break
    except Exception as error:
        result.update(status="error", error=_redact(f"{type(error).__name__}: {error}", key))
        print(f"{tag} {result['error']}", flush=True)
    atomic_write(directory / "trajectory.json", json_line(result))
    return result
