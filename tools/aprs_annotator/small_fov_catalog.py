"""Build the SmallFOV v1 catalog from the official Train split only."""

import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from camera.hikvision import pan_delta
from data_builder.aprs_rows import indexed_rows
from data_builder.aprs_visibility import EPS, box_angles, frame_margin
from memory.projection import perspective_angles

from .geometry import ERP_SIZE, HFOV, RGB_SIZE, VFOV, box_visibility, move_to, pose
from .session import write_json

DATASET = Path("/home/xiaofeng/datasets/APRS/ARPS_datasets")
OUTPUT = DATASET.with_name("APRS_SFT_SmallFOV")
STEP = 15
FINE_STEP = 5
FINE_OUTPUT = DATASET.with_name("APRS_SFT_SmallFOV_5deg")
STOP_THRESHOLD = 0.8
ACTION_SPACE = (tuple(range(-165, 181, STEP)), tuple(range(-180, 181, STEP)))
CAMERA = {"hfov_deg": HFOV, "vfov_deg": VFOV, "rgb_size": list(RGB_SIZE),
          "egosphere_size": list(ERP_SIZE)}
DIRECTORIES = ("panoramas", "tasks", "sft", "metadata")
QUICK_TURNS = (-90, 90, 180)
NUDGES = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}


def action_space(step):
    if step not in (STEP, FINE_STEP):
        raise ValueError("标注步长仅支持 5° 或 15°")
    return ACTION_SPACE if step == STEP else (range(-180 + step, 181, step), range(-180, 181, step))


def click_move(current, u, v, initial_yaw, *, step=STEP):
    # The shared EgoSphere puts the initial yaw at the horizontal center.
    if type(u) not in (int, float) or not 0 <= u <= 1:
        raise ValueError("点击坐标必须在 EgoSphere 内")
    world_u = (u + initial_yaw / 360) % 1
    return move_to(current, world_u, v, action_space(step))[1:]


def camera_move(current, body, initial_yaw, *, step=STEP):
    if "nudge" in body:
        direction = body["nudge"]
        if not isinstance(direction, str) or direction not in NUDGES:
            raise ValueError("微调方向无效")
        yaw_step, pitch_step = NUDGES[direction]
        turn, tilt = step * yaw_step, step * pitch_step
    elif "turn" in body:
        turn, tilt = body["turn"], 0
        if type(turn) is not int or turn not in QUICK_TURNS:
            raise ValueError("快捷旋转仅支持 −90°、+90° 和 180°")
    else:
        return click_move(current, body.get("u"), body.get("v"), initial_yaw, step=step)
    pitch = current["pitch_deg"] + tilt
    if not -90 <= pitch <= 90:
        raise ValueError("已到可达俯仰边界")
    return ({"action": "move", "delta_theta": turn, "delta_phi": tilt},
            pose(pan_delta(current["yaw_deg"] + turn, 0), pitch))


def fov_outline(orientation, initial_yaw):
    """Project each edge of the candidate sensor onto the initial-centered ERP."""
    t = np.linspace(-1, 1, 49)
    one = np.ones_like(t)
    x = np.concatenate((t, one[1:], -t[1:], -one[1:]))
    y = np.concatenate((-one, t[1:], one[1:], -t[1:]))
    lon, lat = perspective_angles(x * math.tan(math.radians(HFOV / 2)),
                                 y * math.tan(math.radians(VFOV / 2)),
                                 orientation["yaw_deg"] - initial_yaw, orientation["pitch_deg"])
    return np.column_stack(((lon / math.tau + 0.5) % 1, 0.5 - lat / math.pi)).round(7).tolist()


def initial_pose(row):
    return pose(row["Pt_Theta"], row["Pt_Phi"])


def target_pose(row):
    return pose(row["Box_Theta"], row["Box_Phi"])


def unit_rays(yaw, pitch):
    """World coordinates right, up, forward."""
    return np.stack(np.broadcast_arrays(np.cos(pitch) * np.sin(yaw), np.sin(pitch),
                                        np.cos(pitch) * np.cos(yaw)), axis=-1)


def reachable_pose(row, *, step=STEP):
    """Find any feasible lattice pose using bounds on the same 256² ERP samples as STOP."""
    box = box_angles(row)
    left, right, bottom, top = box
    start = initial_pose(row)
    yaw_offsets, pitch_offsets = action_space(step)
    yaws = [pan_delta(start["yaw_deg"] + d, 0) for d in yaw_offsets]
    pitches = [start["pitch_deg"] + d for d in pitch_offsets
               if -90 <= start["pitch_deg"] + d <= 90]
    yaws, pitches = (array.ravel() for array in np.meshgrid(yaws, pitches))
    yaw, pitch = np.radians(yaws), np.radians(pitches)
    forward = unit_rays(yaw, pitch)
    horizontal = unit_rays(yaw + np.pi / 2, 0)
    vertical = unit_rays(yaw, pitch + np.pi / 2)
    normals = []
    for fov, side in ((HFOV, horizontal), (VFOV, vertical)):
        half = math.radians(fov / 2)
        normals.extend((math.sin(half) * forward + math.cos(half) * side,
                        math.sin(half) * forward - math.cos(half) * side))
    planes = np.stack(normals, axis=1)

    # Try near the box center first. A fully contained box is an immediate witness.
    center = unit_rays((left + right) / 2, (bottom + top) / 2)
    ordered = np.argsort(-(forward @ center))
    best = ordered[0]
    if frame_margin(box, planes[best]) > EPS:
        return pose(float(yaws[best]), float(pitches[best]))

    # Each coarse cell contains 16×16 equally weighted STOP samples. A unit
    # ray can move at most half the sum of the cell's angular side lengths.
    # Reject whole cells only if one plane excludes all of their samples.
    u = (np.arange(16) + 0.5) / 16
    rays = unit_rays(left + (right - left) * u, bottom + (top - bottom) * u[:, None]).reshape(-1, 3)
    radius = ((right - left) + (top - bottom)) / 32 + EPS
    dots = (planes.reshape(-1, 3) @ rays.T).reshape(len(planes), 4, -1)
    possible = (dots >= -radius).all(axis=1).mean(axis=1) >= STOP_THRESHOLD
    for index in ordered[possible[ordered]]:
        candidate = pose(float(yaws[index]), float(pitches[index]))
        if box_visibility(row, *candidate.values()) >= STOP_THRESHOLD:
            return candidate
    return None


def catalog(dataset, output, *, step=STEP):
    action_space(step)
    source = dataset / "data/train.parquet"
    # Protocol identifier: keep stable when renaming the accumulating annotation directory.
    version = "APRS_SFT_SmallFOV_v1" if step == STEP else f"APRS_SFT_SmallFOV_{step}deg_v1"
    signature = {"version": version, "source": str(source),
                 "train_sha256": sha256(source.read_bytes()).hexdigest(), "camera": CAMERA,
                 "action_step_deg": step, "stop_visible_fraction": STOP_THRESHOLD,
                 "visibility": "256×256 ERP box sample centers", "scheduling_seed": 20261210}
    for directory in DIRECTORIES:
        (output / directory).mkdir(exist_ok=True)
    manifest = output / "tasks/train.json"
    if manifest.exists():
        result = json.loads(manifest.read_text())
        if result["configuration"] != signature:
            raise ValueError("Train 来源或标注协议已变更，请使用新的输出目录")
        return result
    if step != STEP and ((output / "trajectories").exists()
                         or any((output / "tasks").glob("train-*/trajectory.json"))):
        raise ValueError("已有轨迹缺少标注协议，请为 5° 标注使用新目录")

    rows = pq.read_table(source).to_pylist()
    tasks = []
    for index, row in indexed_rows(rows):
        task = {"id": f"train-{index:06d}", "row_index": index, "official": row}
        tasks.append(task)
        try:
            if any(not math.isfinite(row[key]) for key in (
                    "Pt_Theta", "Pt_Phi", "Box_Theta", "Box_Phi", "Box_X", "Box_Y", "Box_W", "Box_H")):
                raise ValueError("invalid numeric annotation")
            if not (abs(row["Pt_Theta"]) <= 180 and abs(row["Box_Theta"]) <= 180
                    and abs(row["Pt_Phi"]) <= 90 and abs(row["Box_Phi"]) <= 90
                    and row["Description"].strip()):
                raise ValueError("invalid orientation or description")
            filename = row["Filename"]
            if (Path(filename).name != filename or row["image_path"] != f"train/{filename}"
                    or not (dataset / row["image_path"]).is_file()):
                raise ValueError("missing train panorama")
            task["reachable_pose"] = reachable_pose(row, step=step)
            task["eligibility"] = "candidate" if task["reachable_pose"] else "unreachable"
        except (ValueError, TypeError, AttributeError):
            task["eligibility"] = "invalid"
            task["official"] = {key: None if isinstance(value, float) and not math.isfinite(value)
                                else value for key, value in row.items()}
    eligible = [task["official"] for task in tasks if task["eligibility"] == "candidate"]

    def counts(records):
        return {"tasks": len(records), "scenes": len({row["Filename"] for row in records}),
                "categories": dict(Counter(row["Category"] for row in records))}

    result = {"configuration": signature, "statistics": {
        "official_train": counts(rows), "candidates": counts(eligible),
        "eligibility": dict(Counter(task["eligibility"] for task in tasks))}, "tasks": tasks}
    write_json(manifest, result)
    return result
