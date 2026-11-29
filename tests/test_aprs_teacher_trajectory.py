"""Run the standalone experiment with python -m tests.test_aprs_teacher_trajectory."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from camera.hikvision import Observation, pan_delta
from configs.paths import ROOT
from data_builder.teacher import FIXED_CAMERA, MOVE_RULE, YAW_RULE, accumulate, call_teacher, remote_connection
from memory.egosphere import EgoSphere
from memory.projection import perspective_to_erp
from models.actions import parse_action
from models.client import _image_part, _redact, _session
from tests.test_aprs_projection import DATASET, HFOV, VFOV, WIDTH, HEIGHT, SEED, render_view


MODEL = "qwen4-max"
OUTPUT = ROOT / "outputs/tests/aprs_teacher_trajectory"
PROMPT = Path(__file__).with_name("aprs_teacher_trajectory_prompt.txt")
QUOTAS = {"UNIQ": 3, "ALLO": 3, "EGO": 2, "MULTIHOP": 2}
MAX_STEPS = 20
REVISIT_DEG = 5
MEMORY_SIZE = (1024, 512)


def sample_rows():
    rows = list(enumerate(pq.read_table(DATASET / "data/train.parquet").to_pylist()))
    random.Random(SEED).shuffle(rows)
    remaining, seen, selected = QUOTAS.copy(), set(), []
    for index, row in rows:
        category, path = row["Category"], row["image_path"]
        if not remaining.get(category) or path in seen or not path or not (row["Description"] or "").strip():
            continue
        keys = ("Pt_Theta", "Pt_Phi", "Box_Theta", "Box_Phi",
                "Box_X_Norm", "Box_Y_Norm", "Box_W_Norm", "Box_H_Norm")
        if any(row[key] is None or not math.isfinite(row[key]) for key in keys):
            continue
        if not (abs(row["Pt_Theta"]) <= 180 and abs(row["Box_Theta"]) <= 180
                and abs(row["Pt_Phi"]) <= 90 and abs(row["Box_Phi"]) <= 90
                and row["Box_W_Norm"] > 0 and row["Box_H_Norm"] > 0
                and (DATASET / path).is_file()):
            continue
        seen.add(path)
        remaining[category] -= 1
        selected.append((index, row))
        if not any(remaining.values()):
            return selected
    raise ValueError(f"Not enough valid annotations on distinct panoramas: {remaining}")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def observation(rgb, yaw, pitch, step):
    return Observation(rgb, yaw, pitch, 1.0, HFOV, VFOV, WIDTH, HEIGHT, "", step)


def mark_panorama(panorama, initial):
    width = min(panorama.width, 1920)
    height = round(panorama.height * width / panorama.width)
    rgb = np.array(panorama.resize((width, height), Image.Resampling.LANCZOS))
    # APRS yaw -180° is column 0. The project ERP projector starts at pan 0°.
    view = observation(initial.rgb, initial.pan + 180, initial.tilt, 1)
    _, visible = perspective_to_erp(view, width, height)
    rgb[~visible] = (rgb[~visible].astype(np.uint16) * 3 // 4).astype(np.uint8)
    for yaw in range(-180, 180, 30):
        x = round((yaw + 180) * width / 360)
        cv2.line(rgb, (x, 0), (x, height - 1), (175, 175, 175), 1)
        cv2.putText(rgb, f"{yaw:+d}", (x + 3, height // 2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for pitch in range(-60, 61, 30):
        y = round((90 - pitch) * height / 180)
        cv2.line(rgb, (0, y), (width - 1, y), (175, 175, 175), 1)
        cv2.putText(rgb, f"{pitch:+d}", (width // 2 + 5, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # Use periodic neighbors for the outline so a view crossing the seam stays connected.
    padded = np.pad(visible.astype(np.uint8), ((0, 0), (1, 1)), mode="wrap")
    boundary = cv2.morphologyEx(padded, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    rgb[boundary[:, 1:-1].astype(bool)] = (55, 255, 95)
    x = int((initial.pan + 180) / 360 * width) % width
    y = min(height - 1, int((90 - initial.tilt) / 180 * height))
    for offset in (-width, 0, width):
        cv2.drawMarker(rgb, (x + offset, y), (77, 226, 255), cv2.MARKER_CROSS, 27, 2)
    return rgb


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


def parse_trajectory(text):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate JSON fields")
        return fields

    def reject_constant(value):
        raise ValueError(f"invalid JSON constant {value}")

    return json.loads(text, object_pairs_hook=unique_fields, parse_constant=reject_constant)


def validate_structure(trajectory):
    if (not isinstance(trajectory, dict) or trajectory.keys() != {"outcome", "steps"}
            or trajectory["outcome"] not in ("found", "failed")):
        raise ValueError("expected a trajectory object with outcome found or failed")
    steps = trajectory["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"expected 1–{MAX_STEPS} steps")
    for number, step in enumerate(steps, 1):
        if (not isinstance(step, dict) or step.keys() != {"step", "observation", "reasoning", "action"}
                or type(step["step"]) is not int or step["step"] != number
                or any(not isinstance(step[key], str) or not step[key].strip()
                       for key in ("observation", "reasoning"))):
            raise ValueError(f"invalid step {number} fields")


def target_box_mask(row, initial_yaw):
    width, height = MEMORY_SIZE
    # EgoSphere is centered on initial_yaw, so its column samples APRS yaw
    # initial_yaw + (360*u - 180). Compare in the original APRS ERP coordinates.
    u = (np.arange(width) + 0.5) / width + initial_yaw / 360
    v = (np.arange(height)[:, None] + 0.5) / height
    inside_x = (u - row["Box_X_Norm"]) % 1 < row["Box_W_Norm"]
    inside_y = (v >= row["Box_Y_Norm"]) & (v < row["Box_Y_Norm"] + row["Box_H_Norm"])
    return inside_x & inside_y


def target_geometry(row, view, frustum, box):
    heading = math.radians(pan_delta(row["Box_Theta"], view.pan))
    latitude, pitch = map(math.radians, (row["Box_Phi"], view.tilt))
    forward = math.cos(latitude) * math.cos(heading)
    right = math.cos(latitude) * math.sin(heading)
    down = math.sin(pitch) * forward - math.cos(pitch) * math.sin(latitude)
    depth = math.cos(pitch) * forward + math.sin(pitch) * math.sin(latitude)
    visible = (depth > 0
               and abs(right) <= depth * math.tan(math.radians(HFOV / 2))
               and abs(down) <= depth * math.tan(math.radians(VFOV / 2)))
    pixels = int(box.sum())
    return {
        "target_center_visible": visible,
        "target_center_distance_deg": math.degrees(math.acos(max(-1.0, min(1.0, depth)))),
        "target_box_visible_fraction_erp": int(np.count_nonzero(box & frustum)) / pixels if pixels else None,
    }


def same_pose(first, second):
    return abs(pan_delta(first[0], second[0])) <= REVISIT_DEG and abs(first[1] - second[1]) <= REVISIT_DEG


def capture(folder, row, view, memory, box, record, *, terminal=False):
    pose = (view.pan, view.tilt)
    history = memory.trajectory
    revisit = any(same_pose(pose, previous) for previous in history)
    backtrack = (len(history) >= 2 and same_pose(pose, history[-2])
                 and not same_pose(pose, history[-1]))
    _, frustum = memory.update(view)
    record.update(
        yaw_deg=view.pan, pitch_deg=view.tilt, memory_coverage=memory.coverage,
        revisit=revisit, immediate_backtrack=backtrack, terminal_after_move=terminal,
        **target_geometry(row, view, frustum, box),
    )
    folder.mkdir()
    Image.fromarray(view.rgb).save(folder / "rgb.jpg", quality=95)
    Image.fromarray(memory.render()).save(folder / "egosphere.png")


def replay(directory, row, trajectory, panorama, initial, result, tag):
    memory = EgoSphere(*MEMORY_SIZE, center_on_initial_pan=True)
    box = target_box_mask(row, initial.pan)
    view = initial
    steps = trajectory["steps"]
    move_pending = False
    for position, step in enumerate(steps, 1):
        folder = directory / f"step-{position:02d}"
        info = dict(step)
        capture(folder, row, view, memory, box, info)
        move_pending = False
        try:
            action = parse_action(json.dumps(step["action"], allow_nan=False))
            if action["action"] == "stop":
                if position != len(steps) or trajectory["outcome"] != "found":
                    raise ValueError("stop is allowed only at the end of a found trajectory")
                result["stop"] = {key: info[key] for key in
                                  ("step", "yaw_deg", "pitch_deg", "target_center_visible",
                                   "target_box_visible_fraction_erp", "target_center_distance_deg")}
            else:
                yaw = pan_delta(view.pan + action["delta_theta"], 0)
                pitch = view.tilt + action["delta_phi"]
                info["commanded_pose"] = {"yaw_deg": yaw, "pitch_deg": pitch}
                if not -90 <= pitch <= 90:
                    info["pitch_out_of_range"] = True
                    raise ValueError(f"commanded pitch {pitch:g}° is outside [-90°, 90°]")
                move_pending = True
        except (TypeError, ValueError) as error:
            info["action_error"] = str(error)
            result["error"] = f"step {position}: {error}"
            result["status"] = "invalid_action"
        result["frames"].append(info)
        write_json(folder / "state.json", info)
        print(f"{tag} step {position:02d} yaw/pitch={view.pan:+.2f}/{view.tilt:+.2f}° "
              f"center={info['target_center_visible']} box={info['target_box_visible_fraction_erp']} "
              f"revisit={info['revisit']} action={step['action']}", flush=True)
        if result["error"]:
            return
        if move_pending:
            rgb, _, _ = render_view(panorama, yaw, pitch)
            view = observation(rgb, yaw, pitch, position + 1)
            result["moves_executed"] += 1
    if move_pending:
        info = {"step": None, "after_step": len(steps)}
        folder = directory / "terminal_view"
        capture(folder, row, view, memory, box, info, terminal=True)
        result["frames"].append(info)
        write_json(folder / "state.json", info)
        print(f"{tag} after final move yaw/pitch={view.pan:+.2f}/{view.tilt:+.2f}° "
              f"center={info['target_center_visible']} box={info['target_box_visible_fraction_erp']}", flush=True)
    if trajectory["outcome"] == "found" and result["stop"] is None:
        result.update(status="invalid_trajectory", error="found requires a final stop")
    else:
        result["status"] = "replayed"


def run_task(output, number, sample, template, endpoint, key, timeout):
    index, row = sample
    source = DATASET / row["image_path"]
    directory = output / f"{number:02d}_{row['Category']}_{source.stem}"
    directory.mkdir()
    tag = f"[{number:02d}/{sum(QUOTAS.values())}]"
    result = {
        "task": number, "parquet_row_index": index, "category": row["Category"],
        "instruction": row["Description"], "directory": directory.name, "model": MODEL,
        "requested": False, "elapsed_seconds": None, "usage": None, "http_status": None,
        "outcome": None, "trajectory_length": None, "moves_executed": 0, "frames": [],
        "stop": None, "status": "failed", "error": None,
    }
    print(f"{tag} {row['Category']} {row['Description']} → {directory}", flush=True)
    try:
        write_json(directory / "metadata.json", row)
        with Image.open(source) as image:
            source_is_jpeg = image.format == "JPEG"
            panorama = image.convert("RGB")
        if panorama.size != (row["Img_W"], row["Img_H"]):
            raise ValueError("panorama dimensions differ from the annotation")
        if source_is_jpeg:
            shutil.copyfile(source, directory / "panorama.jpg")
        else:
            panorama.save(directory / "panorama.jpg", quality=95)
        pixels = np.asarray(panorama)
        yaw, pitch = row["Pt_Theta"], row["Pt_Phi"]
        rgb, _, _ = render_view(pixels, yaw, pitch)
        initial = observation(rgb, yaw, pitch, 1)
        grid = mark_panorama(panorama, initial)
        Image.fromarray(grid).save(directory / "panorama_grid.png")
        Image.fromarray(rgb).save(directory / "initial_view.png")
        target, _, _ = render_view(pixels, row["Box_Theta"], row["Box_Phi"])
        Image.fromarray(target).save(directory / "target_reference.jpg", quality=95)

        prompt = template.format(action_rules=f"{FIXED_CAMERA} {MOVE_RULE} {YAW_RULE}",
                                 max_steps=MAX_STEPS, yaw=yaw, pitch=pitch,
                                 hfov=HFOV, vfov=VFOV, width=WIDTH, height=HEIGHT,
                                 instruction=row["Description"])
        (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
        content = [{"type": "input_text", "text": prompt}]
        for label, image in (("Grid panorama", grid), ("Initial RGB camera view", rgb)):
            content.extend([{"type": "input_text", "text": label},
                            {"type": "input_image", "image_url": _image_part(image)["image_url"]["url"]}])
        body = {"model": MODEL, "input": [{"role": "user", "content": content}],
                "enable_thinking": True, "reasoning": {"summary": "auto"}}

        print(f"{tag} request {MODEL}, initial yaw/pitch={yaw:+.2f}/{pitch:+.2f}°", flush=True)
        with _session(key) as session:
            result["requested"] = True
            raw = call_teacher(session, endpoint, key, body, timeout, result, extract=response_text)
        if raw is not None:
            (directory / "raw_response.txt").write_text(raw, encoding="utf-8")
        if result["error"]:
            result["status"] = "api_or_response_error"
        else:
            result["status"] = "invalid_trajectory"
            trajectory = parse_trajectory(result.pop("analysis"))
            validate_structure(trajectory)
            write_json(directory / "trajectory.json", trajectory)
            result.update(outcome=trajectory["outcome"], trajectory_length=len(trajectory["steps"]),
                          status="replay_error")
            replay(directory, row, trajectory, pixels, initial, result, tag)
    except Exception as error:
        result["error"] = _redact(f"{type(error).__name__}: {error}", key)
    frames = result.pop("frames")
    result["observations"] = len(frames)
    result["final_view"] = ({key: frames[-1][key] for key in
                             ("yaw_deg", "pitch_deg", "target_center_visible", "target_box_visible_fraction_erp")}
                            if frames else None)
    result["first_center_visible_step"] = next(
        ((frame["step"] or frame["after_step"] + 1) for frame in frames if frame["target_center_visible"]), None)
    result["max_box_visible_fraction_erp"] = max(
        (frame["target_box_visible_fraction_erp"] for frame in frames
         if frame["target_box_visible_fraction_erp"] is not None), default=None)
    result["revisits"] = sum(frame["revisit"] for frame in frames)
    result["immediate_backtracks"] = sum(frame["immediate_backtrack"] for frame in frames)
    result["illegal_actions"] = sum("action_error" in frame for frame in frames)
    result["pitch_violations"] = sum(frame.get("pitch_out_of_range", False) for frame in frames)
    write_json(directory / "result.json", result)
    print(f"{tag} {result['status']} outcome={result['outcome']} "
          f"API={result['elapsed_seconds']}s error={result['error']}", flush=True)
    return result


def write_report(output, results):
    usage = Counter()
    for record in results:
        accumulate(usage, record)
    counts = Counter(record["status"] for record in results)
    outcomes = Counter(record["outcome"] for record in results if record["outcome"] is not None)
    total_api = round(sum(record["elapsed_seconds"] or 0 for record in results), 3)
    stops = [record["stop"] for record in results if record["stop"] is not None]
    lengths = [record["trajectory_length"] for record in results if record["trajectory_length"] is not None]
    replay_stats = {
        "trajectory_length_range": [min(lengths), max(lengths)] if lengths else None,
        "target_center_visible_in_any_view": sum(r["first_center_visible_step"] is not None for r in results),
        "stops": len(stops),
        "stops_with_target_center_visible": sum(stop["target_center_visible"] for stop in stops),
        "revisits": sum(r["revisits"] for r in results),
        "immediate_backtracks": sum(r["immediate_backtracks"] for r in results),
        "illegal_actions": sum(r["illegal_actions"] for r in results),
        "pitch_violations": sum(r["pitch_violations"] for r in results),
    }
    summary = {
        "model": MODEL, "seed": SEED, "max_steps": MAX_STEPS, "categories": QUOTAS,
        "camera": {"hfov_deg": HFOV, "vfov_deg": VFOV, "width": WIDTH, "height": HEIGHT},
        "revisit_tolerance_deg_per_axis": REVISIT_DEG, "status_counts": counts,
        "model_reported_outcomes": outcomes, "usage": usage, "total_api_seconds": total_api,
        "replay": replay_stats, "tasks": results,
    }
    write_json(output / "summary.json", summary)
    lines = [
        "# APRS 教师搜索轨迹实验", "",
        f"模型 {MODEL}，种子 {SEED}，{len(results)} 条任务，单任务最多 {MAX_STEPS} 个动作。",
        f"API 请求 {usage['requests']} 次，累计 API 耗时 {total_api:.3f} 秒。状态 {dict(counts)}。",
        f"模型自报结果 {dict(outcomes)}。接口 token 统计 {dict(usage)}。", "",
        f"轨迹步数范围 {replay_stats['trajectory_length_range']}。"
        f"{replay_stats['target_center_visible_in_any_view']} 条任务曾几何可见目标中心，"
        f"{replay_stats['stops_with_target_center_visible']} / {len(stops)} 次停止时目标中心可见。"
        f"合计 {replay_stats['revisits']} 次重复视角、{replay_stats['immediate_backtracks']} 次即时往返、"
        f"{replay_stats['illegal_actions']} 个非法动作和 {replay_stats['pitch_violations']} 次 pitch 越界。", "",
        "完整全景随请求发送。有限视野约束来自提示词，无法验证模型内是否使用过未访问区域。",
        "可见比例按 EgoSphere 网格中落在真值 ERP 框内的像素中心估计，包含几何视野裁切，"
        "不衡量遮挡或语义识别。重复指 yaw 和 pitch 与较早视角各相差不超过 5°，"
        "往返指 A→B→A 且 B 与 A 超出该范围。最后一个动作若为 move，另回放其到达视图。", "",
    ]
    for r in results:
        stop, final = r["stop"], r["final_view"]
        stop_pose = f"{stop['yaw_deg']:+.2f}° / {stop['pitch_deg']:+.2f}°" if stop else "无"
        final_pose = f"{final['yaw_deg']:+.2f}° / {final['pitch_deg']:+.2f}°" if final else "无"
        api_tokens = r["usage"] or {}
        lines.extend([
            f"## {r['task']:02d} {r['category']} · {r['instruction']}", "",
            f"- 运行状态 `{r['status']}`，模型自报 `{r['outcome']}`，轨迹步数 {r['trajectory_length']}，"
            f"执行移动 {r['moves_executed']} 次。",
            f"- 停止 yaw / pitch {stop_pose}，停止时中心可见 {stop['target_center_visible'] if stop else '无'}，"
            f"最后回放位置 {final_pose}。",
            f"- 首次中心可见帧 {r['first_center_visible_step']}，最高目标框可见比例 "
            f"{r['max_box_visible_fraction_erp']}，重复视角 {r['revisits']}，即时往返 {r['immediate_backtracks']}。",
            f"- 非法动作 {r['illegal_actions']}，pitch 越界 {r['pitch_violations']}，"
            f"HTTP {r['http_status']}，API 耗时 {r['elapsed_seconds']} 秒，"
            f"tokens（输入 / 输出 / 总计）{api_tokens.get('input_tokens')} / "
            f"{api_tokens.get('output_tokens')} / {api_tokens.get('total_tokens')}。",
            f"- [任务详情]({r['directory']}/result.json)",
        ])
        if r["error"]:
            lines.append(f"- 错误 `{r['error']}`")
        lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="HTTPS API base including /v1")
    parser.add_argument("--api-config", type=Path, help="Existing JSON credentials")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Directory for a new experiment")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    if args.workers < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--workers and --timeout must be positive")
    endpoint, key = remote_connection(args.api_config, args.base_url)
    samples = sample_rows()
    template = PROMPT.read_text(encoding="utf-8")
    args.output.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_task, args.output, number, sample, template, endpoint, key, args.timeout)
                   for number, sample in enumerate(samples, 1)]
        results = [future.result() for future in futures]
    write_report(args.output, results)
    print(f"Summary: {args.output / 'summary.json'}\nReport: {args.output / 'report.md'}", flush=True)
    return int(not all(result["status"] == "replayed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
