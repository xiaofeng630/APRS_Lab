"""Run the closed loop with python -m tests.test_aprs_teacher_trajectory."""

import argparse
import base64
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
from models.actions import parse_action
from models.client import _image_part, _redact, _session
from tests.aprs_visibility import EPS, box_angles, box_mask, fit_pose, frame_margin, frustum_planes, visible_fraction
from tests.test_aprs_projection import DATASET, HFOV, VFOV, WIDTH, HEIGHT, SEED, render_view


MODEL = "qwen4-max"
OUTPUT = ROOT / "outputs/tests/aprs_teacher_trajectory"
PROMPT = Path(__file__).with_name("aprs_teacher_step_prompt.txt")
SAMPLE_COUNT = 3
MAX_MOVES = 20
REVISIT_DEG = 5
MEMORY_SIZE = (1024, 512)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def observation(rgb, yaw, pitch, step):
    return Observation(rgb, yaw, pitch, 1.0, HFOV, VFOV, WIDTH, HEIGHT, "", step)


def mark_panorama(panorama):
    width = min(panorama.width, 1920)
    height = round(panorama.height * width / panorama.width)
    rgb = np.array(panorama.resize((width, height), Image.Resampling.LANCZOS))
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


def sample_rows():
    rows = list(enumerate(pq.read_table(DATASET / "data/train.parquet").to_pylist()))
    random.Random(SEED).shuffle(rows)
    seen, selected, exclusions = set(), [], []
    for index, row in rows:
        path = row["image_path"]
        reason = None
        keys = ("Pt_Theta", "Pt_Phi", "Box_X", "Box_Y", "Box_W", "Box_H")
        if not path or not (row["Description"] or "").strip() or not (DATASET / path).is_file():
            reason = "missing instruction or image"
        elif path in seen:
            reason = "panorama already selected"
        elif (any(row[key] is None or not math.isfinite(row[key]) for key in keys)
              or abs(row["Pt_Theta"]) > 180 or abs(row["Pt_Phi"]) > 90):
            reason = "invalid starting orientation or target box"
        else:
            try:
                box = box_angles(row)
                witness, reason = fit_pose(box)
            except ValueError as error:
                reason = str(error)
            if reason is None:
                selected.append((index, row, box, witness))
                seen.add(path)
                if len(selected) == SAMPLE_COUNT:
                    return selected, exclusions
                continue
        exclusions.append({"parquet_row_index": index, "image_path": path, "reason": reason})
    raise ValueError(f"Found only {len(selected)} eligible annotations")


def save_input_image(path, rgb):
    url = _image_part(rgb)["image_url"]["url"]
    path.write_bytes(base64.b64decode(url.split(",", 1)[1]))
    return {"type": "input_image", "image_url": url}


def read_decision(text):
    reply = parse_json(text)
    if (not isinstance(reply, dict) or reply.keys() != {"observation", "reasoning", "action"}
            or any(not isinstance(reply[k], str) or not reply[k].strip() for k in ("observation", "reasoning"))):
        raise ValueError("expected observation, reasoning and action fields")
    return reply


def close_pose(first, second):
    return abs(pan_delta(first[0], second[0])) <= REVISIT_DEG and abs(first[1] - second[1]) <= REVISIT_DEG


def run_task(output, number, sample, template, endpoint, key, timeout):
    index, row, box, witness = sample
    source = DATASET / row["image_path"]
    directory = output / f"{number:02d}_{row['Category']}_{source.stem}"
    directory.mkdir()
    tag = f"[{number}/{SAMPLE_COUNT}]"
    result = {"task": number, "category": row["Category"], "parquet_row_index": index,
              "instruction": row["Description"], "directory": directory.name, "status": "running",
              "moves": 0, "error": None, "steps": []}
    print(f"{tag} {row['Description']} → {directory}", flush=True)
    try:
        write_json(directory / "metadata.json", row)
        write_json(directory / "eligibility.json",
                   {"fit_witness_yaw_pitch_deg": [pan_delta(math.degrees(witness[0]), 0), math.degrees(witness[1])]})
        with Image.open(source) as image:
            jpeg = image.format == "JPEG"
            panorama = image.convert("RGB")
        if panorama.size != (row["Img_W"], row["Img_H"]):
            raise ValueError("panorama dimensions differ from the annotation")
        if jpeg:
            shutil.copyfile(source, directory / "panorama.jpg")
        else:
            panorama.save(directory / "panorama.jpg", quality=95)
        grid_file = directory / "panorama_grid.png"
        grid_part = save_input_image(grid_file, mark_panorama(panorama))
        pixels = np.asarray(panorama)
        initial_yaw, initial_pitch = row["Pt_Theta"], row["Pt_Phi"]
        yaw, pitch = initial_yaw, initial_pitch
        memory = EgoSphere(*MEMORY_SIZE, center_on_initial_pan=True)
        mask = box_mask(box, math.radians(initial_yaw), *MEMORY_SIZE)
        history = []
        with _session(key) as session:
            for step in range(1, MAX_MOVES + 2):
                folder = directory / f"step-{step:02d}"
                folder.mkdir()
                rgb, _, _ = render_view(pixels, yaw, pitch)
                poses = memory.trajectory
                _, current_mask = memory.update(observation(rgb, yaw, pitch, step))
                planes = frustum_planes(math.radians(yaw), math.radians(pitch))
                margin = frame_margin(box, planes)
                fully = margin >= -EPS
                state = {"step": step, "yaw_deg": yaw, "pitch_deg": pitch,
                         "box_visible_fraction": 1.0 if fully else visible_fraction(box, mask, current_mask, planes),
                         "box_fully_visible": fully, "containment_margin": margin,
                         "memory_coverage": memory.coverage,
                         "revisit": any(close_pose((yaw, pitch), pose) for pose in poses),
                         "immediate_backtrack": (len(poses) >= 2 and close_pose((yaw, pitch), poses[-2])
                                                 and not close_pose((yaw, pitch), poses[-1])),
                         "api": None, "action": None}
                result["steps"].append(state)
                current_part = save_input_image(folder / "rgb.png", rgb)
                memory_part = save_input_image(folder / "egosphere.png", memory.render())
                print(f"{tag} step {step:02d} yaw/pitch={yaw:+.2f}/{pitch:+.2f}° "
                      f"box={state['box_visible_fraction']:.2%} full={fully} "
                      f"revisit={state['revisit']}", flush=True)
                if fully:
                    state.update(action={"action": "stop"}, action_source="geometry")
                    write_json(folder / "action.json", state["action"])
                    result["status"] = "stopped"
                elif result["moves"] == MAX_MOVES:
                    result["status"] = "move_limit"
                else:
                    (folder / "panorama_grid.png").hardlink_to(grid_file)
                    prompt = template.format(
                        action_rules=f"{FIXED_CAMERA} {MOVE_RULE} {YAW_RULE}",
                        instruction=row["Description"], initial_yaw=initial_yaw, initial_pitch=initial_pitch,
                        yaw=yaw, pitch=pitch, hfov=HFOV, vfov=VFOV, step=step, moves=result["moves"],
                        max_moves=MAX_MOVES, history=json.dumps(history, separators=(",", ":")),
                    )
                    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
                    body = {"model": MODEL, "input": [{"role": "user", "content": [
                        {"type": "input_text", "text": prompt}, current_part, memory_part, grid_part,
                    ]}], "enable_thinking": True, "reasoning": {"summary": "auto"}}
                    api = {"model": MODEL, "requested": True, "usage": None, "elapsed_seconds": None}
                    state["api"] = api
                    raw = call_teacher(session, endpoint, key, body, timeout, api, extract=response_text)
                    if raw is not None:
                        (folder / "raw_response.txt").write_text(raw, encoding="utf-8")
                    if api.get("error"):
                        result.update(status="api_error", error=api["error"])
                    else:
                        try:
                            reply = read_decision(api.pop("analysis"))
                            action = reply["action"]
                            state.update(teacher_decision=reply, action_source="teacher")
                            action = parse_action(json.dumps(action, allow_nan=False))
                            if action["action"] != "move":
                                raise ValueError("teacher must return MOVE")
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
                write_json(directory / "trajectory.json", result)
                if state["action"] and state["action"]["action"] == "move":
                    print(f"{tag} step {step:02d} MOVE executed → {yaw:+.2f}/{pitch:+.2f}°", flush=True)
                else:
                    print(f"{tag} step {step:02d} {result['status']} {result['error'] or ''}", flush=True)
                    break
    except Exception as error:
        result.update(status="error", error=_redact(f"{type(error).__name__}: {error}", key))
        print(f"{tag} {result['error']}", flush=True)
    write_json(directory / "trajectory.json", result)
    return result


def summarize(output, results, exclusions):
    usage = Counter()
    api_seconds = 0.0
    rows = []
    for result in results:
        frames = result["steps"]
        calls = [frame["api"] for frame in frames if frame["api"] is not None]
        task_usage = Counter()
        for call in calls:
            accumulate(task_usage, call)
            accumulate(usage, call)
        elapsed = round(sum(call["elapsed_seconds"] or 0 for call in calls), 3)
        api_seconds += elapsed
        rows.append({
            **{key: value for key, value in result.items() if key != "steps"},
            "box_visible_fractions": [frame["box_visible_fraction"] for frame in frames],
            "box_fully_visible_by_step": [frame["box_fully_visible"] for frame in frames],
            "stop_yaw_pitch_deg": [frames[-1]["yaw_deg"], frames[-1]["pitch_deg"]]
            if result["status"] == "stopped" else None,
            "revisits": sum(frame["revisit"] for frame in frames),
            "immediate_backtracks": sum(frame["immediate_backtrack"] for frame in frames),
            "api_seconds": elapsed, "usage": task_usage,
        })
    successes = sum(r["status"] == "stopped" for r in rows)
    summary = {"model": MODEL, "seed": SEED, "max_moves": MAX_MOVES,
               "camera": {"hfov_deg": HFOV, "vfov_deg": VFOV, "width": WIDTH, "height": HEIGHT},
               "successes": successes, "success_rate": successes / len(rows),
               "excluded_candidates": len(exclusions), "exclusion_reasons": Counter(r["reason"] for r in exclusions),
               "moves": sum(r["moves"] for r in rows), "revisits": sum(r["revisits"] for r in rows),
               "immediate_backtracks": sum(r["immediate_backtracks"] for r in rows),
               "api_seconds": round(api_seconds, 3), "usage": usage, "tasks": rows}
    write_json(output / "summary.json", summary)
    lines = [
        "# APRS 教师闭环搜索实验", "",
        f"固定种子 {SEED}，模型 {MODEL}。几何停止 {successes}/{len(rows)}，"
        f"共执行 {summary['moves']} 次移动，重复视角 {summary['revisits']} 次，"
        f"即时往返 {summary['immediate_backtracks']} 次。",
        f"共 {usage['requests']} 次请求，累计 API 耗时 {summary['api_seconds']:.3f} 秒。"
        f"接口 token 统计 {dict(usage)}。", "",
        "STOP 依据当前视锥四个球面半空间对原始目标框的连续包含。"
        "可见比例使用当前视野 Mask，按 ERP 采样。采样可能遗漏窄边，因此比例为 100% 时仍需检查连续包含。"
        "STOP 只衡量几何完整取景。"
        "重复视角按 yaw 和 pitch 分别在 5° 内统计。"
        "教师同时收到带网格的完整全景图，本报告统计有全景参考时的闭环表现。", "",
        f"从固定顺序筛选时跳过 {len(exclusions)} 条候选。"
        f"原因汇总 {dict(summary['exclusion_reasons'])}。"
        " [筛选明细](sampling.json)", "",
    ]
    for r in rows:
        fractions = " → ".join(f"{value:.1%}" + ("（完整）" if full else "（未完整）" if value >= .9995 else "")
                               for value, full in zip(r["box_visible_fractions"], r["box_fully_visible_by_step"]))
        lines.extend([
            f"## {r['task']:02d} · {r['instruction']}", "",
            f"- 状态 `{r['status']}`，执行移动 {r['moves']} 次，"
            f"STOP 的 yaw/pitch {r['stop_yaw_pitch_deg']}。",
            f"- 按步可见比例 {fractions or '无'}。重复视角 {r['revisits']} 次，"
            f"即时往返 {r['immediate_backtracks']} 次。",
            f"- 请求 {r['usage']['requests']} 次，累计耗时 {r['api_seconds']:.3f} 秒，"
            f"接口 token 统计 {dict(r['usage'])}。",
            f"- [轨迹和逐步状态]({r['directory']}/trajectory.json)", "",
        ])
        if r["error"]:
            lines.extend([f"错误 `{r['error']}`", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="HTTPS API base including /v1")
    parser.add_argument("--api-config", type=Path, help="Existing JSON credentials")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    endpoint, key = remote_connection(args.api_config, args.base_url)
    samples, exclusions = sample_rows()
    template = PROMPT.read_text(encoding="utf-8")
    args.output.mkdir(parents=True)
    write_json(args.output / "sampling.json",
               {"seed": SEED, "selected_rows": [s[0] for s in samples], "excluded": exclusions})
    print(f"Selected {[s[0] for s in samples]}, excluded {len(exclusions)} candidates.", flush=True)
    with ThreadPoolExecutor(max_workers=SAMPLE_COUNT) as executor:
        futures = [executor.submit(run_task, args.output, number, sample, template, endpoint, key, args.timeout)
                   for number, sample in enumerate(samples, 1)]
        results = [future.result() for future in futures]
    summarize(args.output, results, exclusions)
    print(f"Summary: {args.output / 'summary.json'}\nReport: {args.output / 'report.md'}", flush=True)
    return int(any(result["status"] in ("error", "api_error", "invalid_action") for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
