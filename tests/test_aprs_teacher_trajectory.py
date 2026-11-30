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

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from camera.hikvision import Observation, pan_delta
from configs.paths import ROOT
from data_builder.teacher import FIXED_CAMERA, accumulate, call_teacher, remote_connection
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective, perspective_to_erp
from models.actions import parse_action
from models.client import _image_part, _redact, _session
from tests.aprs_visibility import EPS, box_angles, box_mask, frame_margin, frustum_planes, visible_fraction
from tests.test_aprs_projection import DATASET


DEFAULT_MODEL = "qwen3.8-max-0902"
OUTPUT = ROOT / "outputs/tests/aprs_teacher_trajectory"
PROMPT = Path(__file__).with_name("aprs_teacher_step_prompt.txt")
SAMPLE_SEED = 44
SAMPLE_QUOTAS = {"UNIQ": 2, "EGO": 1, "ALLO": 2, "MULTIHOP": 1}
SAMPLE_COUNT = sum(SAMPLE_QUOTAS.values())
# Zero-based rows from the preceding projection and teacher experiments.
PREVIOUS_TEST_ROWS = (15, 189, 1756, 2374, 3820, 3884, 4714, 4938, 5733, 5760, 6165, 6414, 6818, 7457)
MAX_MOVES = 6
STOP_VISIBLE_FRACTION = 0.8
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


def sample_rows():
    rows = pq.read_table(DATASET / "data/train.parquet").to_pylist()
    order = list(range(len(rows)))
    random.Random(SAMPLE_SEED).shuffle(order)
    remaining = SAMPLE_QUOTAS.copy()
    used = {rows[index]["Filename"] for index in PREVIOUS_TEST_ROWS}
    rejected = Counter()
    blank = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    selected = []
    for index in order:
        row = rows[index]
        category = row["Category"]
        if not remaining.get(category):
            continue
        if row["Filename"] in used:
            rejected["used_panorama"] += 1
            continue
        path = row["image_path"]
        keys = ("Pt_Theta", "Pt_Phi", "Box_X", "Box_Y", "Box_W", "Box_H")
        if (not path or not (row["Description"] or "").strip() or not (DATASET / path).is_file()
                or any(row[key] is None or not math.isfinite(row[key]) for key in keys)
                or abs(row["Pt_Theta"]) > 180 or abs(row["Pt_Phi"]) > 90):
            rejected["invalid_annotation"] += 1
            continue
        try:
            box = box_angles(row)
        except ValueError:
            rejected["invalid_annotation"] += 1
            continue
        yaw, pitch = row["Pt_Theta"], row["Pt_Phi"]
        # In the initial-centered EgoSphere the opening view is centered at ERP pan 180°.
        _, current = perspective_to_erp(observation(blank, 180, pitch, 1), *MEMORY_SIZE)
        target = box_mask(box, math.radians(yaw), *MEMORY_SIZE)
        planes = frustum_planes(math.radians(yaw), math.radians(pitch), HFOV, VFOV)
        initial = visible_fraction(box, target, current, planes)
        if initial >= STOP_VISIBLE_FRACTION:
            rejected["initial_visibility_at_threshold"] += 1
            continue
        selected.append((index, row, box, initial))
        used.add(row["Filename"])
        remaining[category] -= 1
        if len(selected) == SAMPLE_COUNT:
            return selected, rejected
    raise ValueError(f"Could not fill sample quotas {remaining}; rejected {dict(rejected)}")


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


def run_task(output, number, sample, template, endpoint, key, timeout, model):
    index, row, box, _ = sample
    source = DATASET / row["image_path"]
    directory = output / f"{number:02d}_{row['Category']}_{source.stem}"
    directory.mkdir()
    tag = f"[{number}/{SAMPLE_COUNT}]"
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
                folder.mkdir()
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
                    api = {"model": model, "requested": True, "usage": None, "elapsed_seconds": None}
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


def summarize(output, results, model):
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
            "memory_coverage_by_step": [frame["memory_coverage"] for frame in frames],
            "coverage_metrics_by_step": [
                {key: frame[key] for key in ("step", "memory_coverage_before", "memory_coverage",
                                             "new_panorama_coverage", "previous_view_overlap",
                                             "historical_view_overlap", "new_view_fraction")}
                for frame in frames
            ],
            "final_memory_coverage": frames[-1]["memory_coverage"] if frames else None,
            "stop_yaw_pitch_deg": [frames[-1]["yaw_deg"], frames[-1]["pitch_deg"]]
            if result["status"] == "stopped" else None,
            "revisits": sum(frame["revisit"] for frame in frames),
            "immediate_backtracks": sum(frame["immediate_backtrack"] for frame in frames),
            "api_seconds": elapsed, "usage": task_usage,
        })
    successes = sum(r["status"] == "stopped" for r in rows)
    final_coverages = [r["final_memory_coverage"] for r in rows if r["final_memory_coverage"] is not None]
    moves = sum(r["moves"] for r in rows)
    summary = {"model": model, "selected_rows": [r["parquet_row_index"] for r in rows],
               "sampling_seed": SAMPLE_SEED, "max_moves": MAX_MOVES,
               "stop_visible_fraction": STOP_VISIBLE_FRACTION, "pending_manual_review": successes,
               "egosphere": {"width": MEMORY_SIZE[0], "height": MEMORY_SIZE[1]},
               "action_space": {"delta_theta": YAW_DELTAS, "delta_phi": PITCH_DELTAS},
               "camera": {"hfov_deg": HFOV, "vfov_deg": VFOV, "width": WIDTH, "height": HEIGHT},
               "successes": successes, "success_rate": successes / len(rows),
               "moves": moves, "mean_search_steps": moves / len(rows), "revisits": sum(r["revisits"] for r in rows),
               "immediate_backtracks": sum(r["immediate_backtracks"] for r in rows),
               "mean_final_memory_coverage": sum(final_coverages) / len(final_coverages) if final_coverages else None,
               "api_seconds": round(api_seconds, 3), "usage": usage, "tasks": rows}
    write_json(output / "summary.json", summary)
    lines = [
        "# APRS 教师闭环搜索实验 · 离散动作", "",
        f"种子 {SAMPLE_SEED} 抽取标注行号 {summary['selected_rows']}，模型 `{model}`，每条最多 {MAX_MOVES} 次 MOVE。"
        " [抽样记录](sampling.json)",
        f"相机 HFOV/VFOV {HFOV:g}° / {VFOV:g}°，离散偏移 yaw {YAW_DELTAS}，pitch {PITCH_DELTAS}。"
        " [Seek to Segment §3.2、§5.1](https://arxiv.org/html/2607.02497v1)", "",
        f"教师输入为 {WIDTH}×{HEIGHT} 当前 RGB 和 {MEMORY_SIZE[0]}×{MEMORY_SIZE[1]} EgoSphere。"
        "EgoSphere 的 RGB 记忆和覆盖 Mask 直接在该尺寸上反投影。", "",
        f"搜索达标率 {successes}/{len(rows)}（{summary['success_rate']:.1%}），达标轨迹待人工审核。"
        f"平均搜索步数 {summary['mean_search_steps']:.2f}（按全部任务已执行 MOVE 计），"
        f"共执行 {moves} 次移动，重复视角 {summary['revisits']} 次，"
        f"即时往返 {summary['immediate_backtracks']} 次。",
        f"共 {usage['requests']} 次请求，累计 API 耗时 {summary['api_seconds']:.3f} 秒。"
        f"接口 token 统计 {dict(usage)}。", "",
        f"STOP 依据当前 ERP 视野 Mask 下原始目标框可见比例达到 {STOP_VISIBLE_FRACTION:.0%}。"
        "连续视锥完整包含仅用于留档和人工审核。"
        "重复视角按 yaw 和 pitch 分别在 5° 内统计。"
        "教师图像输入仅含当前 RGB 和截至当前观测的 EgoSphere。", "",
        "每帧覆盖率按 EgoSphere ERP 像素计。累计覆盖包含当前帧，新增覆盖以全景像素为分母。"
        "两种重叠率与视野新增比例以当前视野像素为分母，首帧没有上一视野。", "",
    ]
    for r, result in zip(rows, results, strict=True):
        fractions = " → ".join(f"{value:.1%}" + ("（完整）" if full else "（未完整）" if value >= .9995 else "")
                               for value, full in zip(r["box_visible_fractions"], r["box_fully_visible_by_step"]))
        coverage = " → ".join(f"{value:.2%}" for value in r["memory_coverage_by_step"])
        lines.extend([
            f"## {r['task']:02d} · {r['category']} · 第 {r['parquet_row_index']} 行 · {r['instruction']}", "",
            f"- 状态 `{r['status']}`，执行移动 {r['moves']} 次，"
            f"STOP 的 yaw/pitch {r['stop_yaw_pitch_deg']}。"
            + (" 待人工审核。" if r["review_status"] else ""),
            f"- 按步可见比例 {fractions or '无'}。重复视角 {r['revisits']} 次，"
            f"即时往返 {r['immediate_backtracks']} 次。",
            f"- EgoSphere 按步累计覆盖率 {coverage or '无'}。",
            f"- 请求 {r['usage']['requests']} 次，累计耗时 {r['api_seconds']:.3f} 秒，"
            f"接口 token 统计 {dict(r['usage'])}。",
            f"- [轨迹和逐步状态]({r['directory']}/trajectory.json)", "",
        ])
        if r["error"]:
            lines.extend([f"错误 `{r['error']}`", ""])
        incoming = None
        for frame in result["steps"]:
            move = (f"MOVE yaw {incoming['delta_theta']:+g}° / pitch {incoming['delta_phi']:+g}°"
                    if incoming else "初始视角")
            stop = "，自动 STOP" if frame["visibility_threshold_met"] else ""
            lines.append(
                f"- 第 {frame['step']} 帧 · {move} · 朝向 {frame['yaw_deg']:+.2f}° / {frame['pitch_deg']:+.2f}°，"
                f"目标可见 {frame['box_visible_fraction']:.2%}，累计覆盖 "
                f"{frame['memory_coverage_before']:.2%} → {frame['memory_coverage']:.2%}，"
                f"新增 {frame['new_panorama_coverage']:.2%}，历史重叠 {frame['historical_view_overlap']:.2%}{stop}。"
            )
            incoming = frame["action"]
        lines.append("")
        for label, key in (
            ("全景新增覆盖", "new_panorama_coverage"),
            ("与上一视野重叠", "previous_view_overlap"),
            ("与全部历史重叠", "historical_view_overlap"),
            ("视野内未观测部分", "new_view_fraction"),
        ):
            values = [frame[key] for frame in r["coverage_metrics_by_step"]]
            sequence = " → ".join(f"{value:.2%}" if value is not None else "—" for value in values)
            lines.append(f"- {label} {sequence or '无'}。")
        lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="HTTPS API base including /v1")
    parser.add_argument("--api-config", type=Path, help="Existing JSON credentials")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Exact teacher model ID")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    model = args.model.strip()
    if not model:
        parser.error("--model must be nonempty")
    endpoint, key = remote_connection(args.api_config, args.base_url)
    samples, rejected = sample_rows()
    template = PROMPT.read_text(encoding="utf-8")
    args.output.mkdir(parents=True)
    selected = [sample[0] for sample in samples]
    write_json(args.output / "sampling.json",
               {"seed": SAMPLE_SEED, "selected_rows": selected, "category_quotas": SAMPLE_QUOTAS,
                "previous_test_rows": PREVIOUS_TEST_ROWS, "excluded_counts": rejected,
                "stop_visible_fraction": STOP_VISIBLE_FRACTION,
                "samples": [{"parquet_row_index": index, "category": row["Category"],
                             "initial_box_visible_fraction": initial} for index, row, _, initial in samples]})
    print(f"Selected {selected}, teacher {model}, EgoSphere {MEMORY_SIZE[0]}×{MEMORY_SIZE[1]}.", flush=True)
    with ThreadPoolExecutor(max_workers=SAMPLE_COUNT) as executor:
        futures = [executor.submit(run_task, args.output, number, sample, template, endpoint, key, args.timeout, model)
                   for number, sample in enumerate(samples, 1)]
        results = [future.result() for future in futures]
    summarize(args.output, results, model)
    print(f"Summary: {args.output / 'summary.json'}\nReport: {args.output / 'report.md'}", flush=True)
    return int(any(result["status"] in ("error", "api_error", "invalid_action") for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
