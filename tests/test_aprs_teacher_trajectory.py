"""Run the closed loop with python -m tests.test_aprs_teacher_trajectory."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq

from configs.paths import ROOT
from data_builder.teacher import accumulate, remote_connection
from data_builder.aprs_search import (
    DEFAULT_MODEL, HEIGHT, HFOV, MAX_MOVES, MEMORY_SIZE, PITCH_DELTAS, PROMPT, STOP_VISIBLE_FRACTION,
    VFOV, WIDTH, YAW_DELTAS, observation, request_once, run_search, write_json,
)
from memory.projection import perspective_to_erp
from data_builder.aprs_visibility import box_angles, box_mask, frustum_planes, visible_fraction
from tests.test_aprs_projection import DATASET


OUTPUT = ROOT / "outputs/tests/aprs_teacher_trajectory"
SAMPLE_SEED = 44
SAMPLE_QUOTAS = {"UNIQ": 2, "EGO": 1, "ALLO": 2, "MULTIHOP": 1}
SAMPLE_COUNT = sum(SAMPLE_QUOTAS.values())
# Zero-based rows from the preceding projection and teacher experiments.
PREVIOUS_TEST_ROWS = (15, 189, 1756, 2374, 3820, 3884, 4714, 4938, 5733, 5760, 6165, 6414, 6818, 7457)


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


def run_task(output, number, sample, template, endpoint, key, timeout, model):
    index, row, box, _ = sample
    directory = output / f"{number:02d}_{row['Category']}_{Path(row['image_path']).stem}"

    def request(session, folder, body):
        record, raw = request_once(session, endpoint, key, body, timeout)
        if raw is not None:
            (folder / "raw_response.txt").write_text(raw, encoding="utf-8")
        return record

    return run_search(directory, number, row, box, template, key, model, request,
                      dataset=DATASET, index=index, tag=f"[{number}/{SAMPLE_COUNT}]")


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
