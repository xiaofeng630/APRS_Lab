"""Offline comparison of the three frozen APRS SmallFOV Test200 runs."""

import csv
import hashlib
import json
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs/evaluation/aprs-test"
TRAIN = ROOT / "outputs/training"
OUT = ROOT / "reports/EXP008_EXP009_EXP011_stage"
PRIVATE = ROOT / "outputs/analysis/EXP008_EXP009_EXP011_stage"
SOURCES = {
    "EXP008": (EVAL / "EXP008_smallfov_test200", "exp008"),
    "EXP009": (EVAL / "EXP009_stage229_test200", "exp008"),
    "EXP011": (EVAL / "EXP011_cloud_test200_c8", "cloud"),
}
CATEGORIES = ("ALL", "EGO", "ALLO", "UNIQ", "MULTIHOP")
METRICS = (
    ("SR_search", "sr_search", "%"), ("AS_search", "as_search", "step"),
    ("SPL_search", "spl_search", "score"), ("TDR", "tdr", "%"),
    ("CR", "cr", "%"), ("Revisit Rate", "revisit_rate", "%"),
    ("Coverage Rate", "mean_final_coverage", "%"),
    ("Mean Visibility", "mean_final_visible_fraction", "%"),
    ("Mean Angular Error", "mean_final_angle_error_deg", "deg"),
    ("Invalid Action Rate", "invalid_action_rate", "%"),
)
PROTOCOL = (
    "version", "seed", "test_sha256", "selection_sha256", "dataset", "scene_sha256",
    "camera", "egosphere_size", "max_steps", "generation", "system_prompt", "image_pixels",
    "action_step_deg", "visibility_threshold",
)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oscillations(doc):
    poses = doc["observations"]
    def same(a, b):
        yaw = (a["yaw"] - b["yaw"] + 180) % 360 - 180
        return abs(yaw) < 1e-7 and abs(a["pitch"] - b["pitch"]) < 1e-7
    return sum(same(a, c) and not same(a, b) for a, b, c in zip(poses, poses[1:], poses[2:]))


def fmt(value, unit):
    if value is None:
        return "—"
    if unit == "%":
        return f"{value * 100:.2f}%"
    return f"{value:.2f}"


def exact_mcnemar(a_only, b_only):
    n = a_only + b_only
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2**n) if n else 1.0


def csv_file(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def svg_bars(path, title, subtitle, series, unit, maximum, percent=False):
    width, height = 1120, 420
    left, top, plot_w, plot_h = 100, 85, 930, 260
    colors = {"EXP008": "#31688e", "EXP009": "#35a883", "EXP011": "#d47b31"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{title}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="36" font-size="24" font-family="sans-serif" font-weight="bold">{title}</text>',
             f'<text x="{left}" y="58" font-size="13" font-family="sans-serif" fill="#555">{subtitle}</text>']
    for tick in range(6):
        val = maximum * tick / 5
        y = top + plot_h * (1 - tick / 5)
        label = f"{val * 100:.0f}" if percent else f"{val:.0f}"
        parts += [f'<line x1="{left}" x2="{left + plot_w}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>',
                  f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="12" font-family="sans-serif">{label}</text>']
    for index, (name, values) in enumerate(series.items()):
        center = left + plot_w * (index + .5) / len(series)
        for j, (model, value) in enumerate(values.items()):
            bw = 62
            x = center + (j - 1) * (bw + 8) - bw / 2
            bar_h = max(0, value / maximum * plot_h)
            parts.append(f'<rect x="{x:.1f}" y="{top + plot_h - bar_h:.1f}" width="{bw}" height="{bar_h:.1f}" fill="{colors[model]}"/>')
            parts.append(f'<text x="{x + bw/2:.1f}" y="{top + plot_h - bar_h - 7:.1f}" text-anchor="middle" font-size="12" font-family="sans-serif">{fmt(value, "%" if percent else "score")}</text>')
        parts.append(f'<text x="{center:.1f}" y="{top + plot_h + 24}" text-anchor="middle" font-size="14" font-family="sans-serif">{name}</text>')
    for j, model in enumerate(colors):
        x = left + j * 130
        parts += [f'<rect x="{x}" y="390" width="15" height="15" fill="{colors[model]}"/>',
                  f'<text x="{x + 22}" y="402" font-size="13" font-family="sans-serif">{model}</text>']
    parts += [f'<text transform="translate(25 {top + plot_h/2}) rotate(-90)" text-anchor="middle" font-size="13" font-family="sans-serif">{unit}</text>',
              '</svg>']
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    plans = {k: read(p / "manifest.json") for k, (p, _) in SOURCES.items()}
    summaries = {k: read(p / "summary.json") for k, (p, _) in SOURCES.items()}
    reference = plans["EXP008"]
    assert len(reference["tasks"]) == len(set(reference["tasks"])) == 200
    for model, plan in plans.items():
        assert plan["tasks"] == reference["tasks"]
        assert all(plan[key] == reference[key] for key in PROTOCOL), (model, "protocol mismatch")
        assert summaries[model]["complete"] and not summaries[model]["failed_tasks"]
        assert len(summaries[model]["results"]) == 200
    tracks = {}
    for model, (directory, folder) in SOURCES.items():
        tracks[model] = {task: read(directory / folder / task / "trajectory.json") for task in reference["tasks"]}
        assert all(doc["task_id"] == task and doc["metrics"]["success"] == summaries[model]["results"][task]["success"]
                   for task, doc in tracks[model].items())
    for task in reference["tasks"]:
        assert tracks["EXP008"][task]["task"] == tracks["EXP009"][task]["task"] == tracks["EXP011"][task]["task"]
    registry = read(EVAL / "EXP009_stage229_model/registration.json")
    fixed = read(TRAIN / "EXP009_fixed_rollout_train300/summary.json")
    assert registry["checkpoint"] == str(TRAIN / "EXP009_fixed_rollout_train300/checkpoint-00000229-group-000230")
    assert not registry["training_completed"] and registry["optimizer_steps"] == fixed["optimizer_steps"] == 229
    assert registry["adapter_sha256"] == plans["EXP009"]["adapter_sha256"]
    assert sha(Path(registry["adapter_path"]) / "adapter_model.safetensors") == registry["adapter_sha256"]
    for model, name in (("EXP008", "EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64"),
                        ("EXP011", "EXP011_qwen3vl4b_aprs_small_fov_v2_lora_r64")):
        path = TRAIN / name / "final_adapter/adapter_model.safetensors"
        if model == "EXP008":
            assert sha(path) == plans[model]["adapter_sha256"]
        assert read(TRAIN / name / "adapter_verification.json")["status"] == "passed"
    for model in ("EXP008", "EXP011"):
        info = read(TRAIN / f"{model}_qwen3vl4b_aprs_small_fov_v{'1' if model == 'EXP008' else '2'}_lora_r64/metadata.json")
        assert info["status"] == "completed"
    rows = []
    for cat in CATEGORIES:
        for metric, key, unit in METRICS:
            row = {"category": cat, "metric": metric, "unit": unit}
            for model in SOURCES:
                source = next(iter(summaries[model]["summaries"].values())) if cat == "ALL" else summaries[model]["by_category"][cat]
                row[model] = source[key]
            rows.append(row)
    csv_file(OUT / "metrics.csv", rows, ("category", "metric", "unit", *SOURCES))
    paired, counts = [], []
    for task in reference["tasks"]:
        row = {"task_id": task, "category": tracks["EXP008"][task]["task"]["category"]}
        for model in SOURCES:
            doc = tracks[model][task]
            m = doc["metrics"]
            row.update({f"{model}_{key}": m[key] for key in ("success", "detected", "decisions", "moves", "revisits", "spl_search", "final_angle_error_deg", "final_visible_fraction", "final_coverage", "wrong_stop")})
            row[f"{model}_end_reason"] = doc["end_reason"]
            row[f"{model}_oscillations"] = oscillations(doc)
        paired.append(row)
    csv_file(PRIVATE / "paired_tasks.csv", paired, paired[0].keys())
    for a, b in combinations(SOURCES, 2):
        for cat in CATEGORIES:
            group = [row for row in paired if cat == "ALL" or row["category"] == cat]
            both = sum(row[f"{a}_success"] and row[f"{b}_success"] for row in group)
            only_a = sum(row[f"{a}_success"] and not row[f"{b}_success"] for row in group)
            only_b = sum(not row[f"{a}_success"] and row[f"{b}_success"] for row in group)
            neither = len(group) - both - only_a - only_b
            counts.append({"category": cat, "baseline": a, "candidate": b, "n": len(group),
                           "both_success": both, "baseline_only": only_a, "candidate_only": only_b,
                           "both_failure": neither, "net_success_gain": only_b - only_a,
                           "mcnemar_exact_p": exact_mcnemar(only_a, only_b)})
    csv_file(OUT / "paired_counts.csv", counts, counts[0].keys())
    behavior = []
    for model in SOURCES:
        group = tracks[model].values()
        moves = sum(doc["metrics"]["moves"] for doc in group)
        opportunities = sum(max(0, doc["metrics"]["moves"] - 1) for doc in group)
        oscillation_count = sum(oscillations(doc) for doc in group)
        wrong = sum(doc["metrics"]["wrong_stop"] for doc in group)
        stops = sum(doc["end_reason"] == "model_stop" for doc in group)
        behavior.append({"model": model, "tasks": 200, "moves": moves,
                         "oscillations": oscillation_count,
                         "oscillation_opportunities": opportunities,
                         "oscillation_rate": oscillation_count / opportunities,
                         "wrong_stops": wrong, "wrong_stop_task_rate": wrong / 200,
                         "wrong_stop_given_stop": wrong / stops,
                         "mean_decisions": mean(doc["metrics"]["decisions"] for doc in group),
                         "mean_initial_angle_deg": mean(doc["observations"][0]["target_angle_error_deg"] for doc in group),
                         "mean_final_angle_deg": mean(doc["metrics"]["final_angle_error_deg"] for doc in group)})
    csv_file(OUT / "behavior.csv", behavior, behavior[0].keys())
    overall = {model: next(iter(summaries[model]["summaries"].values())) for model in SOURCES}
    svg_bars(OUT / "success_detection.svg", "搜索成功与目标发现", "固定 SmallFOV Test200；SR 需主动 STOP 且可见率≥80%", {
        "SR_search": {m: overall[m]["sr_search"] for m in SOURCES},
        "TDR": {m: overall[m]["tdr"] for m in SOURCES}}, "任务比例 (%)", .6, True)
    svg_bars(OUT / "search_behavior.svg", "重复探索与错误停止", "固定 SmallFOV Test200；振荡率分母为可形成 A→B→A 的 MOVE 对", {
        "Revisit": {m: overall[m]["revisit_rate"] for m in SOURCES},
        "Oscillation": {m: next(x["oscillation_rate"] for x in behavior if x["model"] == m) for m in SOURCES},
        "Wrong STOP": {m: next(x["wrong_stop_task_rate"] for x in behavior if x["model"] == m) for m in SOURCES}}, "比例 (%)", .6, True)
    svg_bars(OUT / "category_success.svg", "按任务类别的搜索成功率", "固定 SmallFOV Test200；EGO 17 / ALLO 101 / UNIQ 67 / MULTIHOP 15", {
        cat: {m: summaries[m]["by_category"][cat]["sr_search"] for m in SOURCES} for cat in CATEGORIES[1:]}, "SR_search (%)", .8, True)
    write_report(OUT / "REPORT.md", rows, counts, behavior, overall, plans, registry, fixed)
    print(f"Wrote {OUT} and private {PRIVATE / 'paired_tasks.csv'}; verified 200 paired tasks and local Adapter records")


def write_report(path, rows, counts, behavior, overall, plans, registry, fixed):
    sft = {}
    for model, version in (("EXP008", "v1"), ("EXP011", "v2")):
        dirname = f"{model}_qwen3vl4b_aprs_small_fov_{version}_lora_r64"
        base = TRAIN / dirname
        meta = read(base / "metadata.json")
        dataset = read(Path(f"/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_{version}/metadata.json"))
        manifest = read(base / "dataset_manifest.json")
        assert manifest["splits"]["train"]["samples"] == dataset["samples"]
        assert len(manifest["splits"]["train"]["scene_ids"]) == dataset["panorama_scenes"]
        sft[model] = (meta, dataset, base)
    a_scenes = set(read(sft["EXP008"][2] / "dataset_manifest.json")["splits"]["train"]["scene_ids"])
    b_scenes = set(read(sft["EXP011"][2] / "dataset_manifest.json")["splits"]["train"]["scene_ids"])
    assert a_scenes <= b_scenes
    assert sft["EXP008"][0]["base_model"]["sha256"] == sft["EXP011"][0]["base_model"]["sha256"]
    metrics = [read(p) for p in sorted((TRAIN / "EXP009_fixed_rollout_train300/metrics").glob("group-*.json"))]
    assert sum(x["status"] == "updated" for x in metrics) == 229
    peak = max(v["peak_reserved_bytes"] for x in metrics for v in x.get("phases", {}).values()
               if "peak_reserved_bytes" in v)
    def b(model):
        return next(x for x in behavior if x["model"] == model)
    def pair(a, c, cat="ALL"):
        return next(x for x in counts if x["baseline"] == a and x["candidate"] == c and x["category"] == cat)
    lines = [
        "# APRS SmallFOV 三次核心实验阶段性报告",
        "",
        "**口径：**固定 200 条官方 Test SmallFOV 可达任务，离线读取既有评测轨迹；统计日期 2026-12-14。EXP009 是第 229 次更新后提前停止的阶段性模型，**训练未完成**。",
        "",
        "## 组会摘要",
        "",
        f"- SR_search：EXP008 {fmt(overall['EXP008']['sr_search'], '%')}，EXP009 {fmt(overall['EXP009']['sr_search'], '%')}，EXP011 {fmt(overall['EXP011']['sr_search'], '%')}。EXP009 较 EXP008 +4.0 个百分点；EXP011 较 EXP008 +14.0 个百分点。",
        f"- TDR：{fmt(overall['EXP008']['tdr'], '%')} → {fmt(overall['EXP009']['tdr'], '%')} → {fmt(overall['EXP011']['tdr'], '%')}；EXP011 同时将重访率从 {fmt(overall['EXP008']['revisit_rate'], '%')} 降至 {fmt(overall['EXP011']['revisit_rate'], '%')}。",
        f"- 配对转化：GRPO 对 EXP008 净增 {pair('EXP008','EXP009')['net_success_gain']} 条成功；V2 SFT 对 EXP008 净增 {pair('EXP008','EXP011')['net_success_gain']} 条。EXP011 的推理后端与本地两组不同，不能将差额全归因于数据量。",
        "",
        "![搜索成功与目标发现](success_detection.svg)",
        "![按类别的搜索成功率](category_success.svg)",
        "![重复探索与错误停止](search_behavior.svg)",
        "",
        "## 实验身份、训练规模与资源",
        "",
        "| 实验 | 初始化与方法 | 有效训练数据 | 训练设置 | 记录耗时 | GPU 与峰值预留显存 |",
        "|---|---|---|---|---:|---|",
    ]
    for model in ("EXP008", "EXP011"):
        meta, dataset, _ = sft[model]
        attempt = meta["attempts"][0]
        method = "同一 Qwen3-VL-4B 基座独立 SFT" if model == "EXP008" else "同一基座独立 V2 SFT（非 EXP008 续训）"
        lines.append(f"| {model} | {method}，BF16 LoRA Rank 64 | {dataset['trajectories']} 条轨迹；{dataset['samples']} 单步；{dataset['panorama_scenes']} 场景 | 3 epoch；LR 1e-4；batch 1×累积 8；AdamW；cosine；LoRA dropout .05 | {attempt['wall_seconds']/60:.1f} min | {attempt['gpu']['name']}；{attempt['peak_reserved_bytes']/2**30:.2f} GiB |")
    lines += [
        f"| EXP009 | EXP008 Adapter 续训；固定 Rollout 离线 GRPO | 已生成 300 组×8=2,400 条；25,607 决策；实际消费 230 组，229 次更新，1 组零方差跳过 | LR 1e-6；clip .2；KL β .01；温度 .8；AdamW；BF16 基座/FP32 Rank 64 LoRA | {fixed['seconds']/3600:.2f} h（包含停止组） | 本地 16 GB GPU；训练日志峰值 {peak/2**30:.2f} GiB |",
        "",
        "V1 原计划约 100 组，但冻结有效量是 **91/490**；V2 原计划约 200 组，冻结有效量是 **170/922**。V2 比 V1 增加 79 条轨迹、432 个单步样本、78 个场景；V1 的 90 个训练场景都包含在 V2 的 168 个场景中。两次 SFT 使用同一基座文件指纹、同一图像预算（65,536–737,280 像素）、2048 token 截断、相同 Rank/目标层/学习率与 3 epoch，配置中的本地/云端路径不同。SFT 训练可学习参数均为 132,120,576。",
        "",
        "EXP009 的旧策略与参考策略固定为原始 EXP008；训练在处理第 231 组时因 backend mismatch 保护停止。`checkpoint-00000229-group-000230` 的 504 个 FP32 LoRA 张量、AdamW 步数和 CPU 回载已由注册记录验证；本报告再次核对了 Adapter 文件 SHA-256 与评测清单。EXP009 首次生成的 2,400 条原始 Rollout 图像/轨迹已按清理要求删除，奖励记录、清单、训练日志与 Checkpoint 保留。Rollout 生成阶段单独耗时/峰值显存缺乏可核验的完整记录，表中的 EXP009 时间与显存仅指固定轨迹训练。",
        "",
        "| 模型 | Adapter SHA-256（前 16 位） | 评测权重证据 |",
        "|---|---|---|",
        f"| EXP008 | {plans['EXP008']['adapter_sha256'][:16]} | 本地 Adapter 文件哈希与评测清单一致 |",
        f"| EXP009 | {plans['EXP009']['adapter_sha256'][:16]} | 第 229 步 Checkpoint 文件、注册记录、评测清单三者一致；training_completed=false |",
        f"| EXP011 | {sha(sft['EXP011'][2] / 'final_adapter/adapter_model.safetensors')[:16]} | 本地训练产物可回载；云评测仅记录 served_model=EXP011，未记录服务器所加载 Adapter 哈希 |",
        "",
        "## 统一搜索指标",
        "",
        "表中百分比的分母按既有评测 `summary.json` 口径；AS_search 是**成功轨迹**的平均决策数，越低越好；SPL_search 越高越好。Coverage Rate 是最终已观察全景面积占比，并非目标框可见率。Revisit Rate 是 MOVE 中重访既有姿态的比例；Invalid Action Rate 是决策中的无效动作比例。",
        "",
        "| 类别 | 样本数 | 指标 | EXP008 | EXP009 | EXP011 |",
        "|---|---:|---|---:|---:|---:|",
    ]
    sizes = {cat: pair("EXP008", "EXP009", cat)["n"] for cat in CATEGORIES}
    for row in rows:
        lines.append(f"| {row['category']} | {sizes[row['category']]} | {row['metric']} | " + " | ".join(fmt(row[m], row["unit"]) for m in SOURCES) + " |")
    lines += ["", "机器可读数值见 `metrics.csv`；上表只做展示性四舍五入。", "", "## 逐任务配对转化", "",
              "三个结果均完成 200/200、无评测失败，任务顺序、官方任务元数据和共同协议字段逐项一致。每个模型每条任务的原始结果与 `summary.json` 也已核对。配对 CSV 包含逐任务成功/发现/步数/重访/振荡/STOP 等字段，仅保存在本地 `outputs/analysis/EXP008_EXP009_EXP011_stage/paired_tasks.csv`。",
              "", "| 类别 | 比较 | 双方成功 | 仅基线成功 | 仅候选成功 | 双方失败 | 净增成功 | McNemar 精确双侧 p |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in counts:
        lines.append(f"| {row['category']} (n={row['n']}) | {row['candidate']} vs {row['baseline']} | {row['both_success']} | {row['baseline_only']} | {row['candidate_only']} | {row['both_failure']} | {row['net_success_gain']:+d} | {row['mcnemar_exact_p']:.4f} |")
    lines += [
        "",
        "McNemar 检验只使用配对成功/失败的非一致任务；类别小样本的 p 值只作描述，不作多重比较校正。",
        "",
        "## 搜索行为与可能机制",
        "",
        "| 模型 | 平均决策步数 | 初始→最终平均角误差 | 重访率 | 往返振荡数 / 机会数（率） | 错误 STOP / 全任务 | 错误 STOP / STOP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in SOURCES:
        x = b(model)
        lines.append(f"| {model} | {x['mean_decisions']:.2f} | {x['mean_initial_angle_deg']:.2f}° → {x['mean_final_angle_deg']:.2f}° | {fmt(overall[model]['revisit_rate'], '%')} | {x['oscillations']} / {x['oscillation_opportunities']} ({fmt(x['oscillation_rate'], '%')}) | {x['wrong_stops']} / 200 ({fmt(x['wrong_stop_task_rate'], '%')}) | {fmt(x['wrong_stop_given_stop'], '%')} |")
    lines += [
        "",
        f"**增加 SFT 数据（EXP011 对 EXP008）。** SR_search +{(overall['EXP011']['sr_search']-overall['EXP008']['sr_search'])*100:.1f} 个百分点，TDR +{(overall['EXP011']['tdr']-overall['EXP008']['tdr'])*100:.1f} 个百分点，SPL_search +{overall['EXP011']['spl_search']-overall['EXP008']['spl_search']:.3f}；成功任务的 AS_search 从 {overall['EXP008']['as_search']:.2f} 降至 {overall['EXP011']['as_search']:.2f}，全任务平均决策从 {b('EXP008')['mean_decisions']:.2f} 降至 {b('EXP011')['mean_decisions']:.2f}。重访与往返振荡下降，最终角误差下降 {overall['EXP008']['mean_final_angle_error_deg']-overall['EXP011']['mean_final_angle_error_deg']:.2f}°，与更好的方向判断相容。CR 上升，错误 STOP 总数也从 {b('EXP008')['wrong_stops']} 升至 {b('EXP011')['wrong_stops']}；更频繁停止同时伴随更多成功与误停。Coverage Rate 下降，表明最终覆盖全景面积更小，不能单独证明聚焦效率提高。",
        "",
        f"**固定轨迹 GRPO（EXP009 对 EXP008）。** SR_search +{(overall['EXP009']['sr_search']-overall['EXP008']['sr_search'])*100:.1f} 个百分点，TDR +{(overall['EXP009']['tdr']-overall['EXP008']['tdr'])*100:.1f} 个百分点，SPL_search +{overall['EXP009']['spl_search']-overall['EXP008']['spl_search']:.3f}。全任务平均决策略降，但成功任务 AS_search 从 {overall['EXP008']['as_search']:.2f} 升至 {overall['EXP009']['as_search']:.2f}，不能说成功搜索更快。重访率变化很小，往返振荡按表中口径核对；错误 STOP 总数 {b('EXP008')['wrong_stops']}→{b('EXP009')['wrong_stops']}，未见总量改善。最终角误差下降 {overall['EXP008']['mean_final_angle_error_deg']-overall['EXP009']['mean_final_angle_error_deg']:.2f}°，与目标发现增加一致，但个别轨迹可能仍反复移动。",
        "",
        "往返振荡定义为三次连续观测姿态 A→B→A（yaw 环绕等价，pitch 精确到 1e-7°）；机会数为各轨迹 `max(MOVE 数−1, 0)` 之和。错误 STOP 是主动 STOP 但目标框可见率不足 80%。发现 TDR 允许任一观察位姿达标，因此 TDR 高于 SR_search 时，可能是看见后继续移动、未 STOP 或错过目标。",
        "",
        "## 评测一致性与局限",
        "",
        "- 三组均为官方 Test 同一固定 200 条；HFOV 52.76°、VFOV 31.18°、RGB 1920×1080、编号 EgoSphere 1920×960、15° 动作、最多 20 决策、贪心温度 0、top-p 1、每次最多 64 输出 token、可见率阈值 80%。测试全景与训练场景已按既有实验清单隔离；本报告仅核对清单与轨迹，不重新计算全景图哈希。",
        "- EXP008 和 EXP009 本地使用同一 `vLLM` 服务协议、BF16 基座+独立 LoRA、并发 2；Adapter 路径和 SHA-256 不同。EXP009 的评测存储目录沿用 `exp008/` 内部命名，但权重清单与注册明确指向 EXP009 第 229 步。",
        "- EXP011 使用远端 OpenAI 兼容服务、`served_model=EXP011`、并发 8；客户端共用双图模板与图像预算，远端精确加载的 Adapter 文件哈希、推理引擎版本及服务器侧图像预处理未记录。EXP011 与本地两组的数值差异同时受 SFT 数据与部署环境影响，不能视为纯训练因果效应；延迟也不宜直接横比。",
        "- 比较只覆盖搜索阶段。官方 Seek to Segment 的分割 SR/AS/SPL 和 mIoU 在现有结果中为空；本报告的 SR_search/AS_search/SPL_search 是项目搜索定义，不可当作论文官方全任务指标。类别样本 EGO 17、ALLO 101、UNIQ 67、MULTIHOP 15，尤其 MULTIHOP 波动较大。",
        "- EXP009 只训练至 229/300 组的阶段 Checkpoint；是固定 Rollout 的离线更新，并非完整在线 GRPO。第 231 组因后端概率不匹配保护停止，不能外推完整 300 组或继续训练后的结果。",
        "",
        "## 原始证据与文件",
        "",
        "- 评测原始 `manifest.json`、`summary.json`、每任务 `trajectory.json`：`outputs/evaluation/aprs-test/EXP008_smallfov_test200/`、`EXP009_stage229_test200/`、`EXP011_cloud_test200_c8/`。",
        "- SFT 配置、数据清单、训练日志/资源、Adapter：`outputs/training/EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64/`、`EXP011_qwen3vl4b_aprs_small_fov_v2_lora_r64/`；冻结数据元数据：`/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v1/metadata.json` 与 V2 对应文件。",
        "- GRPO 训练计划、逐组日志、汇总、Checkpoint：`outputs/training/EXP009_fixed_rollout_train300/`；第 229 步注册：`outputs/evaluation/aprs-test/EXP009_stage229_model/registration.json`。",
        "- 本报告生成器：`tools/report_aprs_core_stage.py`；公开汇总 `metrics.csv`、`paired_counts.csv`、`behavior.csv`；逐任务配对文件保留本地，不上传 Git。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
