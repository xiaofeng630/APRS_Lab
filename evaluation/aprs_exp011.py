"""Validate and reuse the Mac pilot, and write paired EXP008/EXP011 results."""

import csv
from io import StringIO
from math import comb
from pathlib import Path

from data_builder.hos_fov_pilot import file_hash
from tools.aprs_annotator.session import atomic_write, write_json
from tools.aprs_annotator.small_fov_session import read_json


PROTOCOL_KEYS = (
    "version", "seed", "test_sha256", "selection_sha256", "dataset", "scene_sha256", "camera",
    "egosphere_size", "max_steps", "generation", "system_prompt", "image_pixels",
    "action_step_deg", "visibility_threshold",
)
END_REASONS = ("model_stop", "step_limit", "invalid_action")
PAIR_METRICS = (
    "success", "detected", "decisions", "moves", "final_visible_fraction", "final_coverage",
    "spl_search", "inference_seconds", "invalid_actions",
)
PAIR_OUTCOMES = {
    (True, True): "both_success", (True, False): "exp008_only_success",
    (False, True): "exp011_only_success", (False, False): "both_failure",
}


def validate_sources(plan, pilot, baseline):
    sources = [directory / "manifest.json" for directory in (pilot, baseline)]
    trial, reference = map(read_json, sources)
    expected = {**plan, "tasks": plan["tasks"][:2], "fail_fast": True}
    if trial != expected:
        raise ValueError("EXP011 试测配置与正式评测不一致，无法复用两条结果")
    if (reference["selection"] != "benchmark" or reference["tasks"] != plan["tasks"]
            or any(reference[key] != plan[key] for key in PROTOCOL_KEYS)
            or reference["chat_template_sha256"] != plan["reference_chat_template_sha256"]):
        raise ValueError("EXP008 基线的任务顺序或评测协议与正式评测不一致")
    return {"pilot_manifest_sha256": file_hash(sources[0]), "baseline_manifest_sha256": file_hash(sources[1])}


def load_tracks(directory, model, tasks):
    tracks = {}
    for name, task in tasks.items():
        doc = read_json(directory / model / name / "trajectory.json")
        if doc["task_id"] != name or doc["task"] != task or doc["end_reason"] not in END_REASONS:
            raise ValueError(f"归档轨迹未完成或任务元数据不一致：{directory} / {name}")
        tracks[name] = doc
    return tracks


def reuse_pilot(output, source, tracks, scene_sha256):
    for name, doc in tracks.items():
        folder = Path("exp011") / name
        checkpoint = output / folder / "trajectory.json"
        if checkpoint.is_file() and read_json(checkpoint) != doc:
            raise ValueError(f"正式目录的轨迹与试测来源不一致：{name}")
        assets = [Path(doc["task"][key]) for key in ("review_image", "target_view")]
        for obs in doc["observations"]:
            for key in ("rgb", "egosphere"):
                path = Path(obs[key])
                if not path.is_relative_to(folder) or ".." in path.parts:
                    raise ValueError(f"试测观测路径不合法：{path}")
                assets.append(path)
        for path in assets:
            original, dest = source / path, output / path
            digest = file_hash(original)
            if path == assets[0] and digest != scene_sha256[path.name]:
                raise ValueError(f"试测全景指纹不匹配：{path}")
            if not dest.is_file() or file_hash(dest) != digest:
                dest.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(dest, original.read_bytes())
        if not checkpoint.is_file():
            write_json(checkpoint, doc)


def write_pairs(output, stem, exp008, exp011, summarize, fingerprints):
    if not exp008 or exp008.keys() != exp011.keys():
        raise ValueError("配对报告需要两组完整且相同的任务")
    counts = dict.fromkeys(PAIR_OUTCOMES.values(), 0)
    rows = []
    for name, baseline in exp008.items():
        candidate = exp011[name]
        if baseline["task"] != candidate["task"]:
            raise ValueError(f"配对轨迹的任务元数据不一致：{name}")
        outcome = PAIR_OUTCOMES[baseline["metrics"]["success"], candidate["metrics"]["success"]]
        counts[outcome] += 1
        row = {"task_id": name, "category": baseline["task"]["category"], "outcome": outcome}
        for label, doc in (("exp008", baseline), ("exp011", candidate)):
            row[f"{label}_end_reason"] = doc["end_reason"]
            row.update({f"{label}_{key}": doc["metrics"][key] for key in PAIR_METRICS})
        rows.append(row)
    original, candidate = [summarize(tracks, len(rows)) for tracks in (exp008, exp011)]
    discordant = counts["exp008_only_success"] + counts["exp011_only_success"]
    tail = min(counts["exp008_only_success"], counts["exp011_only_success"])
    report = {
        "paired_tasks": len(rows), "outcomes": counts, "exp008": original, "exp011": candidate,
        "delta_exp011_minus_exp008": {
            key: candidate[key] - value
            for key, value in original.items()
            if type(value) in (int, float) and type(candidate[key]) in (int, float)
        },
        "sr_search_mcnemar_exact_two_sided_p": min(
            1.0, 2 * sum(comb(discordant, k) for k in range(tail + 1)) / (2**discordant)),
        **fingerprints,
    }
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(output / f"{stem}.csv", stream.getvalue().encode("utf-8"))
    write_json(output / f"{stem}.json", report)
