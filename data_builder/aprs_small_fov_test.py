"""Build a model-independent APRS small-FOV Test dataset from the official Test split."""

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from configs.paths import ROOT
from data_builder.aprs_small_fov_geometry import (
    SAMPLES,
    BoxRays,
    continuous_fit,
    continuous_pitch_sweep,
    grid_maximum,
)
from tools.aprs_annotator.geometry import box_visibility
from tools.aprs_annotator.session import write_json
from tools.aprs_annotator.small_fov_catalog import CAMERA, DATASET, STEP, STOP_THRESHOLD

OUTPUT = DATASET.with_name("APRS_Test_SmallFOV")
PREVIOUS = ROOT / "outputs/evaluation/aprs-test/plan/official-test.json"
CATEGORIES = ("EGO", "ALLO", "UNIQ", "MULTIHOP")
REASONS = {
    "invalid_annotation": "官方任务缺失有效姿态、目标框或全景",
    "grid_limited": "存在连续 80% 取景姿态，官方起点的 15° 格点均不达标",
    "box_too_large": "目标框的范围与几何使连续相机姿态也无法达到 80%",
    "continuous_unresolved": "格点均不达标，连续姿态的可达性在搜索预算内未证实",
}


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def finite_pose(row, keys):
    return all(isinstance(row[key], (int, float)) and abs(row[key]) <= maximum
               for key, maximum in zip(keys, (180, 90), strict=True))


def evaluate(job):
    index, row, old, error = job
    task = {
        "id": f"test-{index:06d}", "official_row_index": index,
        "official": {key: None if isinstance(value, float) and not math.isfinite(value) else value
                     for key, value in row.items()},
        "retained": False, "best_pose_deg": None, "max_visible_fraction": None,
        "exclusion_reason": None, "continuous_check": None,
    }
    try:
        if error:
            raise ValueError(error)
        if not finite_pose(row, ("Pt_Theta", "Pt_Phi")):
            raise ValueError("官方初始 yaw/pitch 缺失或无效")
        if not finite_pose(row, ("Box_Theta", "Box_Phi")):
            raise ValueError("官方目标 yaw/pitch 缺失或无效")
        if (not row["Description"] or not row["Description"].strip() or row["Category"] not in CATEGORIES
                or not all(isinstance(row[key], (float, int)) and math.isfinite(row[key])
                           for key in ("Box_X", "Box_Y", "Box_W", "Box_H"))):
            raise ValueError("官方目标框、描述或空间类别缺失或无效")
        rays = BoxRays(row)
    except (ValueError, TypeError) as problem:
        task.update(exclusion_reason="invalid_annotation", annotation_error=str(problem))
        return task

    value, best = grid_maximum(rays, old.get("witness_deg"))
    retained = value >= STOP_THRESHOLD
    task.update(retained=retained, max_visible_fraction=value, best_pose_deg=best,
                previous_reachable=old.get("small_fov_reachable"))
    if retained:
        task["panorama"] = f"panoramas/{row['Filename']}"
    else:
        disposition, witness, fraction = continuous_fit(rays, best)
        if disposition == "unresolved":
            disposition, witness, fraction = continuous_pitch_sweep(rays)
        task["continuous_check"] = {"status": disposition, "witness_deg": witness, "visible_fraction": fraction}
        task["exclusion_reason"] = {"reachable": "grid_limited", "unreachable": "box_too_large",
                                    "unresolved": "continuous_unresolved"}[disposition]
    return task


def distribution(values, edges):
    if not values:
        return {"count": 0}
    values = np.array(values)
    hist = []
    for low, high in pairwise(edges):
        count = (values >= low) & ((values < high) if high != edges[-1] else (values <= high))
        hist.append({"min": low, "max": high, "count": int(count.sum())})
    return {"count": len(values), "min": float(min(values)), "mean": float(values.mean()),
            "p50": float(np.percentile(values, 50)), "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)), "max": float(max(values)), "bins": hist}


def statistics(tasks, rows_before, prior_used, files):
    selected = [item for item in tasks if item["retained"]]
    categories = {}
    for category in CATEGORIES:
        old = sum(item["official"]["Category"] == category for item in tasks)
        new = sum(item["official"]["Category"] == category for item in selected)
        categories[category] = {"before": old, "retained": new, "retention_rate": new / old if old else None}
    stats = {"tasks_before": len(tasks), "tasks_retained": len(selected),
             "panoramas_before": len({row["Filename"] for row in rows_before}),
             "panoramas_retained": len(files), "categories": categories,
             "exclusions": dict(Counter(item["exclusion_reason"] for item in tasks if not item["retained"])),
             "exclusion_labels": REASONS, "prior_catalog_used": prior_used,
             "prior_feasibility_transitions": dict(Counter(
                 f"{item.get('previous_reachable')}->{item['retained']}"
                 for item in tasks if item.get("previous_reachable") is not None))}
    for label, group in (("before_valid", [item for item in tasks if item["max_visible_fraction"] is not None]),
                         ("retained", selected)):
        rows = [item["official"] for item in group]
        stats[label] = {
            "box_width_pixels": distribution([r["Box_W"] for r in rows], [0, 50, 100, 200, 400, 800, 1600, 3840, 8192]),
            "box_height_pixels": distribution([r["Box_H"] for r in rows], [0, 50, 100, 200, 400, 800, 1600, 3840, 8192]),
            "box_longitude_span_deg": distribution([360 * r["Box_W"] / r["Img_W"] for r in rows],
                                                   [0, 10, 20, 30, 45, 60, 90, 180, 360]),
            "box_latitude_span_deg": distribution([180 * r["Box_H"] / r["Img_H"] for r in rows],
                                                  [0, 10, 20, 30, 45, 60, 90, 180]),
            "box_erp_area_fraction": distribution([r["Box_W"] * r["Box_H"] / (r["Img_W"] * r["Img_H"]) for r in rows],
                                                  [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 1]),
            "max_visible_fraction": distribution(
                [item["max_visible_fraction"] for item in group],
                [0, 0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 1]),
            "fully_visible": sum(item["max_visible_fraction"] == 1 for item in group),
        }
    return stats


def jobs_for(dataset, rows, prior):
    sizes = {}
    for index, row in enumerate(rows):
        filename = row["Filename"]
        error = None
        if not isinstance(filename, str) or row["image_path"] != f"test/{filename}" or Path(filename).name != filename:
            error = "官方路径无效或不属于 Test"
        else:
            if filename not in sizes:
                try:
                    with Image.open(dataset / "test" / filename) as image:
                        sizes[filename] = image.size
                except OSError:
                    sizes[filename] = None
            if sizes[filename] != (row["Img_W"], row["Img_H"]):
                error = "全景缺失或尺寸与官方标注不一致"
        yield index, row, prior.get(f"test-{index:06d}", {}), error


def build(dataset, output, previous, workers):
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    source = dataset / "data/test.parquet"
    fingerprint = sha(source)
    rows = pq.read_table(source).to_pylist()
    prior = {}
    if previous.is_file():
        old = json.loads(previous.read_text())
        signature = old["signature"]
        if (signature["test_sha256"] == fingerprint and signature["visibility_threshold"] == STOP_THRESHOLD
                and signature["camera"] == [CAMERA["hfov_deg"], CAMERA["vfov_deg"], CAMERA["rgb_size"]]):
            prior = old["tasks"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = []
        for task in pool.map(evaluate, jobs_for(dataset, rows, prior), chunksize=6):
            tasks.append(task)
            if len(tasks) % 250 == 0:
                print(f"已核查 {len(tasks)}/{len(rows)} 条任务", flush=True)
    selected = [item for item in tasks if item["retained"]]
    excluded = [item for item in tasks if not item["retained"]]
    with TemporaryDirectory(prefix=".aprs-small-fov-", dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        (stage / "panoramas").mkdir(parents=True)
        (stage / "tasks").mkdir()
        files = {}
        for item in selected:
            row = item["official"]
            relative = item["panorama"]
            if relative not in files:
                original = dataset / row["image_path"]
                destination = stage / relative
                shutil.copyfile(original, destination)
                digest = sha(destination)
                if destination.is_symlink() or destination.samefile(original) or digest != sha(original):
                    raise RuntimeError(f"全景副本校验失败：{relative}")
                files[relative] = {"sha256": digest, "bytes": destination.stat().st_size}
        verified = 0
        for item in tasks:
            best = item["best_pose_deg"]
            if best:
                if box_visibility(item["official"], *best.values()) != item["max_visible_fraction"]:
                    raise RuntimeError(f"最大可见率与对应位姿不匹配：{item['id']}")
                verified += 1
        stats = statistics(tasks, rows, bool(prior), files)
        write_json(stage / "tasks/test.json", selected)
        write_json(stage / "tasks/excluded.json", excluded)
        write_json(stage / "statistics.json", stats)
        write_json(stage / "metadata.json", {
            "dataset": "APRS_Test_SmallFOV", "schema_version": 1, "official_split": "test",
            "official_root": str(dataset), "official_test_sha256": fingerprint,
            "camera": CAMERA, "step_deg": STEP, "minimum_visibility": STOP_THRESHOLD,
            "samples_per_erp_box_axis": SAMPLES, "panoramas": files,
            "integrity": {"verified_panorama_copies": len(files), "verified_best_poses": verified,
                          "partition_total": len(selected) + len(excluded), "all_rows_preserved": True},
        })
        if output.exists():
            raise FileExistsError(f"输出目录已存在：{output}")
        stage.rename(output)
    print(json.dumps({key: stats[key] for key in ("tasks_before", "tasks_retained", "panoramas_before",
                                                  "panoramas_retained", "categories", "exclusions")},
                     ensure_ascii=False, indent=2))
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if dataset.is_relative_to(output) or output.is_relative_to(dataset) or args.workers < 1:
        parser.error("输出目录必须与官方原始数据分离，且 workers 必须为正整数")
    build(dataset, output, args.previous, args.workers)


if __name__ == "__main__":
    main()
