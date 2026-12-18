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
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from configs.paths import ROOT
from data_builder.aprs_rows import indexed_rows
from data_builder.aprs_small_fov_geometry import (
    SAMPLES,
    BoxRays,
    continuous_fit,
    continuous_pitch_sweep,
    grid_maximum,
    legal_poses,
)
from tools.aprs_annotator.geometry import box_visibility
from tools.aprs_annotator.session import write_json
from tools.aprs_annotator.small_fov_catalog import CAMERA, DATASET, STEP, STOP_THRESHOLD

OUTPUT = DATASET.with_name("APRS_Test_SmallFOV")
SAMPLE_OUTPUT = OUTPUT.with_name("APRS_Test_SmallFOV_200")
SAMPLE_SEED = 42
SAMPLE_SIZE = 200
SOURCE_SIZE = 1448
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


def copy_panorama(original, destination, expected_digest):
    shutil.copyfile(original, destination)
    digest = sha(destination)
    if destination.is_symlink() or destination.samefile(original) or digest != expected_digest:
        raise RuntimeError(f"全景副本校验失败：{destination.name}")
    return {"sha256": digest, "bytes": destination.stat().st_size}


def finite_pose(row, keys):
    return all(isinstance(row[key], (int, float)) and abs(row[key]) <= maximum
               for key, maximum in zip(keys, (180, 90), strict=True))


def evaluate(job, *, split="test", diagnose_continuous=True):
    index, row, old, error = job
    task = {
        "id": f"{split}-{index:06d}", "official_row_index": index,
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
    elif diagnose_continuous:
        disposition, witness, fraction = continuous_fit(rays, best)
        if disposition == "unresolved":
            disposition, witness, fraction = continuous_pitch_sweep(rays)
        task["continuous_check"] = {"status": disposition, "witness_deg": witness, "visible_fraction": fraction}
        task["exclusion_reason"] = {"reachable": "grid_limited", "unreachable": "box_too_large",
                                    "unresolved": "continuous_unresolved"}[disposition]
    else:
        task["exclusion_reason"] = "below_visibility_threshold"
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


def jobs_for(dataset, rows, prior, *, split="test"):
    sizes = {}
    for index, row in indexed_rows(rows):
        filename = row["Filename"]
        error = None
        if not isinstance(filename, str) or row["image_path"] != f"{split}/{filename}" or Path(filename).name != filename:
            error = f"官方路径无效或不属于 {split}"
        else:
            if filename not in sizes:
                try:
                    with Image.open(dataset / split / filename) as image:
                        sizes[filename] = image.size
                except OSError:
                    sizes[filename] = None
            if sizes[filename] != (row["Img_W"], row["Img_H"]):
                error = "全景缺失或尺寸与官方标注不一致"
        yield index, row, prior.get(f"{split}-{index:06d}", {}), error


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
                files[relative] = copy_panorama(original, destination, sha(original))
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


def verify_sample_pose(item, *, split="test"):
    row, best = item["official"], item["best_pose_deg"]
    if (item["id"] != f"{split}-{item['official_row_index']:06d}"
            or row["Category"] not in CATEGORIES or not row["Description"].strip()
            or not finite_pose(row, ("Pt_Theta", "Pt_Phi")) or not finite_pose(row, ("Box_Theta", "Box_Phi"))
            or not finite_pose(best, ("yaw_deg", "pitch_deg"))
            or not all(math.isfinite(row[key]) for key in ("Box_X", "Box_Y", "Box_W", "Box_H"))
            or min(row["Box_W"], row["Box_H"]) <= 0):
        raise ValueError(f"无效的抽样任务标注：{item['id']}")
    angles = best["yaw_deg"], best["pitch_deg"]
    if not np.any(np.all(np.isclose(legal_poses(row), angles, rtol=0, atol=1e-8), axis=1)):
        raise ValueError(f"最佳姿态不在起点的 15° 动作格点上：{item['id']}")
    if box_visibility(row, *angles) != item["max_visible_fraction"]:
        raise ValueError(f"最佳姿态的可见率与发布记录不一致：{item['id']}")


def build_sample(dataset, output):
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    source_tasks = dataset / "tasks/test.json"
    source_metadata = dataset / "metadata.json"
    metadata = json.loads(source_metadata.read_text())
    tasks = json.loads(source_tasks.read_text())
    expected = {"dataset": "APRS_Test_SmallFOV", "schema_version": 1, "official_split": "test",
                "camera": CAMERA, "step_deg": STEP, "minimum_visibility": STOP_THRESHOLD,
                "samples_per_erp_box_axis": SAMPLES}
    if any(metadata[key] != value for key, value in expected.items()):
        raise ValueError("源测试集版本或小 FOV 协议与预期不符")
    if (len(tasks) != SOURCE_SIZE or len({item["id"] for item in tasks}) != SOURCE_SIZE
            or any(item["retained"] is not True or not STOP_THRESHOLD <= item["max_visible_fraction"] <= 1
                   for item in tasks)):
        raise ValueError("源清单须包含 1,448 条不同且达到 80% 阈值的入选任务")
    selected = Random(SAMPLE_SEED).sample(tasks, SAMPLE_SIZE)
    manifest = {
        "seed": SAMPLE_SEED, "method": "random.Random(seed).sample",
        "source_order": "source tasks/test.json array order",
        "source_dataset": str(dataset), "source_count": len(tasks), "sample_size": SAMPLE_SIZE,
        "source_tasks_sha256": sha(source_tasks), "source_metadata_sha256": sha(source_metadata),
        "task_ids": [item["id"] for item in selected],
    }
    with TemporaryDirectory(prefix=".aprs-small-fov-200-", dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        (stage / "panoramas").mkdir(parents=True)
        (stage / "tasks").mkdir()
        files, sizes = {}, {}
        for item in selected:
            verify_sample_pose(item)
            row = item["official"]
            filename, relative = row["Filename"], item["panorama"]
            if Path(filename).name != filename or relative != f"panoramas/{filename}":
                raise ValueError(f"无效的全景路径：{item['id']}")
            if relative not in files:
                original = dataset / relative
                record = metadata["panoramas"][relative]
                if original.is_symlink() or original.stat().st_size != record["bytes"]:
                    raise ValueError(f"源全景须为经发布的实体图像：{relative}")
                destination = stage / relative
                files[relative] = copy_panorama(original, destination, record["sha256"])
                with Image.open(destination) as image:
                    image.load()
                    sizes[relative] = image.size
            if sizes[relative] != (row["Img_W"], row["Img_H"]):
                raise ValueError(f"全景尺寸与官方记录不一致：{item['id']}")
        write_json(stage / "tasks/test.json", selected)
        write_json(stage / "tasks/excluded.json", [])
        write_json(stage / "sampling.json", manifest)
        fingerprints = {name: sha(stage / name) for name in ("tasks/test.json", "tasks/excluded.json", "sampling.json")}
        fingerprints.update({name: record["sha256"] for name, record in files.items()})
        dataset_sha256 = hashlib.sha256(json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        stats = statistics(selected, [item["official"] for item in selected], False, files)
        stats.update(sampling={key: manifest[key] for key in ("seed", "source_count", "sample_size")},
                     disk_usage={"panorama_bytes": sum(file["bytes"] for file in files.values())})
        write_json(stage / "statistics.json", stats)
        write_json(stage / "metadata.json", {
            **expected, "dataset": "APRS_Test_SmallFOV_200", "official_root": metadata["official_root"],
            "official_test_sha256": metadata["official_test_sha256"], "panoramas": files,
            "sampling_manifest": "sampling.json", "dataset_sha256": dataset_sha256,
            "fingerprint_method": "sha256 of compact sorted JSON map from relative path to file sha256",
            "fingerprint_json_files": ["tasks/test.json", "tasks/excluded.json", "sampling.json"],
            "integrity": {"verified_panorama_copies": len(files), "verified_best_poses": len(selected),
                          "partition_total": len(selected), "all_rows_preserved": True},
        })
        if output.exists():
            raise FileExistsError(f"输出目录已存在：{output}")
        stage.rename(output)
    print(json.dumps({"path": str(output), "dataset_sha256": dataset_sha256, "tasks": len(selected),
                      "panoramas": len(files), "categories": stats["categories"],
                      "max_visible_fraction": stats["retained"]["max_visible_fraction"],
                      "fully_visible": stats["retained"]["fully_visible"], "disk_usage": stats["disk_usage"]},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-200", action="store_true", help="从已发布的 SmallFOV Test 无放回抽样")
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    dataset = (args.dataset or (OUTPUT if args.sample_200 else DATASET)).resolve()
    output = (args.output or (SAMPLE_OUTPUT if args.sample_200 else OUTPUT)).resolve()
    if dataset.is_relative_to(output) or output.is_relative_to(dataset) or args.workers < 1:
        parser.error("输出目录必须与官方原始数据分离，且 workers 必须为正整数")
    if args.sample_200:
        build_sample(dataset, output)
    else:
        build(dataset, output, args.previous, args.workers)


if __name__ == "__main__":
    main()
