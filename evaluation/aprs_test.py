"""Prepare deterministic APRS Test plans and run SmallFOV closed-loop evaluation."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import replace
from functools import partial
from io import StringIO
from math import atan2, cos, degrees, isfinite, radians, sin, sqrt
from pathlib import Path
from random import Random
from threading import Event
from time import monotonic, sleep

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
import yaml
from PIL import Image

from camera.hikvision import pan_delta
from configs.paths import ROOT
from data_builder.aprs_rows import ORIGINAL_ROW_INDEX, indexed_rows
from data_builder.aprs_small_fov_geometry import SAMPLES
from data_builder.aprs_small_fov_test import (
    OUTPUT as SMALL_FOV_DATASET, SAMPLE_OUTPUT, SAMPLE_SEED, SAMPLE_SIZE, finite_pose,
)
from data_builder.aprs_visibility import EPS, box_angles, frame_margin, frustum_planes
from data_builder.hos_fov_pilot import file_hash
from data_builder.teacher import lock_directory
from memory.projection import erp_to_perspective
from models.client import _connection, _discover_model, _session
from models.inference import (
    IMAGE_MAX_PIXELS,
    IMAGE_MIN_PIXELS,
    infer_action,
)
from tools.aprs_annotator.geometry import ERP_SIZE, HFOV, RGB_SIZE, VFOV, box_visibility
from tools.aprs_annotator.session import atomic_write, png, write_json
from tools.aprs_annotator.small_fov_catalog import (
    FINE_STEP,
    action_space,
    CAMERA as CAMERA_METADATA,
    DATASET,
    STEP,
    STOP_THRESHOLD,
    reachable_pose,
)
from tools.aprs_annotator.small_fov_session import SYSTEM, read_json, system_prompt

from .aprs_exp011 import load_tracks, reuse_pilot, validate_sources, write_pairs
from .hos_rollout import GENERATION, average, ratio, run_track, write_page

MODEL = ROOT / "outputs/training/EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64"
OUTPUT = ROOT / "outputs/evaluation/aprs-test"
SERVED_MODEL = "aprs-exp008"
CAMERA = HFOV, VFOV, RGB_SIZE
SEED, MAX_STEPS = 42, 20
CATEGORIES = ("EGO", "ALLO", "UNIQ", "MULTIHOP")
FULL = "full1448"
BENCHMARK = "benchmark"
MAC = "exp011-mac"
CLOUD = "cloud"
MAC_MODEL = "/Users/liuzizhen/models/APRS/EXP011-BF16"
MAC_PILOT = OUTPUT / "EXP011_mac_mps_peft_test2"
MAC_FORMAL = OUTPUT / "EXP011_mac_mps_peft_test200"
EXP008_TEST200 = OUTPUT / "EXP008_smallfov_test200"
FULL_OUTPUT = OUTPUT / "EXP008_smallfov_full1448"
FULL_COUNTS = dict(zip(CATEGORIES, (120, 787, 461, 80), strict=True))
TEST265_CLEAN = "APRS_Test_SmallFOV_265_Clean"
TEST400_CLEAN = "APRS_Test_SmallFOV_400_Clean"
API_ATTEMPTS = 3
SEARCH_METRICS = {
    "sr_search": "SR_search", "as_search": "AS_search", "spl_search": "SPL_search",
    "tdr": "TDR", "cr": "CR", "revisit_rate": "Revisit Rate", "mean_final_coverage": "Coverage Rate",
    "mean_final_visible_fraction": "Mean Visibility", "mean_final_angle_error_deg": "Mean Angular Error",
    "invalid_action_rate": "Invalid Action Rate",
}
OFFICIAL_UNAVAILABLE = {
    "SR": "缺少真实和预测分割掩码；公开环境默认 τ=0.3 rad，论文表格实际用值未确认",
    "AS": "依赖官方成功判定；STOP 与最终主动对齐的计步口径未确认",
    "SPL": "依赖官方成功判定；最终主动对齐是否纳入路径未确认",
    "mIoU": "本地 Test 未提供匹配的真实分割掩码，试验未运行 SAM-3",
}


def official_metrics():
    return {key: {"value": None, "reason": reason} for key, reason in OFFICIAL_UNAVAILABLE.items()}


def source_tasks(dataset, output):
    path = dataset / "data/test.parquet"
    signature = {"dataset": str(dataset), "test_sha256": file_hash(path), "seed": SEED, "version": 1,
                 "camera": [HFOV, VFOV, list(RGB_SIZE)], "visibility_threshold": STOP_THRESHOLD}
    cache = output / "official-test.json"
    if cache.is_file():
        catalog = read_json(cache)
        if catalog["signature"] != signature:
            raise ValueError("官方 Test 或取景参数已更改，请使用新的计划目录")
        return catalog
    table = pq.read_table(path)
    sizes = {}
    tasks = {}
    for index, row in indexed_rows(table.to_pylist()):
        name = f"test-{index:06d}"
        error = None
        witness = None
        try:
            image_path = Path(row["image_path"])
            if image_path.parts != ("test", row["Filename"]):
                raise ValueError("不是 Test 场景路径")
            if image_path not in sizes:
                with Image.open(dataset / image_path) as image:
                    sizes[image_path] = image.size
            if sizes[image_path] != (row["Img_W"], row["Img_H"]):
                raise ValueError("原图尺寸和标注不一致")
            for key, limit in (("Pt_Theta", 180), ("Pt_Phi", 90), ("Box_Theta", 180), ("Box_Phi", 90)):
                if not isinstance(row[key], (int, float)) or not -limit <= row[key] <= limit:
                    raise ValueError(f"无效或缺失朝向 {key}")
            if not row["Description"].strip() or row["Category"] not in CATEGORIES:
                raise ValueError("目标描述或空间类别无效")
            if not all(isinstance(row[key], (int, float)) and isfinite(row[key])
                       for key in ("Box_X", "Box_Y", "Box_W", "Box_H")):
                raise ValueError("目标框无效")
            witness = reachable_pose(row)
        except (ValueError, OSError, TypeError, AttributeError) as problem:
            error = str(problem)
        tasks[name] = {
            "official": {k: None if isinstance(v, float) and not isfinite(v) else v for k, v in row.items()},
            "small_fov_reachable": witness is not None if error is None else None,
            "witness_deg": witness, "error": error,
        }
    statistics = {}
    for category in ("all", *CATEGORIES):
        rows = [item for item in tasks.values() if category == "all" or item["official"]["Category"] == category]
        counts = Counter(item["small_fov_reachable"] for item in rows)
        statistics[category] = {"tasks": len(rows), "scenes": len({item["official"]["Filename"] for item in rows}),
                                "reachable": counts[True], "unreachable": counts[False], "invalid": counts[None]}
    catalog = {"signature": signature, "columns": [name for name in table.column_names if name != ORIGINAL_ROW_INDEX],
               "statistics": statistics, "tasks": tasks}
    write_json(cache, catalog)
    return catalog


def make_selection(catalog, directory):
    rng = Random(SEED)
    pools = {}
    for category in CATEGORIES:
        pool = [name for name, task in catalog["tasks"].items()
                if task["error"] is None and task["official"]["Category"] == category]
        rng.shuffle(pool)
        pools[category] = pool
    selected, scenes = [], set()
    for i in range(100):
        pool = pools[CATEGORIES[i % len(CATEGORIES)]]
        for name in pool:
            scene = catalog["tasks"][name]["official"]["Filename"]
            if scene not in scenes:
                selected.append(name)
                scenes.add(scene)
                break
        else:
            raise ValueError("Test 无法提供按类抽样所需的不同场景")
    plan = {"seed": SEED, "test_sha256": catalog["signature"]["test_sha256"],
            "rule": "25 per category, distinct panoramas; no visibility-based filtering",
            "pilot5": selected[:5], "test100": selected}
    path = directory / "selection.json"
    if path.is_file():
        if read_json(path) != plan:
            raise ValueError("已有固定任务清单与当前抽样规则不一致")
    else:
        write_json(path, plan)
    return plan


def load_full_selection(dataset):
    """Read the released SmallFOV split and verify its frozen task and panorama inventory."""
    path = dataset / "tasks/test.json"
    metadata = read_json(dataset / "metadata.json")
    release = metadata.get("dataset")
    fixed_counts = {"APRS_Test_SmallFOV_400": 400, TEST265_CLEAN: 265, TEST400_CLEAN: 400}
    expected = {"dataset": release if release in fixed_counts else "APRS_Test_SmallFOV",
                "schema_version": 1, "official_split": "test",
                "camera": CAMERA_METADATA, "step_deg": STEP, "minimum_visibility": STOP_THRESHOLD,
                "samples_per_erp_box_axis": SAMPLES}
    if any(metadata[key] != value for key, value in expected.items()):
        raise ValueError("SmallFOV 测试集版本或取景设置不匹配")
    tasks, sizes, hashes = {}, {}, {}
    for entry in read_json(path):
        name, row = entry["id"], entry["official"]
        filename = row["Filename"]
        relative = f"panoramas/{filename}"
        if (not re.fullmatch(r"test-\d{6}", name) or int(name[5:]) != entry["official_row_index"]
                or name in tasks or entry["retained"] is not True
                or not STOP_THRESHOLD <= entry["max_visible_fraction"] <= 1
                or not finite_pose(row, ("Pt_Theta", "Pt_Phi"))
                or not finite_pose(row, ("Box_Theta", "Box_Phi"))
                or not all(isfinite(row[key]) for key in ("Box_X", "Box_Y", "Box_W", "Box_H"))
                or min(row["Box_W"], row["Box_H"]) <= 0
                or not row["Description"].strip() or any(mark in row["Description"] for mark in ("<image>", "<|"))
                or Path(filename).name != filename or entry["panorama"] != relative):
            raise ValueError(f"无效的 SmallFOV Test 记录：{name}")
        if filename not in sizes:
            image_path = dataset / relative
            record = metadata["panoramas"][relative]
            if (image_path.is_symlink() or image_path.stat().st_size != record["bytes"]
                    or file_hash(image_path) != record["sha256"]):
                raise ValueError(f"SmallFOV 全景副本校验失败：{relative}")
            with Image.open(image_path) as image:
                sizes[filename] = image.size
            hashes[filename] = record["sha256"]
        if sizes[filename] != (row["Img_W"], row["Img_H"]):
            raise ValueError(f"SmallFOV 全景尺寸与官方记录不一致：{name}")
        tasks[name] = {"official": row, "small_fov_reachable": True}
    counts = Counter(task["official"]["Category"] for task in tasks.values())
    if release in fixed_counts:
        sampling = read_json(dataset / "sampling.json")
        count = fixed_counts[release]
        if (len(tasks) != count or sampling["task_ids"] != list(tasks)
                or sampling["sample_size"] != count or sampling["seed"] != SEED):
            raise ValueError(f"{release} 任务数或冻结抽样清单不一致")
        fingerprint_files = ["tasks/test.json", "tasks/excluded.json", "sampling.json"]
        if release in (TEST265_CLEAN, TEST400_CLEAN):
            subset = f"subsets/all_{count}.json"
            if (read_json(dataset / subset) != list(tasks)
                    or set(metadata["panoramas"]) != {f"panoramas/{name}" for name in hashes}):
                raise ValueError(f"{release} 冻结任务清单或全景索引不一致")
            fingerprint_files.extend((subset, "task_sources.json"))
        if release == TEST400_CLEAN:
            base_subset = "subsets/from_test265.json"
            added_subset = "subsets/additional_135.json"
            if (read_json(dataset / base_subset) != list(tasks)[:265]
                    or read_json(dataset / added_subset) != list(tasks)[265:]):
                raise ValueError("Test400-Clean 冻结补齐子集与完整顺序不一致")
            fingerprint_files.extend((base_subset, added_subset))
        fingerprint = {name: file_hash(dataset / name) for name in fingerprint_files}
        fingerprint.update({f"panoramas/{name}": digest for name, digest in hashes.items()})
        digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if digest != metadata["dataset_sha256"]:
            raise ValueError(f"{release} 发布指纹不一致")
    elif counts != FULL_COUNTS or len(sizes) != 1127:
        raise ValueError(f"预期 1,448 条入选任务和 1,127 张全景，实际 {dict(counts)}，{len(sizes)} 张全景")
    return {
        "signature": {"test_sha256": metadata["official_test_sha256"], "selection_sha256": file_hash(path)},
        "tasks": tasks, "scene_sha256": hashes, "statistics": read_json(dataset / "statistics.json"),
    }


def load_fixed_selection(dataset, catalog):
    path = dataset.with_name(SAMPLE_OUTPUT.name) / "sampling.json"
    sampling = read_json(path)
    names = Random(SAMPLE_SEED).sample(list(catalog["tasks"]), SAMPLE_SIZE)
    if (sampling["task_ids"] != names or sampling["sample_size"] != SAMPLE_SIZE
            or sampling["seed"] != SAMPLE_SEED
            or sampling["source_tasks_sha256"] != catalog["signature"]["selection_sha256"]
            or sampling["source_metadata_sha256"] != file_hash(dataset / "metadata.json")):
        raise ValueError("固定 SmallFOV 200 条抽样与发布清单不一致")
    catalog["sampling_sha256"] = file_hash(path)
    return names


def rollout_track(plan):
    return {MAC: "exp011", CLOUD: "cloud"}.get(plan["selection"], "exp008")


def angle_distance(first, second):
    """Great-circle distance in degrees, stable at the seam, poles and antipodes."""
    yaw1, pitch1 = map(radians, first)
    yaw2, pitch2 = map(radians, second)
    a = sin((pitch2 - pitch1) / 2)**2 + cos(pitch1) * cos(pitch2) * sin((yaw2 - yaw1) / 2)**2
    a = max(0.0, min(1.0, a))
    return degrees(2 * atan2(sqrt(a), sqrt(1 - a)))


def strict_move(request, rgb, ego, description, *, pan, tilt, step=STEP):
    result = request(rgb, ego, description, pan=pan, tilt=tilt)
    action = result.action
    if action is None or action.action == "stop":
        return result
    yaw_offsets, pitch_offsets = action_space(step)
    if action.delta_theta not in yaw_offsets or action.delta_phi not in pitch_offsets:
        return replace(result, action=None, validation_error=f"MOVE 的 yaw/pitch 必须在 {step}° 动作格点",
                       diagnostics={**result.diagnostics, "parsed_action": {
                           "action": action.action, "delta_theta": action.delta_theta, "delta_phi": action.delta_phi}})
    return replace(result, action=replace(action, target_pan=pan_delta(action.target_pan, 0)))


def black_egosphere(request, rgb, ego, description, *, pan, tilt):
    return request(rgb, np.zeros_like(ego), description, pan=pan, tilt=tilt)


def score_track(doc, row, reachable):
    target = row["Box_Theta"], row["Box_Phi"]
    box = box_angles(row)
    observations = doc["observations"]
    locations = [(item["yaw"], item["pitch"]) for item in observations]
    path = 0.0
    visits = []
    for item, location in zip(observations, locations, strict=True):
        if visits:
            path += angle_distance(visits[-1], location)
        fraction = box_visibility(row, *location)
        item.update(
            target_visible_fraction=fraction,
            target_fully_in_frame=frame_margin(box, frustum_planes(
                *map(radians, location), HFOV, VFOV)) >= -EPS,
            target_angle_error_deg=angle_distance(location, target), path_so_far_deg=path,
            revisit=any(abs(pan_delta(location[0], yaw)) < 1e-7 and abs(location[1] - pitch) < 1e-7
                        for yaw, pitch in visits),
        )
        visits.append(location)
    final = observations[-1]
    end = doc["end_reason"]
    stopped = end == "model_stop"
    first_detection = next((i for i, obs in enumerate(observations)
                            if obs["target_visible_fraction"] >= STOP_THRESHOLD), None)
    success = stopped and final["target_visible_fraction"] >= STOP_THRESHOLD
    shortest = angle_distance(locations[0], target)
    length = max(shortest, path)
    return {
        "success": success, "detected": first_detection is not None, "search_completed": stopped,
        "first_detection_frame": first_detection, "small_fov_reachable": reachable,
        "wrong_stop": stopped and not success, "decisions": len(doc["steps"]), "moves": len(locations) - 1,
        "shortest_path_deg": shortest, "actual_path_deg": path, "spl_search": (shortest / length if length else 1.0)
        if success else 0.0, "final_angle_error_deg": final["target_angle_error_deg"],
        "final_visible_fraction": final["target_visible_fraction"], "final_coverage": final["coverage"],
        "revisits": sum(obs["revisit"] for obs in observations),
        "repeat_pixels": sum(obs["repeat_pixels"] for obs in observations[1:]),
        "move_view_pixels": sum(obs["view_pixels"] for obs in observations[1:]),
        "invalid_actions": int(end == "invalid_action"),
        "inference_seconds": sum(step["inference_seconds"] for step in doc["steps"]),
        "failure_reason": None if success else "wrong_stop" if stopped else end,
    }


def summarize(tracks, planned):
    metrics = [doc["metrics"] for doc in tracks.values()]
    count = len(metrics)
    stops = sum(m["search_completed"] for m in metrics)
    success = [m for m in metrics if m["success"]]
    return {
        "planned": planned, "completed": count, "stops": stops, "successes": len(success),
        "detections": sum(m["detected"] for m in metrics),
        "cr": ratio(stops, count), "tdr": ratio(sum(m["detected"] for m in metrics), count),
        "sr_search": ratio(len(success), count), "as_search": average(m["decisions"] for m in success),
        "mean_success_moves": average(m["moves"] for m in success),
        "spl_search": average(m["spl_search"] for m in metrics),
        "mean_final_angle_error_deg": average(m["final_angle_error_deg"] for m in metrics),
        "mean_final_visible_fraction": average(m["final_visible_fraction"] for m in metrics),
        "mean_final_coverage": average(m["final_coverage"] for m in metrics),
        "revisit_rate": ratio(sum(m["revisits"] for m in metrics), sum(m["moves"] for m in metrics)),
        "repeat_area_rate": ratio(sum(m["repeat_pixels"] for m in metrics), sum(m["move_view_pixels"] for m in metrics)),
        "invalid_action_rate": ratio(sum(m["invalid_actions"] for m in metrics), sum(m["decisions"] for m in metrics)),
        "mean_steps": average(m["decisions"] for m in metrics),
        "mean_inference_seconds": average(m["inference_seconds"] for m in metrics if m["inference_seconds"] is not None),
        "end_reasons": dict(Counter(doc["end_reason"] for doc in tracks.values())),
        "failure_reasons": dict(Counter(m["failure_reason"] for m in metrics if not m["success"])),
        "step_distribution": dict(Counter(m["decisions"] for m in metrics)),
    }


def verify_training(model):
    config = yaml.safe_load((model / "config.yaml").read_text())
    training = Path(config["dataset_dir"])
    if config.get("dataset") == "spatial_sft_v1_train":
        manifest = read_json(training / "manifest.json")
        registry = read_json(training / "dataset_info.json")
        sources = read_json(training / "panorama_split.json")["train"]
        if (read_json(model / "metadata.json").get("experiment_id") != "EXP014"
                or manifest["dataset"] != "APRS_Spatial_SFT_v1"
                or registry[config["dataset"]]["file_name"] != "train.jsonl"
                or len(sources) != 100
                or config["template"] != "aprs_qwen3_vl"
                or (config["image_min_pixels"], config["image_max_pixels"]) != (IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS)
                or (manifest["hfov"], manifest["vfov"], manifest["image_size"]) != (HFOV, VFOV, list(ERP_SIZE))):
            raise ValueError("EXP014 空间训练来源、模板或相机参数不匹配")
        return config
    metadata = read_json(training / "metadata.json")
    camera = metadata["camera"]
    prompt = SYSTEM
    if config["dataset"] == "aprs_small_fov_v5":
        if metadata["version"] != "v5" or metadata["action_step_deg"] != FINE_STEP:
            raise ValueError("V5 评测要求冻结的 5° 训练数据")
        prompt = system_prompt(FINE_STEP)
    if (config["template"] != "aprs_qwen3_vl"
            or (config["image_min_pixels"], config["image_max_pixels"]) != (IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS)
            or camera != {"hfov_deg": HFOV, "vfov_deg": VFOV, "rgb_size": list(RGB_SIZE),
                          "egosphere_size": list(ERP_SIZE)}):
        raise ValueError("评测模板、图像预算或相机尺寸与 EXP008 训练配置不一致")
    with (training / "train.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    prefix = "Current observation: <image>\nEgoSphere: <image>\nReferring instruction: "
    if {row["system"] for row in rows} != {prompt} or any(
        not row["conversations"][0]["value"].startswith(prefix) or len(row["images"]) != 2 for row in rows
    ):
        raise ValueError("评测系统提示或双图输入格式与 EXP008 训练不一致")
    return config


def verify_model(model, config):
    base = Path(config["model_name_or_path"]).resolve()
    adapter = model / "final_adapter"
    settings = read_json(adapter / "adapter_config.json")
    shards = set(read_json(base / "model.safetensors.index.json")["weight_map"].values())
    files = [base / filename for filename in shards | {"config.json", "tokenizer.json", "preprocessor_config.json"}]
    if (not shards or any(not path.is_file() or not path.stat().st_size for path in files)
            or not (adapter / "adapter_model.safetensors").stat().st_size
            or settings["r"] != config["lora_rank"] or settings["r"] != 64
            or Path(settings["base_model_name_or_path"]).resolve() != base
            or not config["bf16"] or config["cutoff_len"] != 2048):
        raise ValueError("EXP008 基座文件、Adapter 或训练精度配置不匹配")


def check_training_overlap(model, tasks, *, config=None, scene_sha256=None):
    if config and config.get("dataset") == "spatial_sft_v1_train":
        sources = read_json(Path(config["dataset_dir"]) / "panorama_split.json")["train"]
        for source in sources:
            if file_hash(Path(source["path"])) != source["sha256"]:
                raise ValueError(f"EXP014 训练全景指纹不符：{source['path']}")
        ids = {Path(s["path"]).stem.casefold() for s in sources}
        hashes = {s["sha256"] for s in sources}
        names = {task["official"]["Filename"] for task in tasks.values()}
        if (names != set(scene_sha256 or {})
                or any(Path(name).stem.casefold() in ids for name in names)
                or hashes.intersection(scene_sha256.values())):
            raise ValueError("Test400 全景来源不完整或与 EXP014 训练来源重叠")
        return
    training_manifest = read_json(model / "dataset_manifest.json")
    trained_scenes = set(training_manifest["splits"]["train"]["scene_ids"])
    leaked = sorted({task["official"]["Filename"] for task in tasks.values()} & trained_scenes)
    if leaked:
        raise ValueError(f"Test 与 EXP008 训练全景文件名重叠：{leaked[:5]}")
    if config and config.get("dataset") == "aprs_small_fov_v5" and scene_sha256 is not None:
        sources = read_json(Path(config["dataset_dir"]) / "metadata/panorama_manifest.json")
        if set(sources) != trained_scenes:
            raise ValueError("V5 训练全景清单不完整")
        stems = {Path(name).stem.casefold() for name in sources}
        if ({Path(name).stem.casefold() for name in scene_sha256} & stems
                or {item["sha256"] for item in sources.values()} & set(scene_sha256.values())):
            raise ValueError("Test 与 V5 训练全景重叠")


def check_adapter(endpoint, model, config, served_model=SERVED_MODEL):
    endpoint, key = _connection("local", endpoint, None)
    with _session(key) as session:
        response = session.get(f"{endpoint}/models", timeout=15)
        response.raise_for_status()
    served = {item["id"]: item for item in response.json()["data"]}
    adapter = served[served_model]
    base = served[adapter["parent"]]
    if (Path(adapter["root"]).resolve() != (model / "final_adapter").resolve()
            or Path(base["root"]).resolve() != Path(config["model_name_or_path"]).resolve()):
        raise ValueError("本地服务的基座或 Adapter 路径与 EXP008 不一致")
    if base.get("max_model_len") != config["cutoff_len"]:
        raise ValueError(f"本地服务的 max-model-len 应为 {config['cutoff_len']}")


def load_panorama(output, dataset, row, fingerprint, *, retained=False, save_images=True):
    relative = Path("panoramas") / row["Filename"]
    destination = output / relative
    source = dataset / (relative if retained else row["image_path"])
    if file_hash(source) != fingerprint:
        raise ValueError(f"原始全景指纹不匹配：{source}")
    if save_images:
        destination.parent.mkdir(exist_ok=True)
        if not destination.is_file() or file_hash(destination) != fingerprint:
            atomic_write(destination, source.read_bytes())
        source = destination
    with Image.open(source) as image:
        return np.asarray(image.convert("RGB"))


def save_target_view(output, name, panorama, row):
    target = output / "target_views" / f"{name}.png"
    target.parent.mkdir(exist_ok=True)
    rgb, _, _ = erp_to_perspective(panorama, row["Box_Theta"], row["Box_Phi"], *RGB_SIZE, HFOV, VFOV)
    atomic_write(target, png(rgb))


def publish(output, plan, tasks, tracks, catalog, *, failures=None, pause_reason=None):
    track_name = rollout_track(plan)
    report = {
        "protocol": "aprs_search", "max_steps": MAX_STEPS, "selection": plan["selection"],
        "official_metrics": official_metrics(), "test_statistics": catalog["statistics"],
        "official_protocol": {
            "public_environment_tau_rad": 0.3, "paper_table_tau_rad": None,
            "gt_masks_available": False, "benchmark_evaluator_found": False,
            "as_counts_stop": None, "as_counts_alignment": None, "spl_counts_alignment": None,
        },
        "summaries": {track_name: summarize(tracks, len(tasks))},
        "by_category": {category: summarize(
            {name: doc for name, doc in tracks.items() if tasks[name]["category"] == category},
            sum(task["category"] == category for task in tasks.values())) for category in CATEGORIES},
        "by_reachability": {label: summarize(
            {name: doc for name, doc in tracks.items() if tasks[name]["small_fov_reachable"] == reachable},
            sum(task["small_fov_reachable"] == reachable for task in tasks.values()))
            for label, reachable in (("reachable", True), ("unreachable", False))},
        "results": {name: doc["metrics"] for name, doc in tracks.items()},
    }
    title = "APRS Test · EXP008 闭环搜索回放"
    if "model_identity" in plan:
        report["model_identity"] = plan["model_identity"]
        title = f"APRS Test · {plan['model_identity']} 闭环搜索回放"
    if "experiment_id" in plan:
        report.update(experiment_id=plan["experiment_id"], egosphere_input=plan["egosphere_input"])
        title = (f"APRS Test · {plan['experiment_id']} Mac BF16 闭环搜索回放" if track_name == "exp011" else
                 f"APRS Test · {plan['experiment_id']} 全黑 EgoSphere · 环境观测回放")
    if track_name == "cloud":
        title = f"APRS Test · {plan['served_model']} 云端闭环搜索回放"
        report["served_model"] = plan["served_model"]
    if track_name in ("exp011", "cloud"):
        steps = [step for doc in tracks.values() for step in doc["steps"]]
        replies = [(step["inference_seconds"], (step["usage"] or {}).get("completion_tokens")) for step in steps]
        replies = [(seconds, tokens) for seconds, tokens in replies if type(tokens) is int and tokens >= 0]
        report["inference"] = {
            "scored_decisions": len(steps),
            "mean_request_seconds": average(step["inference_seconds"] for step in steps),
            "token_counted_decisions": len(replies),
            "completion_tokens": sum(tokens for _, tokens in replies),
            "end_to_end_tokens_per_second": ratio(
                sum(tokens for _, tokens in replies), sum(seconds for seconds, _ in replies)),
            "api_retries_on_scored_tasks": sum(len(step.get("api_attempts", [])) for step in steps),
            "invalid_action_errors": dict(Counter(step["error"] for step in steps if "error" in step)),
        }
    replay_tracks = tracks
    if pause_reason:
        report["pause_reason"] = pause_reason
    if failures is not None:
        report["metric_scope"] = "APRS search stage; Seek segmentation metrics are reported separately as unavailable."
        report["complete"] = len(tracks) == len(tasks)
        report["failed_tasks"] = failures
        groups = {"all": report["summaries"][track_name], **report["by_category"]}
        stream = StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["category", "planned", "scored", "failed", "pending", *SEARCH_METRICS.values()])
        for category, metrics in groups.items():
            failed = sum(category == "all" or tasks[name]["category"] == category for name in failures)
            pending = metrics["planned"] - metrics["completed"] - failed
            metrics.update(failed=failed, pending=pending)
            writer.writerow([category, metrics["planned"], metrics["completed"], failed, pending,
                             *(metrics[key] for key in SEARCH_METRICS)])
        atomic_write(output / "summary.csv", stream.getvalue().encode("utf-8"))
        replay_tracks = {
            name: {"metrics": doc["metrics"], "trajectory_url": f"{track_name}/{name}/trajectory.json"}
            for name, doc in tracks.items()
        }
        replay_tracks.update({name: {"metrics": {"failure_reason": failure["end_reason"]}, **failure}
                              for name, failure in failures.items()})
    boxes = {name: task["annotation"] for name, task in tasks.items()}
    write_json(output / "summary.json", report)
    view = {"tasks": tasks, "tracks": {track_name: replay_tracks}, "report": report, "annotations": boxes,
            "cameras": {track_name: plan["camera"]}}
    write_page(output, view, title)
    return report


def retry_inference(request, *args, **kwargs):
    attempts = []
    for attempt in range(API_ATTEMPTS):
        reply = request(*args, **kwargs)
        if not reply.validation_error or (reply.diagnostics.get("response_received")
                                          and not reply.diagnostics.get("model_mismatch")):
            break
        attempts.append({"error": reply.validation_error, "response": reply.raw_response,
                         "inference_seconds": reply.elapsed_seconds})
        if attempt + 1 < API_ATTEMPTS:
            sleep(2**attempt)
    if attempts:
        reply = replace(reply, diagnostics={**reply.diagnostics, "api_attempts": attempts})
    return reply


def episode_results(names, run_episode, concurrency, stop):
    if concurrency == 1:
        yield from map(run_episode, names)
        return
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        names = iter(names)
        active = set()
        try:
            for _ in range(concurrency):
                if (name := next(names, None)) is not None:
                    active.add(pool.submit(run_episode, name))
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()
                    if (name := next(names, None)) is not None:
                        active.add(pool.submit(run_episode, name))
        except BaseException:
            stop.set()
            for future in active:
                future.cancel()
            raise


def run_full(dataset, output, model, endpoint, config, plan, tasks, catalog, request, *, concurrency=1,
             prepare_only=False):
    tracks, failures = {}, {}
    track_name = rollout_track(plan)
    mac = track_name == "exp011"
    fail_fast = plan.get("fail_fast", False)
    api_error_limit = plan.get("consecutive_api_error_limit")

    def restore_checkpoint(name):
        folder = output / track_name / name
        if (folder / "trajectory.json").is_file():
            tracks[name] = read_json(folder / "trajectory.json")
            failures.pop(name, None)
        else:
            errors = sorted(folder.glob("attempt-*/failure.json"))
            if errors:
                failures[name] = read_json(errors[-1])

    for name in tasks:
        restore_checkpoint(name)
    remaining = len(tasks) - len(tracks)
    experiment = plan.get("experiment_id", plan.get("served_model", "EXP008"))
    print(f"{experiment} 已评分 {len(tracks)}/{len(tasks)}，待运行 {remaining}（含上次失败 {len(failures)}），"
          f"任务并发 {concurrency}", flush=True)
    report = publish(output, plan, tasks, tracks, catalog, failures=failures)
    if not remaining or prepare_only:
        return report
    successes = sum(doc["metrics"]["success"] for doc in tracks.values())
    decisions = sum(doc["metrics"]["decisions"] for doc in tracks.values())
    stop = Event()
    api_errors = 0
    pause_reason = None

    def request_step(*args, **kwargs):
        nonlocal api_errors
        if stop.is_set():
            raise CancelledError()
        reply = request(*args, **kwargs)
        if api_error_limit:
            if (reply.validation_error and (not reply.diagnostics.get("response_received")
                                            or reply.diagnostics.get("model_mismatch"))):
                api_errors += 1
            else:
                api_errors = 0
        return reply

    def run_episode(name):
        task_started = monotonic()
        row, task = catalog["tasks"][name]["official"], tasks[name]
        folder = output / track_name / name
        number = max((int(path.name[8:]) for path in folder.glob("attempt-*")), default=0) + 1
        attempt_dir = folder / f"attempt-{number:06d}"
        attempt_dir.mkdir(parents=True)
        failure = None
        try:
            panorama = load_panorama(output, dataset, row, plan["scene_sha256"][row["Filename"]], retained=True,
                                     save_images=plan.get("storage_mode", "full") == "full")
            policy_task = {key: task[key] for key in ("instruction", "initial_pose_deg")}
            doc = run_track(output, track_name, name, policy_task, panorama, MAX_STEPS, request_step,
                            camera=CAMERA, numbered=True, attempt_dir=attempt_dir,
                            save_images=plan.get("storage_mode", "full") == "full")
            doc["task"] = task
            doc["source"] = {"dataset": str(dataset), "panorama_id": row["Filename"],
                             "panorama_path": str(dataset / "panoramas" / row["Filename"]),
                             "panorama_sha256": plan["scene_sha256"][row["Filename"]], "official": row}
            doc["metrics"] = score_track(doc, row, True)
            if plan.get("storage_mode", "full") == "full":
                save_target_view(output, name, panorama, row)
            doc["task_elapsed_seconds"] = monotonic() - task_started
            if doc["end_reason"] == "api_error":
                trajectory = attempt_dir / "trajectory.json"
                write_json(trajectory, doc)
                failure = {"end_reason": "api_error", "error": doc["steps"][-1]["error"],
                           "trajectory_url": trajectory.relative_to(output).as_posix()}
        except CancelledError:
            raise
        except Exception as error:
            # A task can fail independently. Checkpoint writes still propagate.
            failure = {"end_reason": "task_error", "error": f"{type(error).__name__}: {error}"}
            partial_path = attempt_dir / "partial_trajectory.json"
            if partial_path.is_file():
                partial_doc = read_json(partial_path)
                partial_doc["task"] = task
                partial_doc["source"] = {"dataset": str(dataset), "panorama_id": row["Filename"],
                                         "panorama_sha256": plan["scene_sha256"][row["Filename"]], "official": row}
                partial_doc["metrics"] = score_track(partial_doc, row, True)
                write_json(partial_path, partial_doc)
                failure["trajectory_url"] = partial_path.relative_to(output).as_posix()
        if failure:
            write_json(attempt_dir / "failure.json", failure)
            return name, None, failure
        write_json(folder / "trajectory.json", doc)
        return name, doc, None

    pending = [name for name in tasks if name not in tracks]
    started = monotonic()
    try:
        if track_name == "cloud":
            _, key = _connection("cloud", endpoint, None)
            with _session(key) as session:
                _discover_model(session, endpoint, plan["served_model"])
        elif mac:
            with _session(None) as session:
                if endpoint.endswith("/v1"):
                    _discover_model(session, endpoint, plan["served_model"])
                    if expected := plan.get("expected_service"):
                        response = session.get(f"{endpoint.removesuffix('/v1')}/health", timeout=10)
                        response.raise_for_status()
                        health = response.json()
                        if any(health.get(key) != value for key, value in expected.items()):
                            raise ValueError("Mac 服务与试测使用的 Transformers + MPS + PEFT BF16 配置不符")
                else:
                    response = session.get(f"{endpoint}/health", timeout=15)
                    response.raise_for_status()
        else:
            check_adapter(endpoint, model, config, plan.get("served_model", SERVED_MODEL))
        with closing(episode_results(pending, run_episode, concurrency, stop)) as results:
            for processed, (name, doc, failure) in enumerate(results, 1):
                if failure:
                    failures[name] = failure
                    status = f"{failure['end_reason']}: {failure['error']}"
                else:
                    failures.pop(name, None)
                    tracks[name] = doc
                    decisions += doc["metrics"]["decisions"]
                    successes += doc["metrics"]["success"]
                    status = f"{doc['end_reason']}，可见率 {doc['metrics']['final_visible_fraction']:.1%}"
                scored = len(tracks)
                eta = (monotonic() - started) * (remaining - processed) / processed
                rates = (f"SR_search {successes / scored:.2%}，平均决策步数 {decisions / scored:.2f}"
                         if scored else "SR_search / 平均决策步数 待评分")
                print(f"[{processed}/{remaining}] {name} {tasks[name]['category']} {status} | "
                      f"已评分 {scored}/{len(tasks)}，待重试 {len(failures)} | {rates} | ETA {eta / 60:.1f} 分钟",
                      flush=True)
                if failure and fail_fast:
                    break
                if api_error_limit and failure:
                    if api_errors >= api_error_limit:
                        pause_reason = f"连续 {api_errors} 次 API 异常"
                    elif failure["end_reason"] == "task_error":
                        pause_reason = "任务执行异常"
                    if pause_reason:
                        print(f"评测已暂停（{pause_reason}），修复后用原命令续跑。", flush=True)
                        break
    finally:
        if stop.is_set():
            for name in pending:
                if name not in tracks:
                    restore_checkpoint(name)
        report = publish(output, plan, tasks, tracks, catalog, failures=failures, pause_reason=pause_reason)
    return report


def run(dataset, output, model, endpoint, selection, catalog, selected, timeout, *, concurrency=1,
        black_egosphere_baseline=None, served_model=None, fail_fast=False, formal_mac=False, prepare_only=False, save_images=False):
    if fail_fast and (selection != MAC or concurrency != 1):
        raise ValueError("--fail-fast 仅适用于串行 Mac 评测")
    names = selected[selection]
    full = selection in (FULL, BENCHMARK, MAC, CLOUD)
    mac = selection == MAC
    cloud = selection == CLOUD
    config = None
    if not (mac or cloud):
        config = verify_training(model)
        check_training_overlap(model, catalog["tasks"], config=config, scene_sha256=catalog.get("scene_sha256"))
    step = FINE_STEP if config and config.get("dataset") == "aprs_small_fov_v5" else STEP
    prompt = system_prompt(step)
    if full and not (mac or cloud):
        verify_model(model, config)
        for key in ("model_name_or_path", "dataset_dir"):
            protected = Path(config[key]).resolve()
            if output.is_relative_to(protected) or protected.is_relative_to(output):
                raise ValueError("评测输出必须独立于基座模型和训练数据目录")
    plan = {
        "version": 1, "selection": selection, "seed": SEED, "tasks": names, "endpoint": endpoint,
        "test_sha256": catalog["signature"]["test_sha256"], "camera": [HFOV, VFOV, list(RGB_SIZE)],
        "egosphere_size": list(ERP_SIZE), "max_steps": MAX_STEPS, "generation": GENERATION,
        "system_prompt": prompt, "image_pixels": [IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS],
        "scene_sha256": catalog["scene_sha256"] if full else {
            catalog["tasks"][name]["official"]["Filename"]:
            file_hash(dataset / catalog["tasks"][name]["official"]["image_path"]) for name in names},
    }
    # Legacy manifests retain their original full-image policy and exact resume identity.
    existing = read_json(output / "manifest.json") if (output / "manifest.json").is_file() else None
    if existing is None or "storage_mode" in existing:
        from .aprs_replay import rendering_config
        plan["storage_mode"] = "full" if save_images else "lightweight"
        plan["rendering"] = existing["rendering"] if existing else rendering_config(step)
        plan["dataset"] = str(dataset)
    if served_model and not (mac or cloud):
        plan["served_model"] = served_model
    template_sha256 = file_hash(Path(__file__).with_name("aprs_qwen3_vl.jinja"))
    if mac:
        plan.update(experiment_id="EXP011", egosphere_input="numbered_rgb", backend="lan", served_model=served_model,
                    timeout_seconds=timeout, request_seed=SEED, reference_chat_template_sha256=template_sha256,
                    sampling_sha256=catalog["sampling_sha256"])
    elif cloud:
        plan.update(backend="cloud", served_model=served_model, egosphere_input="numbered_rgb",
                    timeout_seconds=timeout, concurrency=concurrency,
                    reference_chat_template_sha256=template_sha256, sampling_sha256=catalog["sampling_sha256"])
    else:
        adapter = model / "final_adapter"
        plan.update(adapter_path=str(adapter), adapter_sha256=file_hash(adapter / "adapter_model.safetensors"),
                    chat_template_sha256=template_sha256)
    if "storage_mode" in plan and not (mac or cloud):
        identity = read_json(model / "metadata.json") if (model / "metadata.json").exists() else {}
        plan["model_identity"] = identity.get("experiment_id", "EXP008")
        plan["base_model_fingerprints"] = identity.get("base_model", {}).get("sha256", {})
        plan["adapter_config_sha256"] = file_hash(model / "final_adapter/adapter_config.json")
        plan["training_config_sha256"] = file_hash(model / "config.yaml")
    if full:
        plan.update(dataset=str(dataset), selection_sha256=catalog["signature"]["selection_sha256"],
                    action_step_deg=step, visibility_threshold=STOP_THRESHOLD, api_attempts=API_ATTEMPTS)
    if fail_fast:
        plan.update(fail_fast=True, api_attempts=1)
    if formal_mac:
        if selection != MAC or len(names) != SAMPLE_SIZE or concurrency != 1 or fail_fast:
            raise ValueError("Mac 正式评测须串行运行固定 200 条并使用连续错误暂停策略")
        for source in (MAC_PILOT, EXP008_TEST200):
            source = source.resolve()
            if output.is_relative_to(source) or source.is_relative_to(output):
                raise ValueError("Mac 正式评测输出必须独立于两条试测和 EXP008 基线")
        plan["api_attempts"] = 1
        fingerprints = validate_sources(plan, MAC_PILOT, EXP008_TEST200)
        plan.update(fingerprints, consecutive_api_error_limit=2, expected_service={
            "model": served_model, "device": "mps", "dtype": "bfloat16", "backend": "transformers-peft",
        })
    if selection == BENCHMARK:
        plan["concurrency"] = concurrency
    backend = "lan" if mac else "cloud" if cloud else "local"
    request = partial(strict_move, partial(infer_action, served_model=served_model or SERVED_MODEL,
                                            backend=backend, seed=SEED if mac else None,
                                            base_url=endpoint,
                                            timeout=timeout, strict_response=True, system_prompt=prompt,
                                            **GENERATION), step=step)
    if black_egosphere_baseline is not None:
        if (selection != BENCHMARK or output.is_relative_to(black_egosphere_baseline)
                or black_egosphere_baseline.is_relative_to(output)):
            raise ValueError("全黑 EgoSphere 需要独立于基线的 benchmark 输出目录")
        source = black_egosphere_baseline / "manifest.json"
        baseline = read_json(source)
        storage_fields = {"storage_mode", "rendering", "model_identity", "base_model_fingerprints",
                          "adapter_config_sha256", "training_config_sha256"}
        protocol = {k:v for k,v in plan.items() if k not in storage_fields}
        reference = {k:v for k,v in baseline.items() if k not in storage_fields}
        if names != baseline["tasks"][:len(names)] or {**protocol, "tasks": baseline["tasks"]} != reference:
            raise ValueError("全黑 EgoSphere 的任务顺序或推理设置与基线清单不一致")
        plan.update(experiment_id="EXP010", egosphere_input="black_rgb",
                    baseline_manifest_sha256=file_hash(source), timeout_seconds=timeout)
        request = partial(black_egosphere, request)
    cv2.setNumThreads(1)
    with lock_directory(output):
        path = output / "manifest.json"
        if path.is_file() and read_json(path) != plan:
            raise ValueError("评测设置与已有结果不一致，请另选输出目录")
        if not path.is_file():
            if any(item.name != ".lock" for item in output.iterdir()):
                raise ValueError("新评测输出目录必须为空")
            write_json(path, plan)
        tasks, tracks = {}, {}
        for name in names:
            row = catalog["tasks"][name]["official"]
            width, height = row["Img_W"], row["Img_H"]
            tasks[name] = {
                "instruction": row["Description"], "category": row["Category"],
                "small_fov_reachable": catalog["tasks"][name]["small_fov_reachable"],
                "initial_pose_deg": [row["Pt_Theta"], row["Pt_Phi"]],
                "review_image": f"panoramas/{row['Filename']}", "target_view": f"target_views/{name}.png",
                "annotation": {"box": [(row["Box_X"] % width) / width, row["Box_Y"] / height,
                                       row["Box_W"] / width, row["Box_H"] / height],
                               "center": [(row["Box_Theta"] + 180) / 360 % 1,
                                          (90 - row["Box_Phi"]) / 180]},
            }
            if full:
                continue
            result = output / "exp008" / name / "trajectory.json"
            if result.is_file():
                doc = read_json(result)
                if doc["end_reason"] != "api_error":
                    doc["metrics"] = score_track(doc, row, catalog["tasks"][name]["small_fov_reachable"])
                    if plan.get("storage_mode", "full") == "full" and not (output / tasks[name]["target_view"]).is_file():
                        panorama = load_panorama(output, dataset, row, plan["scene_sha256"][row["Filename"]],
                                                 save_images=plan.get("storage_mode", "full") == "full")
                        save_target_view(output, name, panorama, row)
                    tracks[name] = doc
        if full:
            if formal_mac:
                original = load_tracks(EXP008_TEST200, "exp008", tasks)
                pilot = load_tracks(MAC_PILOT, "exp011", {name: tasks[name] for name in names[:2]})
                reuse_pilot(output, MAC_PILOT, pilot, plan["scene_sha256"])
                write_pairs(output, "pilot_comparison", {name: original[name] for name in pilot},
                            pilot, summarize, fingerprints)
            report = run_full(
                dataset, output, model, endpoint, config, plan, tasks, catalog,
                request if fail_fast or formal_mac else partial(retry_inference, request),
                concurrency=concurrency, prepare_only=prepare_only,
            )
            if formal_mac and report["complete"]:
                write_pairs(output, "paired_comparison", original, load_tracks(output, "exp011", tasks),
                            summarize, fingerprints)
            return report
        publish(output, plan, tasks, tracks, catalog)
        if len(tracks) < len(names):
            check_adapter(endpoint, model, config)
        for name in names:
            if name in tracks:
                continue
            entry = catalog["tasks"][name]
            row = entry["official"]
            panorama = load_panorama(output, dataset, row, plan["scene_sha256"][row["Filename"]],
                                                 save_images=plan.get("storage_mode", "full") == "full")
            # Deliberately pass only policy-visible fields into the shared rollout.
            policy_task = {key: tasks[name][key] for key in ("instruction", "initial_pose_deg")}
            doc = run_track(output, "exp008", name, policy_task, panorama, MAX_STEPS, request,
                            camera=CAMERA, numbered=True,
                            save_images=plan.get("storage_mode", "full") == "full")
            doc["task"] = tasks[name]
            doc["source"] = {"dataset": str(dataset), "panorama_id": row["Filename"],
                             "panorama_sha256": plan["scene_sha256"][row["Filename"]], "official": row}
            if doc["end_reason"] == "api_error":
                raise RuntimeError(f"{name}: {doc['steps'][-1]['error']}。修复推理服务后可原目录续跑")
            doc["metrics"] = score_track(doc, row, entry["small_fov_reachable"])
            if plan.get("storage_mode", "full") == "full":
                save_target_view(output, name, panorama, row)
            write_json(output / "exp008" / name / "trajectory.json", doc)
            tracks[name] = doc
            publish(output, plan, tasks, tracks, catalog)
            m = doc["metrics"]
            print(f"{name} {row['Category']} {doc['end_reason']} {m['decisions']} steps "
                  f"visible={m['final_visible_fraction']:.1%} success={m['success']}", flush=True)
    return summarize(tracks, len(tasks))


def print_full_summary(report):
    experiment = report.get("experiment_id") or report.get("model_identity") or report.get("served_model", "EXP008")
    print(f"\n{experiment} · APRS 小 FOV 搜索阶段指标（Seek 官方指标还包含分割）")
    for category, metrics in {"ALL": next(iter(report["summaries"].values())), **report["by_category"]}.items():
        print(f"\n{category}  已评分 {metrics['completed']}/{metrics['planned']}  "
              f"待重试 {metrics['failed']}  未运行 {metrics['pending']}")
        for key, label in SEARCH_METRICS.items():
            value = metrics[key]
            if value is None:
                result = "N/A"
            elif key in ("as_search", "mean_final_angle_error_deg"):
                result = f"{value:.3f}" + ("°" if key == "mean_final_angle_error_deg" else "")
            else:
                result = f"{value:.3%}"
            print(f"  {label:<20} {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "pilot5", "test100", FULL, BENCHMARK, MAC, CLOUD))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--model", default=MODEL, type=Path)
    parser.add_argument("--plan-dir", default=OUTPUT / "plan", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--served-model", help="Mac 模型路径或云端服务模型名")
    parser.add_argument("--limit", type=int, choices=(2, 5, 10, SAMPLE_SIZE), help="Mac 或云端的任务数")
    parser.add_argument("--fail-fast", action="store_true", help="串行 Mac 评测遇到任务或 API 异常立即停止")
    parser.add_argument("--formal", action="store_true", help="Mac 正式 200 条评测，复用试测并自动生成配对报告")
    parser.add_argument("--prepare-only", action="store_true", help="校验并导入正式评测归档，随后离线退出")
    parser.add_argument("--save-images", action="store_true", help="调试：保存过程图片和全景副本")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--concurrency", type=int, default=1,
                        help="同时运行的搜索任务数，cloud 支持 1 至 8，其余批量模式支持 1 至 10")
    parser.add_argument("--task-list", type=Path, help="benchmark 的 JSON 任务 ID 清单")
    parser.add_argument("--check-only", action="store_true", help="离线校验数据和评测清单，EXP008 另校验本地模型文件")
    args = parser.parse_args()
    mac = args.mode == MAC
    cloud = args.mode == CLOUD
    full = args.mode in (FULL, BENCHMARK, MAC, CLOUD)
    if args.formal and (not mac or args.limit not in (None, SAMPLE_SIZE) or args.fail_fast or args.concurrency != 1):
        parser.error("--formal 需要串行 exp011-mac，固定 200 条并使用连续错误暂停策略")
    if args.prepare_only and (not args.formal or args.check_only):
        parser.error("--prepare-only 需要 --formal")
    if not (mac or cloud) and args.limit is not None:
        parser.error("--limit 仅适用于 exp011-mac 或 cloud")
    if not (mac or cloud) and args.served_model is not None and args.mode != BENCHMARK:
        parser.error("本地 --served-model 需要 benchmark 模式")
    if cloud and (not args.output or not args.served_model or args.limit not in (None, 5, SAMPLE_SIZE)):
        parser.error("cloud 需要独立的 --output、--served-model，并支持 --limit 5 或 200")
    if mac and args.limit == 5:
        parser.error("--limit 5 仅适用于 cloud")
    if not 1 <= args.concurrency <= (8 if cloud else 10 if full else 1):
        parser.error("并发数超出当前评测模式支持的范围")
    if args.mode == BENCHMARK:
        if not args.output or not args.task_list:
            parser.error("benchmark 需要独立的 --output 及 --task-list")
        benchmark_output = args.output.resolve()
        if benchmark_output.is_relative_to(FULL_OUTPUT) or FULL_OUTPUT.is_relative_to(benchmark_output):
            parser.error("benchmark 输出目录必须独立于正式评测目录")
    elif args.task_list:
        parser.error("--task-list 仅适用于 benchmark")
    dataset = (args.dataset or (SMALL_FOV_DATASET if full else DATASET)).resolve()
    model = args.model.resolve()
    directory = args.plan_dir.resolve()
    limit = SAMPLE_SIZE if args.formal else args.limit or (5 if cloud else 10)
    if args.formal:
        default_output = MAC_FORMAL
    else:
        default_output = OUTPUT / f"EXP011_mac_bf16_test{limit}" if mac else FULL_OUTPUT if full else OUTPUT / args.mode
    output = (args.output or default_output).resolve()
    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("请提供正数超时")
    try:
        backend = "lan" if mac else "cloud" if cloud else "local"
        endpoint, _ = _connection(backend, args.base_url if mac or cloud else
                                  args.base_url or "http://127.0.0.1:9016/v1", None)
    except ValueError as error:
        parser.error(str(error))
    if args.check_only and not full:
        parser.error("--check-only 需要 full1448、benchmark、exp011-mac 或 cloud")
    for path in ((output,) if full else (directory, output)):
        if any(path.is_relative_to(protected) or protected.is_relative_to(path) for protected in (dataset, model)):
            parser.error("评测输出必须独立于原始数据和模型目录")
    try:
        if full:
            catalog = load_full_selection(dataset)
            names = load_fixed_selection(dataset, catalog) if mac or cloud else list(catalog["tasks"])
            if cloud and limit == 5:
                names = Random(SEED).sample(names, 5)
            elif mac:
                names = names[:limit]
            if args.check_only:
                if mac or cloud:
                    print(f"已验证固定 SmallFOV 200 条清单和源全景，选中 {len(names)} 条")
                    print(json.dumps(names))
                    return
                config = verify_training(model)
                verify_model(model, config)
                check_training_overlap(model, catalog["tasks"], config=config, scene_sha256=catalog["scene_sha256"])
                model_name = read_json(model / "metadata.json").get("experiment_id", "本地")
                print(f"已验证 {len(catalog['tasks'])} 条任务、{len(catalog['scene_sha256'])} 张全景和 {model_name} 本地模型")
                print(json.dumps(Counter(t["official"]["Category"] for t in catalog["tasks"].values()),
                                 ensure_ascii=False))
                return
            if args.mode == BENCHMARK:
                names = read_json(args.task_list)
                if (not isinstance(names, list) or not names or any(
                    not isinstance(name, str) or name not in catalog["tasks"] for name in names
                ) or len(names) != len(set(names))):
                    raise ValueError("benchmark 清单须为有效且各不相同的入选任务 ID")
            report = run(dataset, output, model, endpoint, args.mode, catalog, {args.mode: names}, args.timeout,
                         concurrency=args.concurrency, served_model=args.served_model or (MAC_MODEL if mac else None),
                         save_images=args.save_images,
                         fail_fast=args.fail_fast, formal_mac=args.formal, prepare_only=args.prepare_only)
            print_full_summary(report)
            for filename in ("summary.json", "summary.csv", "index.html"):
                print(output / filename)
            if not report["complete"] and not args.prepare_only:
                parser.exit(1, "仍有未评分任务，原命令可续跑。\n")
            return
        with lock_directory(directory):
            catalog = source_tasks(dataset, directory)
            selection = make_selection(catalog, directory)
        if args.mode == "prepare":
            print(json.dumps(catalog["statistics"], ensure_ascii=False, indent=2))
            print(directory / "selection.json")
        else:
            print(json.dumps(run(dataset, output, model, endpoint, args.mode, catalog, selection, args.timeout, save_images=args.save_images),
                             ensure_ascii=False, indent=2))
            print(output / "index.html")
    except KeyboardInterrupt:
        if full:
            parser.exit(130, "\n评测中断。使用原命令继续未评分任务。\n")
        raise
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, requests.RequestException) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
