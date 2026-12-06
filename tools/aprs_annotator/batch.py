"""Build flat paired-view samples from calibrated Insta360 INSP photographs."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import cached_property
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import cv2
import numpy as np
from PIL import Image

from configs.paths import ROOT
from data_builder.aprs_search import request_once
from data_builder.teacher import lock_directory, read_attempts, remote_connection, write_attempt
from models.client import _session

from . import build_dataset as base
from .insp import UP, imu_leveling, stitch, stitch_maps
from .leveling import save_leveled_erp
from .session import write_json

DEFAULT_OUTPUT = Path("/home/xiaofeng/datasets/dog_dataset")
DEFAULT_CALIBRATION = ROOT / "configs/insta360_one2_imu.json"
CAMERA = base.camera_config(base.HFOV, base.VFOV, *base.RGB_SIZE, 1)
SAMPLE_FILES = ("panorama.png", "initial_rgb.jpg", "final_rgb.jpg", "prompt.txt", "meta.json")
SAMPLE_NAME = re.compile(r"sample_(\d{6,})")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_calibration(data):
    config = json.loads(data)
    matrix = np.asarray(config["imu_to_erp"])
    hull = np.asarray(config["pose_hull_yz_over_negative_x"], dtype=np.float32)
    lenses = np.asarray(config["lens_parameters"])
    if (config["schema_version"] != 1 or config["size"] != [6080, 3040]
            or matrix.shape != (3, 3) or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(matrix), 1) or lenses.shape != (2, 9)
            or not np.isfinite(lenses).all() or hull.ndim != 2 or hull.shape[1] != 2
            or not np.isfinite(hull).all() or not cv2.isContourConvex(hull)
            or config["stable"]["min_samples"] < 2 or config["stable"]["window_ms"] < 1):
        raise ValueError("不支持的 IMU 标定配置")
    return config


def make_request(stack, args, endpoint, size):
    connection = None

    def request(panorama, journal):
        nonlocal connection
        if connection is None:
            config = args.api_config
            if config is None and base.TOKEN_PLAN_CONFIG.is_file():
                config = base.TOKEN_PLAN_CONFIG
            url, key = remote_connection(config, endpoint)
            connection = stack.enter_context(_session(key)), url, key
        body = base.request_body(panorama, args.model)
        for retry in range(args.retries + 1):
            path = journal.with_name(f"{int(journal.stem) + retry:06d}.json")
            write_attempt(path, {"model": args.model, "requested": True, "usage": None,
                                 "elapsed_seconds": None, "status": "in_progress"}, None)
            print(f"  教师请求 {retry + 1}/{args.retries + 1}", flush=True)
            record, raw = request_once(*connection, body, args.timeout)
            if "error" not in record:
                try:
                    base.parse_targets(record["analysis"], *size)
                except (ValueError, TypeError):
                    record.update(error="教师响应的目标 JSON 格式无效", retryable=True)
            record.pop("analysis", None)
            record["status"] = "failed" if "error" in record else "received"
            write_attempt(path, record, raw)
            usage = (record["usage"] or {}).get("total_tokens", "未报告")
            print(f"  教师耗时 {record['elapsed_seconds']} 秒 · Token {usage}"
                  + (f" · {record['error']}" if "error" in record else ""), flush=True)
            if not record.get("retryable") or retry == args.retries:
                return {"record": record, "raw": raw}
            sleep(min(3 * 2 ** retry, 30))
    return request


def sample_complete(folder, panorama):
    return all((folder / name).is_file() for name in SAMPLE_FILES) and (
        (folder / "panorama.png").samefile(panorama))


class Exports:
    def __init__(self, output, calibration, calibration_hash):
        self.output = output
        self.calibration = calibration
        self.calibration_hash = calibration_hash
        names = {path.name for path in (output / "samples").iterdir()}
        for manifest in (output / "panoramas").glob("*/export.json"):
            names.update(row["sample_id"] for row in read_json(manifest)["retained"])
        self.next_id = max((int(match[1]) for name in names if (match := SAMPLE_NAME.fullmatch(name))), default=0) + 1

    @cached_property
    def maps(self):
        return stitch_maps(self.calibration)

    def level(self, directory, data, digest):
        path = directory / "leveling.json"
        panorama = directory / "panorama.png"
        if path.is_file() and panorama.is_file():
            return panorama, read_json(path)
        report = imu_leveling(data, self.calibration)
        rotation = np.asarray(report["old_to_leveled_rotation_matrix"])
        if not np.allclose(rotation @ report["fitted_scene_up_original"], UP, atol=1e-8):
            raise ValueError("IMU 校正矩阵无法对齐竖直方向")
        erp = stitch(data, self.calibration["size"], *self.maps)
        save_leveled_erp(erp, rotation, panorama)
        report.update(source_sha256=digest, calibration_sha256=self.calibration_hash,
                      calibration_scope=self.calibration["scope"])
        write_json(path, report)
        return panorama, report

    def export(self, directory, panorama, image, annotation, metadata):
        path = directory / "export.json"
        height, width = image.shape[:2]
        if path.is_file():
            plan = read_json(path)
        else:
            accepted, filtered = base.filter_targets(annotation, width, height, CAMERA, base.MIN_VISIBLE_RATIO)
            retained = [{"sample_id": f"sample_{self.next_id + i:06d}", "target_id": target["id"], "ratio": ratio}
                        for i, (target, ratio) in enumerate(accepted)]
            plan = {"retained": retained, "filtered": filtered}
            # Reserve IDs before rendering so interruption preserves every target's number.
            write_json(path, plan)
            self.next_id += len(retained)
        targets = {target["id"]: target for target in annotation["targets"]}
        initial_rgb = None
        for sample in plan["retained"]:
            name = sample["sample_id"]
            if not SAMPLE_NAME.fullmatch(name):
                raise ValueError("样本编号无效")
            folder = self.output / "samples" / name
            if sample_complete(folder, panorama):
                continue
            if initial_rgb is None:
                initial_rgb = base.rgb_jpeg(image, 0, 0, CAMERA)
            with TemporaryDirectory(prefix=".render-", dir=self.output / "samples") as temporary:
                staged = Path(temporary)
                os.link(panorama, staged / "panorama.png")
                base.write_view_pair(staged, image, targets[sample["target_id"]], sample["ratio"],
                                     CAMERA, initial_rgb, {**metadata, "sample_id": name})
                if folder.exists():
                    for filename in SAMPLE_FILES:
                        (staged / filename).replace(folder / filename)
                else:
                    staged.rename(folder)
        return plan


def process(path, output, exports, request, run_usage, current):
    start = perf_counter()
    key = sha256(os.fsencode(path)).hexdigest()
    result = {"source": str(path), "status": "failed", "candidates": 0, "retained": 0,
              "filtered": 0, "filter_reasons": {}}
    annotation_dir = None
    old_attempts = 0
    stage = "read_source"
    try:
        data = path.read_bytes()
        key = sha256(data).hexdigest()
        if key in current:
            print("  原始文件内容重复，沿用本次已处理的样本", flush=True)
            return key, None
        result["source_sha256"] = key
        stage = "imu_leveling_and_stitching"
        directory = output / "panoramas" / key
        directory.mkdir(exist_ok=True)
        panorama, correction = exports.level(directory, data, key)
        result["tilt_deg"] = correction["tilt_deg"]
        print(f"  IMU 校正 {correction['tilt_deg']:.3f}° · 稳定采样 {correction['selected_samples']}", flush=True)
        stage = "teacher_annotation"
        annotation_dir = output / "annotations" / key
        (annotation_dir / "attempts").mkdir(parents=True, exist_ok=True)
        attempts = read_attempts(annotation_dir)
        old_attempts = len(attempts)
        with Image.open(panorama) as image:
            pixels = np.asarray(image.convert("RGB"))
        annotation = base.cached_annotations(annotation_dir, *exports.calibration["size"], attempts, request, pixels)
        result["candidates"] = len(annotation["targets"]) + len(annotation["rejected"])
        result["annotation_reused"] = len(attempts) == old_attempts
        reasons = Counter(item["reason"] for item in annotation["rejected"])
        result.update(filtered=sum(reasons.values()), filter_reasons=dict(reasons))
        print(f"  候选目标 {result['candidates']}" + (" · 复用标注" if result["annotation_reused"] else ""), flush=True)
        metadata = {"source_image": str(path), "image_name": path.name, "source_sha256": key,
                    "panorama_path": str(panorama), "teacher_model": annotation["model"],
                    "min_visible_ratio": base.MIN_VISIBLE_RATIO, "correction": correction}
        stage = "sample_export"
        plan = exports.export(directory, panorama, pixels, annotation, metadata)
        reasons.update(item["reason"] for item in plan["filtered"])
        samples = [row["sample_id"] for row in plan["retained"]]
        result.update(status="completed", samples=samples, retained=len(samples), filtered=sum(reasons.values()),
                      filter_reasons=dict(reasons))
    except (OSError, ValueError, TypeError, KeyError, cv2.error, Image.DecompressionBombError) as error:
        result.update(error=str(error), failure_stage=stage)
    attempts = read_attempts(annotation_dir) if annotation_dir else []
    run_usage.extend(attempts[old_attempts:])
    result.update(base.usage_summary(attempts), elapsed_seconds=round(perf_counter() - start, 3))
    failure = output / "failed" / f"{key}.json"
    if result["status"] == "completed":
        failure.unlink(missing_ok=True)
    else:
        write_json(failure, result)
        print(f"  异常 {result['error']}", flush=True)
    return key, result


def write_summary(path, prior, current, run_usage, start):
    records = list(prior.values())
    usage = sum((Counter(row["usage"]) for row in records), Counter())
    summary = {"elapsed_seconds": round(perf_counter() - start, 3), "processed_images": len(records),
               "successful_images": sum(row["status"] == "completed" for row in records),
               "failed_images": sum(row["status"] == "failed" for row in records),
               **{key: sum(row[key] for row in records) for key in ("candidates", "retained", "filtered")},
               "usage": {key: usage[key] for key in base.TOKEN_FIELDS},
               "this_run": {"processed_images": len(current),
                            "failed_images": sum(row["status"] == "failed" for row in current.values()),
                            **base.usage_summary(run_usage)},
               "images": prior}
    write_json(path, summary)
    return summary


def run(args):
    start = perf_counter()
    source, output = args.input.resolve(strict=True), args.output.resolve()
    if output.is_relative_to(source):
        raise ValueError("输出目录不能位于 INSP 输入目录内")
    images = sorted(path for path in source.iterdir()
                    if path.suffix.lower() == ".insp" and path.is_file() and not path.is_symlink())
    if args.limit:
        images = images[:args.limit]
    if not images:
        raise ValueError(f"没有可处理的 INSP 文件（{source}）")
    config = args.imu_config.read_bytes()
    calibration = read_calibration(config)
    calibration_hash = sha256(config).hexdigest()
    endpoint = args.base_url or base.TOKEN_PLAN_URL
    settings = {"schema_version": 1, "input": str(source), "camera": CAMERA, "model": args.model,
                "min_visible_ratio": base.MIN_VISIBLE_RATIO, "teacher_endpoint": endpoint,
                "calibration_sha256": calibration_hash, "prompt_sha256": sha256(base.PROMPT.encode()).hexdigest()}
    folders = ("samples", "panoramas", "annotations", "failed")
    for name in (*folders, ".lock", "config.json", "summary.json"):
        path = output / name
        if path.is_symlink() or source.is_relative_to(path):
            raise ValueError(f"输出路径与输入冲突或为符号链接（{path}）")
    with lock_directory(output), ExitStack() as stack:
        config_path = output / "config.json"
        if config_path.is_file():
            if read_json(config_path) != settings:
                raise ValueError("输出目录的输入、标定或模型配置已变化，请使用匹配的配置或新输出目录")
        else:
            if any((output / name).exists() and any((output / name).iterdir()) for name in folders):
                raise ValueError("输出目录已经含有其他构建结果，请使用新的输出目录")
            write_json(config_path, settings)
        for name in folders:
            (output / name).mkdir(exist_ok=True)
        summary_path = output / "summary.json"
        prior = read_json(summary_path)["images"] if summary_path.is_file() else {}
        current, run_usage = {}, []
        exports = Exports(output, calibration, calibration_hash)
        request = make_request(stack, args, endpoint, calibration["size"])
        for index, image in enumerate(images, 1):
            print(f"[{index}/{len(images)}] {image.name}", flush=True)
            key, result = process(image, output, exports, request, run_usage, current)
            if result is None:
                continue
            prior[key] = current[key] = result
            summary = write_summary(summary_path, prior, current, run_usage, start)
            print(f"  候选 {result['candidates']} · 保留 {result['retained']} · 过滤 {result['filtered']}"
                  f" · 耗时 {result['elapsed_seconds']:.2f} 秒"
                  f" · 本次累计 Token {summary['this_run']['usage']['total_tokens']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--dataset", type=Path, default=DEFAULT_OUTPUT / "ori")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--imu-config", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--limit", type=int, default=0, help="只处理排序后的前 N 张，0 表示全部")
    parser.add_argument("--api-config", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--model", default=base.DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--retries", type=int, default=2, help="可重试错误的额外尝试次数")
    args = parser.parse_args()
    args.model = args.model.strip()
    if (args.limit < 0 or args.retries < 0 or not math.isfinite(args.timeout)
            or args.timeout <= 0 or not args.model):
        parser.error("无效的处理数量、模型、超时或重试次数")
    try:
        summary = run(args)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print("已中断。重新运行相同命令会复用已保存的中间结果。", flush=True)
        return 130
    print(args.output.resolve() / "summary.json")
    return int(summary["this_run"]["failed_images"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
