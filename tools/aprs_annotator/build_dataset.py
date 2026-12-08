"""Build a local ERP dataset from teacher annotations and paired PTZ views."""

import argparse
import base64
import json
import math
import re
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from configs.paths import ROOT
from data_builder.aprs_search import parse_json, request_once, response_text
from data_builder.teacher import accumulate, lock_directory, read_attempts, remote_connection, write_attempt
from memory.projection import erp_pixel_to_angles, erp_to_perspective
from models.client import _session

from .geometry import HFOV, RGB_SIZE, VFOV, box_visibility
from .leveling import read_rotation, save_leveled_erp
from .session import write_json

DEFAULT_MODEL = "qwen4-max"
TOKEN_PLAN_URL = "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
TOKEN_PLAN_CONFIG = ROOT / "configs/token_plan.local.json"
MIN_VISIBLE_RATIO = 0.80
TOKEN_FIELDS = ("requests", "responses_with_usage", "requests_without_usage",
                "input_tokens", "output_tokens", "total_tokens", "reasoning_tokens")
IMAGE_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}

BOX_SCALE = 1000
MIN_TARGETS, MAX_TARGETS = 15, 20
KINDS = ("salient", "spatial", "small")
SIZES = ("small", "medium", "large")
PROMPT = """Inspect the entire 360-degree equirectangular panorama, including both edges.
Propose 15 to 20 distinct, actually visible object instances worth searching for. If there are
fewer reliably identifiable objects, return fewer instead of inventing targets. Distribute
them across directions and include a mix of salient objects, objects uniquely identifiable
by their spatial relationship to another visible object, and small but recognizable objects.
Do not select broad background regions or duplicate the same instance. Fit each box tightly
to the visible object. Do not guess hidden extent. For a target spanning the left/right
seam, use x_min > x_max to represent a single wrapping box.

Return just one JSON object, without Markdown, in this form:
{"targets":[{"category":"狗","description":"找到长椅下方的棕色小狗",
"bbox_norm_xyxy":[210,340,244,390],"size_category":"small","target_kind":"spatial",
"related_objects":[{"object":"长椅","relation":"目标在长椅下方"}]}]}

Write category, description, object and relation in Simplified Chinese. The description is
a standalone search instruction using visible appearance or an unambiguous spatial cue.
Prefer distinctive attributes such as color, shape, material or markings and relationships
to named visible objects. Avoid referring to the left or right side of the panorama, image
coordinates, the seam, or the camera orientation. Object-relative directions are fine
when the reference object is clear.
bbox_norm_xyxy is [x_min,y_min,x_max,y_max], normalized independently to [0,1000] over the
whole input image, origin at the top left. Choose size_category from small, medium, large
based on apparent size in the scene. Choose target_kind from salient, spatial, small for the
primary reason to select it. For spatial targets, include at least one visible reference
object and describe the target's relation to it. Use [] when there is no relevant reference."""


def request_body(panorama, model):
    # Keep the full image extent. Limit only the upload resolution, never the projection source.
    height, width = panorama.shape[:2]
    upload = panorama if width <= 6080 else cv2.resize(panorama, (6080, 3040), interpolation=cv2.INTER_AREA)
    encoded = BytesIO()
    Image.fromarray(upload).save(encoded, format="JPEG", quality=95)
    url = "data:image/jpeg;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
    return {"model": model, "enable_thinking": True, "input": [{"role": "user", "content": [
        {"type": "input_text", "text": PROMPT},
        {"type": "input_image", "image_url": url},
    ]}]}


def text_field(item, key):
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"缺少有效的 {key}")
    return value.strip()


def pixel_box_geometry(box, width, height):
    """Describe a pixel box whose exclusive right edge may wrap past the ERP width."""
    left, top, right, bottom = box
    segments = [[left, top, min(right, width), bottom], [0, top, right - width, bottom]]
    center = [(left + right) / 2, (top + bottom) / 2]
    yaw, pitch = erp_pixel_to_angles(*center, width, height)
    return {"bbox_xyxy": box, "bbox_center_xy": center,
            "bbox_pixel_xyxy_segments": [segment for segment in segments if segment[0] < segment[2]],
            "center": {"yaw_deg": yaw, "pitch_deg": pitch}}


def normalized_pixel_box(box, width, height):
    if (not isinstance(box, list) or len(box) != 4
            or not all(type(value) in (int, float) and 0 <= value <= BOX_SCALE for value in box)):
        raise ValueError("归一化 BBox 必须包含四个 [0,1000] 坐标")
    left, top, right, bottom = box
    wraps = left > right
    if top >= bottom or left == right or (left == BOX_SCALE and right == 0):
        raise ValueError("目标框无面积")
    # Unwrap the right edge for the center calculation, then divide at the ERP seam.
    x0 = left * width / BOX_SCALE
    x1 = (right + BOX_SCALE * wraps) * width / BOX_SCALE
    y0, y1 = (value * height / BOX_SCALE for value in (top, bottom))
    left_px, top_px, right_px, bottom_px = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    # Pixel XYXY boxes use exclusive right/bottom edges.
    # A box starting exactly on the seam may occupy only the left side.
    if left_px == width:
        left_px, right_px = 0, right_px - width
    right_px = min(right_px, left_px + width)
    return [left_px, top_px, right_px, bottom_px]


def target_annotation(target, width, height):
    if not isinstance(target, dict):
        raise ValueError("候选目标必须为对象")
    kind, size = target.get("target_kind"), target.get("size_category")
    if kind not in KINDS or size not in SIZES:
        raise ValueError("目标种类或大小类别无效")
    relations = target.get("related_objects")
    if (not isinstance(relations, list) or any(not isinstance(item, dict) for item in relations)
            or (kind == "spatial" and not relations)):
        raise ValueError("空间关联物体格式无效")
    related = [{"object": text_field(item, "object"), "relation": text_field(item, "relation")}
               for item in relations]
    box = target.get("bbox_norm_xyxy")
    pixel_box = normalized_pixel_box(box, width, height)
    return {
        "category": text_field(target, "category"), "description": text_field(target, "description"),
        "size_category": size, "target_kind": kind, "related_objects": related,
        "bbox_norm_xyxy": box, "bbox_wraps_seam": box[0] > box[2],
        **pixel_box_geometry(pixel_box, width, height),
    }


def parse_targets(text, width, height):
    reply = parse_json(text)
    if not isinstance(reply, dict) or not isinstance(reply.get("targets"), list):
        raise ValueError("返回值必须是包含 targets 数组的 JSON 对象")
    targets, rejected, seen = [], [], set()
    for index, item in enumerate(reply["targets"], 1):
        try:
            if len(targets) == MAX_TARGETS:
                raise ValueError("超过候选目标数量上限")
            target = target_annotation(item, width, height)
            identity = (target["category"], tuple(map(tuple, target["bbox_pixel_xyxy_segments"])))
            duplicate = False
            for previous in targets:
                intersection = sum(max(0, min(a[2], b[2])-max(a[0], b[0])) *
                                   max(0, min(a[3], b[3])-max(a[1], b[1]))
                                   for a in target['bbox_pixel_xyxy_segments']
                                   for b in previous['bbox_pixel_xyxy_segments'])
                areas = [sum((b[2]-b[0])*(b[3]-b[1]) for b in t['bbox_pixel_xyxy_segments'])
                         for t in (target, previous)]
                if intersection / (sum(areas)-intersection) > .85:
                    duplicate = True
            if identity in seen or duplicate:
                raise ValueError("同类别及像素框重复")
        except ValueError as error:
            rejected.append({"response_index": index, "reason": str(error)})
            continue
        seen.add(identity)
        targets.append({"id": len(targets) + 1, "response_index": index, **target})
    return targets, rejected


def cached_annotations(directory, width, height, attempts, request, panorama):
    path = directory / "annotations.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))

    # Recover a usable response if the run stopped before saving parsed annotations.
    for attempt in reversed(attempts):
        if attempt["record"]["status"] == "received":
            try:
                targets, rejected = parse_targets(response_text(json.loads(attempt["raw"])), width, height)
            except (KeyError, TypeError, ValueError):
                continue
            break
    else:
        journal = directory / "attempts" / f"{len(attempts) + 1:06d}.json"
        attempt = request(panorama, journal)
        attempts.append(attempt)
        record = attempt["record"]
        if record.get("error"):
            raise ValueError(record["error"])
        targets, rejected = parse_targets(response_text(json.loads(attempt["raw"])), width, height)

    annotation = {"image_size": [width, height], "bbox_normalization": BOX_SCALE,
                  "model": attempt["record"]["model"], "targets": targets, "rejected": rejected}
    write_json(path, annotation)
    return annotation


def rgb_jpeg(panorama, yaw, pitch, camera):
    rgb, _, _ = erp_to_perspective(panorama, yaw, pitch, *camera["rgb_size"],
                                   camera["hfov_deg"], camera["vfov_deg"])
    encoded = BytesIO()
    Image.fromarray(rgb).save(encoded, format="JPEG", quality=95)
    return encoded.getvalue()


def filter_targets(annotation, width, height, camera, threshold):
    retained, filtered = [], []
    for target in annotation["targets"]:
        x1, y1, x2, y2 = target["bbox_xyxy"]
        yaw, pitch = target["center"]["yaw_deg"], target["center"]["pitch_deg"]
        ratio = box_visibility({"Img_W": width, "Img_H": height, "Box_X": x1, "Box_Y": y1,
                                "Box_W": x2 - x1, "Box_H": y2 - y1}, yaw, pitch,
                               hfov=camera["hfov_deg"], vfov=camera["vfov_deg"])
        if ratio < threshold:
            filtered.append({"id": target["id"], "category": target["category"],
                             "reason": "visible_ratio_below_threshold", "visible_ratio_at_final": ratio})
        else:
            retained.append((target, ratio))
    return retained, filtered


def write_view_pair(folder, panorama, target, ratio, camera, initial_rgb, metadata):
    height, width = panorama.shape[:2]
    yaw, pitch = target["center"]["yaw_deg"], target["center"]["pitch_deg"]
    (folder / "initial_rgb.jpg").write_bytes(initial_rgb)
    (folder / "final_rgb.jpg").write_bytes(rgb_jpeg(panorama, yaw, pitch, camera))
    (folder / "prompt.txt").write_text(target["description"] + "\n", encoding="utf-8")
    write_json(folder / "meta.json", {
        **target, **metadata, "panorama_size": [width, height], "initial_yaw_deg": 0.0,
        "initial_pitch_deg": 0.0, "final_yaw_deg": yaw, "final_pitch_deg": pitch,
        "visible_ratio_at_final": ratio, **camera, "HFOV": camera["hfov_deg"], "VFOV": camera["vfov_deg"],
        "rgb_width": camera["rgb_size"][0], "rgb_height": camera["rgb_size"][1],
    })


def export_views(panorama, source, annotation, directory, camera, threshold, leveled_path=None):
    destination = directory / "samples"
    settings = {"camera": camera, "min_visible_ratio": threshold}
    manifest = destination / "export.json"
    if manifest.is_file():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if (previous["settings"] == settings and all(
                (destination / sample / filename).is_file() for sample in previous["samples"]
                for filename in ("initial_rgb.jpg", "final_rgb.jpg", "prompt.txt", "meta.json"))):
            return previous, True

    height, width = panorama.shape[:2]
    provenance = {"source_image": str(source), "panorama_path": str(leveled_path or source)}
    if leveled_path is not None:
        provenance["leveled_erp_path"] = str(leveled_path)
    accepted, filtered = filter_targets(annotation, width, height, camera, threshold)
    initial_rgb = rgb_jpeg(panorama, 0, 0, camera) if accepted else None
    retained = []
    with TemporaryDirectory(prefix=".render-", dir=directory) as temporary:
        staging = Path(temporary) / "samples"
        staging.mkdir()
        for target, ratio in accepted:
            name = re.sub(r"[^\w-]+", "_", target["category"]).strip("_")[:40] or "target"
            folder = staging / f"{target['id']:02d}_{name}"
            folder.mkdir()
            write_view_pair(folder, panorama, target, ratio, camera, initial_rgb,
                            {"sample_id": target["id"], "image_name": source.name, **provenance})
            retained.append(folder.name)

        report = {"settings": settings, "samples": retained, "filtered": filtered}
        write_json(staging / "export.json", report)
        previous_path = Path(temporary) / "previous"
        if destination.exists():
            destination.rename(previous_path)
        try:
            staging.rename(destination)
        except OSError:
            if previous_path.exists():
                previous_path.rename(destination)
            raise
    return report, False


def usage_summary(attempts):
    counts = Counter(dict.fromkeys(TOKEN_FIELDS, 0))
    for attempt in attempts:
        accumulate(counts, attempt["record"])
    return {"usage": dict(counts), "api_elapsed_seconds": round(sum(
        attempt["record"]["elapsed_seconds"] or 0 for attempt in attempts), 3)}


def process_image(path, directory, camera, threshold, request, leveling_report=None):
    start = perf_counter()
    result = {"image": path.name, "status": "failed", "candidates": 0, "valid_candidates": 0, "retained": 0,
              "filtered": 0, "filter_reasons": {}}
    attempts = []
    existing = 0
    try:
        attempts = read_attempts(directory)
        existing = len(attempts)
        data = path.read_bytes()
        fingerprint = {"sha256": sha256(data).hexdigest()}
        rotation = None
        if leveling_report is not None:
            rotation = read_rotation(leveling_report, fingerprint["sha256"])
            fingerprint["old_to_leveled_rotation_matrix"] = rotation.tolist()
        source = directory / "source.json"
        if source.is_file() and json.loads(source.read_text(encoding="utf-8")) != fingerprint:
            raise ValueError("原图内容或球面校正设置已变化，请使用新的输出目录")
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if (image.format != IMAGE_FORMATS[path.suffix.lower()] or width != height * 2
                    or image.getexif().get(274, 1) != 1):
                raise ValueError("需要方向正常、宽高比为 2:1 且扩展名与实际格式一致的 ERP 图片")
            panorama = np.asarray(image.convert("RGB"))
        if not source.is_file():
            directory.mkdir(exist_ok=True)
            write_json(source, fingerprint)

        leveled_path = None
        if rotation is not None:
            leveled_path = directory / "leveled_erp.png"
            if not leveled_path.is_file():
                save_leveled_erp(panorama, rotation, leveled_path)
            with Image.open(leveled_path) as leveled:
                if leveled.size != (width, height) or leveled.mode != "RGB":
                    raise ValueError("校正 ERP 的分辨率或色彩模式与原图不一致")
                panorama = np.asarray(leveled)
            result.update(source_image=str(path), leveled_erp_path=str(leveled_path))

        annotation = cached_annotations(directory, width, height, attempts, request, panorama)
        rejected = annotation["rejected"]
        result.update(model=annotation["model"], annotation_reused=len(attempts) == existing,
                      candidates=len(annotation["targets"]) + len(rejected), valid_candidates=len(annotation["targets"]),
                      filtered=len(rejected), filter_reasons=dict(Counter(item["reason"] for item in rejected)))
        report, reused = export_views(panorama, path, annotation, directory, camera, threshold, leveled_path)
        filtered = Counter(result["filter_reasons"])
        filtered.update(item["reason"] for item in report["filtered"])
        result.update(status="completed", retained=len(report["samples"]), filtered=sum(filtered.values()),
                      filter_reasons=dict(filtered), export_reused=reused)
        print(f"{path.name}: 候选 {result['candidates']}，保留 {result['retained']}，过滤 {result['filtered']}", flush=True)
    except (OSError, ValueError, KeyError, TypeError, Image.DecompressionBombError, cv2.error) as error:
        result["error"] = str(error)
        print(f"{path.name}: {error}", flush=True)
    result.update(usage_summary(attempts), elapsed_seconds=round(perf_counter() - start, 3))
    return result, attempts, attempts[existing:]


def build_dataset(dataset, output, camera, threshold, *, model, api_config, base_url, timeout,
                  single_image=None, leveling_report=None):
    if dataset.is_relative_to(output) or output.is_relative_to(dataset):
        raise ValueError("原图与输出必须分开存放")
    if leveling_report is not None and single_image is None:
        raise ValueError("球面校正报告须配合 --image 指定单张原图")
    candidates = [single_image] if single_image is not None else dataset.iterdir()
    images = sorted(path for path in candidates if path.suffix.lower() in IMAGE_FORMATS
                    and path.is_file() and path.resolve().parent == dataset)
    if not images:
        raise ValueError(f"未找到 JPG、JPEG 或 PNG 图片：{dataset}")

    start = perf_counter()
    with lock_directory(output), ExitStack() as stack:
        origin = output / "source.json"
        info = {"dataset": str(dataset)}
        if single_image is not None:
            info["image"] = str(single_image)
        if origin.exists():
            if json.loads(origin.read_text(encoding="utf-8")) != info:
                raise ValueError("输出目录已关联到其他原图目录")
        elif any(path.name != ".lock" for path in output.iterdir()):
            raise ValueError("请选择空的输出目录")
        else:
            write_json(origin, info)
        panoramas = output / "panoramas"
        panoramas.mkdir(exist_ok=True)
        connection = None

        def request(panorama, journal):
            nonlocal connection
            if connection is None:
                endpoint, key = remote_connection(api_config or TOKEN_PLAN_CONFIG, base_url or TOKEN_PLAN_URL)
                connection = (stack.enter_context(_session(key)), endpoint, key)
            body = request_body(panorama, model)
            journal.parent.mkdir(exist_ok=True)
            pending = {"model": model, "requested": True, "usage": None, "elapsed_seconds": None,
                       "status": "in_progress"}
            write_attempt(journal, pending, None)
            print(f"请求教师标注 {journal.parent.parent.name}", flush=True)
            record, raw = request_once(*connection, body, timeout)
            record.pop("analysis", None)
            record["status"] = "failed" if "error" in record else "received"
            write_attempt(journal, record, raw)
            return {"record": record, "raw": raw}

        results, all_attempts, current_attempts = [], [], []
        for path in images:
            result, attempts, new_attempts = process_image(
                path, panoramas / path.name, camera, threshold, request, leveling_report)
            results.append(result)
            all_attempts.extend({"record": item["record"]} for item in attempts)
            current_attempts.extend({"record": item["record"]} for item in new_attempts)

        summary = {
            "dataset": str(dataset), "requested_model": model, "camera": camera, "min_visible_ratio": threshold,
            "candidate_goal": [MIN_TARGETS, MAX_TARGETS], "elapsed_seconds": round(perf_counter() - start, 3),
            "completed_images": sum(result["status"] == "completed" for result in results),
            "failed_images": sum(result["status"] == "failed" for result in results),
            **{field: sum(result[field] for result in results)
               for field in ("candidates", "valid_candidates", "retained", "filtered")},
            "filter_reasons": dict(sum((Counter(result["filter_reasons"]) for result in results), Counter())),
            **usage_summary(all_attempts), "this_run": usage_summary(current_attempts), "images": results,
        }
        write_json(output / "summary.json", summary)
    return summary


def camera_config(hfov, vfov, width, height, zoom):
    if not (0 < hfov < 180 and 0 < vfov < 180 and width > 0 and height > 0 and math.isfinite(zoom) and zoom > 0):
        raise ValueError("FOV 必须在 (0°, 180°) 内，RGB 尺寸和 Zoom 必须为正数")
    angles = [math.degrees(2 * math.atan(math.tan(math.radians(fov / 2)) / zoom))
              if zoom != 1 else fov for fov in (hfov, vfov)]
    if not all(0 < angle < 180 for angle in angles):
        raise ValueError("Zoom 超出可用范围")
    return {"hfov_deg": angles[0], "vfov_deg": angles[1], "base_hfov_deg": hfov, "base_vfov_deg": vfov,
            "rgb_size": [width, height], "zoom": zoom}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", type=Path, help="原始全景图目录")
    inputs.add_argument("--image", type=Path, help="单张原始 ERP 图片")
    parser.add_argument("--leveling-report", type=Path, help="与 --image 对应的球面校正测量 JSON")
    parser.add_argument("--output", type=Path, required=True, help="独立的输出目录")
    parser.add_argument("--api-config", type=Path, help="默认读取 configs/token_plan.local.json")
    parser.add_argument("--base-url", help="默认使用百炼 Token Plan 的 HTTPS API 地址")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--hfov", type=float, default=HFOV)
    parser.add_argument("--vfov", type=float, default=VFOV)
    parser.add_argument("--rgb-width", type=int, default=RGB_SIZE[0])
    parser.add_argument("--rgb-height", type=int, default=RGB_SIZE[1])
    parser.add_argument("--zoom", type=float, default=1.0, help="固定光学倍率，按倍率缩放焦距")
    parser.add_argument("--min-visible-ratio", type=float, default=MIN_VISIBLE_RATIO)
    args = parser.parse_args()
    try:
        camera = camera_config(args.hfov, args.vfov, args.rgb_width, args.rgb_height, args.zoom)
        if (not 0 <= args.min_visible_ratio <= 1 or not args.model.strip()
                or not math.isfinite(args.timeout) or args.timeout <= 0):
            raise ValueError("需要有效的可见比例、模型名和超时")
        # The input folder is user supplied. Large panoramas use native pixels for projection.
        Image.MAX_IMAGE_PIXELS = None
        output = args.output.resolve()
        image = args.image.resolve() if args.image else None
        dataset = image.parent if image else args.dataset.resolve()
        summary = build_dataset(dataset, output, camera, args.min_visible_ratio,
                                model=args.model.strip(), api_config=args.api_config,
                                base_url=args.base_url, timeout=args.timeout,
                                single_image=image, leveling_report=args.leveling_report)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(output / "summary.json")
    return int(summary["failed_images"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
