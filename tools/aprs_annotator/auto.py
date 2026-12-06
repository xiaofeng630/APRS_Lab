"""Generate candidate targets for human review from two local ERP panoramas."""

import argparse
import base64
import math
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_builder.aprs_search import parse_json, request_once
from data_builder.aprs_trajectories import DEFAULT_MODEL
from data_builder.teacher import accumulate, remote_connection, write_attempt
from memory.projection import erp_pixel_to_angles, erp_to_perspective
from models.client import _session

from .geometry import HFOV, RGB_SIZE, VFOV
from .session import write_json

DATASET = Path("/home/xiaofeng/datasets/dog_dataset")
BOX_SCALE = 1000
MIN_TARGETS, MAX_TARGETS = 15, 20
KINDS = ("salient", "spatial", "small")
SIZES = ("small", "medium", "large")
CAMERA = {"hfov_deg": HFOV, "vfov_deg": VFOV, "rgb_size": RGB_SIZE}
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
Do not mention image coordinates, the seam, or the camera orientation in the instruction.
bbox_norm_xyxy is [x_min,y_min,x_max,y_max], normalized independently to [0,1000] over the
whole input image, origin at the top left. Choose size_category from small, medium, large
based on apparent size in the scene. Choose target_kind from salient, spatial, small for the
primary reason to select it. For spatial targets, include at least one visible reference
object and describe the target's relation to it. Use [] when there is no relevant reference."""


def request_body(panorama, model):
    # Strip capture metadata from the upload while keeping the entire ERP pixel grid.
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(panorama, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("无法编码全景图")
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return {"model": model, "enable_thinking": True, "input": [{"role": "user", "content": [
        {"type": "input_text", "text": PROMPT},
        {"type": "input_image", "image_url": url},
    ]}]}


def text_field(item, key):
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"缺少有效的 {key}")
    return value.strip()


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
    yaw, pitch = erp_pixel_to_angles((x0 + x1) / 2, (y0 + y1) / 2, width, height)
    left_px, top_px, right_px, bottom_px = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    # Pixel XYXY boxes use exclusive right/bottom edges.
    segments = [[left_px, top_px, min(right_px, width), bottom_px],
                [0, top_px, right_px - width, bottom_px]]
    return {
        "category": text_field(target, "category"), "description": text_field(target, "description"),
        "size_category": size, "target_kind": kind, "related_objects": related,
        "bbox_norm_xyxy": box, "bbox_wraps_seam": wraps,
        "bbox_pixel_xyxy_segments": [segment for segment in segments if segment[0] < segment[2]],
        "center": {"yaw_deg": yaw, "pitch_deg": pitch},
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
            if identity in seen:
                raise ValueError("同类别及像素框重复")
        except ValueError as error:
            rejected.append({"response_index": index, "reason": str(error)})
            continue
        seen.add(identity)
        targets.append({"id": len(targets) + 1, "response_index": index, **target})
    return targets, rejected


def render_review(directory, panorama, targets):
    overlay = Image.fromarray(panorama)
    draw = ImageDraw.Draw(overlay)
    line_width = max(2, overlay.width // 1000)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, overlay.width // 180))
    colors = {"salient": "#ffb347", "spatial": "#5ce1e6", "small": "#ff82b3"}
    labels = []
    for target in targets:
        number = f"{target['id']:02d}"
        color = colors[target["target_kind"]]
        center = target["center"]
        rgb, _, _ = erp_to_perspective(panorama, center["yaw_deg"], center["pitch_deg"],
                                       *RGB_SIZE, HFOV, VFOV)
        target["reference_rgb"] = f"targets/{number}.jpg"
        target["annotation_file"] = f"targets/{number}.json"
        Image.fromarray(rgb).save(directory / target["reference_rgb"], quality=95)
        write_json(directory / target["annotation_file"],
                   {"image": directory.name, "image_size": list(overlay.size), "camera": CAMERA, **target})
        for left, top, right, bottom in target["bbox_pixel_xyxy_segments"]:
            bounds = (left, top, right - 1, bottom - 1)
            draw.rectangle(bounds, outline="#141414", width=line_width + 3)
            draw.rectangle(bounds, outline=color, width=line_width)
            text_w = math.ceil(draw.textlength(number, font=font))
            x = min(left, overlay.width - text_w - 12)
            y = max(0, top - font.size - 8)
            labels.append((x, y, text_w, number, color))
    for x, y, text_w, number, color in labels:
        draw.rectangle((x, y, x + text_w + 10, y + font.size + 8), fill=color)
        draw.text((x + 5, y + 4), number, font=font, fill="#141414", anchor="lt")
    overlay.save(directory / "panorama_boxed.jpg", quality=95)


def annotate(path, directory, session, endpoint, key, model, timeout, usage):
    directory.mkdir()
    info = {"image": path.name, "camera": CAMERA, "bbox_normalization": BOX_SCALE}
    targets, rejected = [], []
    record = {"requested": False, "usage": None, "elapsed_seconds": 0}
    try:
        with Image.open(path) as source:
            width, height = source.size
            if source.format != "JPEG" or width != height * 2 or source.getexif().get(274, 1) != 1:
                raise ValueError("需要方向正常且宽高比为 2:1 的 ERP JPEG")
            panorama = np.asarray(source.convert("RGB"))
        info["image_size"] = [width, height]
        print(f"请求教师标注 {path.name} ({width}×{height})", flush=True)
        record, raw = request_once(session, endpoint, key, request_body(panorama, model), timeout)
        text = record.pop("analysis", None)
        write_attempt(directory / "response.json", record, raw)
        if "error" in record:
            raise ValueError(record["error"])
        targets, rejected = parse_targets(text, width, height)
        if not targets:
            raise ValueError("教师未返回有效目标")
        (directory / "targets").mkdir()
        render_review(directory, panorama, targets)
    except (OSError, ValueError) as error:
        info["error"] = str(error)
        print(f"{path.name}: {error}", flush=True)
    else:
        info["visualization"] = "panorama_boxed.jpg"
        print(f"{path.name}: 保留 {len(targets)} 个目标，拒绝 {len(rejected)} 个", flush=True)
    accumulate(usage, record)
    info.update(api=record, target_count=len(targets), target_count_met=MIN_TARGETS <= len(targets) <= MAX_TARGETS,
                kinds=dict(Counter(target["target_kind"] for target in targets)), targets=targets, rejected=rejected)
    write_json(directory / "annotations.json", info)
    return {field: value for field, value in info.items() if field not in ("targets", "rejected", "camera")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--api-config", type=Path)
    parser.add_argument("--base-url", help="HTTPS teacher API base including /v1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if not args.model.strip() or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("需要有效的模型名和正数超时")
    dataset = args.dataset.resolve()
    images = sorted(path for path in dataset.glob("*") if path.suffix.lower() in {".jpg", ".jpeg"}
                    and path.is_file() and path.resolve().parent == dataset)
    if len(images) != 2:
        parser.error("此测试需要目录顶层恰好有两张 ERP JPEG")
    output = dataset / "auto_annotations"
    if output.is_symlink():
        parser.error("auto_annotations 必须为数据集内的目录")
    try:
        endpoint, key = remote_connection(args.api_config, args.base_url)
    except ValueError as error:
        parser.error(str(error))
    output.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=output))
    usage = Counter({field: 0 for field in ("requests", "responses_with_usage", "requests_without_usage",
                                            "input_tokens", "output_tokens", "total_tokens", "reasoning_tokens")})
    start = perf_counter()
    with _session(key) as session:
        results = [annotate(path, run / path.name, session, endpoint, key, args.model, args.timeout, usage)
                   for path in images]
    write_json(run / "summary.json", {
        "model": args.model, "camera": CAMERA, "candidate_goal": [MIN_TARGETS, MAX_TARGETS],
        "elapsed_seconds": round(perf_counter() - start, 3),
        "api_elapsed_seconds": round(sum(info["api"]["elapsed_seconds"] for info in results), 3),
        "usage": dict(usage), "images": results,
    })
    print(run / "summary.json")
    return int(any("error" in info for info in results))


if __name__ == "__main__":
    raise SystemExit(main())
