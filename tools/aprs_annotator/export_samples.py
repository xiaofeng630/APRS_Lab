"""Export initial and target-centered RGB pairs from saved ERP annotations."""

import argparse
import json
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from memory.projection import erp_pixel_to_angles, erp_to_perspective

from .geometry import HFOV, RGB_SIZE, VFOV, box_visibility
from .session import write_json

MIN_VISIBLE_RATIO = 0.80


def bbox_xyxy(target, width):
    segments = target["bbox_pixel_xyxy_segments"]
    if len(segments) == 1:
        return segments[0]
    # The exporter that produced these annotations lists the right edge first.
    (left, top, seam, bottom), (zero, second_top, right, second_bottom) = segments
    if seam != width or zero != 0 or (top, bottom) != (second_top, second_bottom):
        raise ValueError("跨接缝目标框的两个分段无法拼合")
    return [left, top, width + right, bottom]


def rgb_jpeg(panorama, yaw, pitch):
    rgb, _, _ = erp_to_perspective(panorama, yaw, pitch, *RGB_SIZE, HFOV, VFOV)
    encoded = BytesIO()
    Image.fromarray(rgb).save(encoded, format="JPEG", quality=95)
    return encoded.getvalue()


def export_panorama(dataset, annotation, staging):
    image_name = annotation["image"]
    source = dataset / image_name
    if Path(image_name).name != image_name or source.resolve().parent != dataset:
        raise ValueError(f"图片必须位于原图目录顶层：{image_name}")
    with Image.open(source) as image:
        width, height = image.size
        if width != 2 * height or [width, height] != annotation["image_size"]:
            raise ValueError(f"原图尺寸与 ERP 标注不一致：{image_name}")
        panorama = np.asarray(image.convert("RGB"))

    initial_yaw, initial_pitch = erp_pixel_to_angles(width / 2, height / 2, width, height)
    initial_rgb = None
    counts = {"image_name": image_name, "candidates": len(annotation["targets"]), "exported": 0, "filtered": 0}
    for target in annotation["targets"]:
        box = bbox_xyxy(target, width)
        x1, y1, x2, y2 = box
        if not (0 <= x1 < width and x1 < x2 <= x1 + width and 0 <= y1 < y2 <= height):
            raise ValueError(f"目标 {target['id']} 的像素框超出范围：{image_name}")
        center = [(x1 + x2) / 2, (y1 + y2) / 2]
        final_yaw, final_pitch = erp_pixel_to_angles(*center, width, height)
        ratio = box_visibility({"Img_W": width, "Img_H": height, "Box_X": x1, "Box_Y": y1,
                                "Box_W": x2 - x1, "Box_H": y2 - y1}, final_yaw, final_pitch)
        if ratio < MIN_VISIBLE_RATIO:
            counts["filtered"] += 1
            continue

        if initial_rgb is None:
            initial_rgb = rgb_jpeg(panorama, initial_yaw, initial_pitch)
        sample_id, category = target["id"], target["category"]
        name = re.sub(r"[^\w-]+", "_", category).strip("_")[:40] or "target"
        folder = staging / source.stem / f"{sample_id:02d}_{name}"
        folder.mkdir(parents=True)
        (folder / "initial_rgb.jpg").write_bytes(initial_rgb)
        (folder / "final_rgb.jpg").write_bytes(rgb_jpeg(panorama, final_yaw, final_pitch))
        write_json(folder / "meta.json", {
            "image_name": image_name, "sample_id": sample_id, "category": category,
            "description": target["description"], "bbox_xyxy": box, "bbox_center_xy": center,
            "initial_yaw_deg": initial_yaw, "initial_pitch_deg": initial_pitch,
            "final_yaw_deg": final_yaw, "final_pitch_deg": final_pitch, "visible_ratio_at_final": ratio,
        })
        counts["exported"] += 1
    return counts


def export_samples(dataset, annotations, output):
    if (dataset.is_relative_to(output) or annotations.is_relative_to(output)
            or output.is_relative_to(annotations)):
        raise ValueError("请选择独立的导出目录")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"请使用新的或空的导出目录：{output}")
    paths = sorted(annotations.glob("*/annotations.json"))
    if not paths:
        raise ValueError(f"未找到自动标注：{annotations}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "samples"
        staging.mkdir()
        images = [export_panorama(dataset, json.loads(path.read_text(encoding="utf-8")), staging) for path in paths]
        summary = {
            "annotations": str(annotations), "hfov_deg": HFOV, "vfov_deg": VFOV, "rgb_size": RGB_SIZE,
            "min_visible_ratio": MIN_VISIBLE_RATIO, "images": images,
            **{field: sum(image[field] for image in images) for field in ("candidates", "exported", "filtered")},
        }
        write_json(staging / "summary.json", summary)
        staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="原始全景图目录")
    parser.add_argument("--annotations", required=True, type=Path, help="已有自动标注的运行目录")
    parser.add_argument("--output", type=Path, help="默认使用原始全景图目录下的 exported_samples")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    output = (args.output or dataset / "exported_samples").resolve()
    try:
        summary = export_samples(dataset, args.annotations.resolve(), output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"已导出 {summary['exported']} 条，过滤 {summary['filtered']} 条，共 {summary['candidates']} 个候选")
    print(output / "summary.json")


if __name__ == "__main__":
    main()
