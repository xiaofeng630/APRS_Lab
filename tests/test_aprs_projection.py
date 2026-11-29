"""Render and verify five APRS examples with the real camera's intrinsics."""

import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


DATASET = Path("/home/xiaofeng/datasets/APRS_dataset")
OUTPUT = Path(__file__).resolve().parents[1] / "outputs/tests/aprs_projection"
SEED = 42
SAMPLE_COUNT = 5
HFOV, VFOV = 52.76, 31.18
WIDTH, HEIGHT = 1920, 1080


def sample_rows():
    rows = pq.read_table(DATASET / "data/train.parquet").to_pylist()
    order = list(enumerate(rows))
    random.Random(SEED).shuffle(order)
    samples = []
    seen = set()
    for index, row in order:
        if row["image_path"] in seen or not row["Description"].strip():
            continue
        angles = [row[key] for key in ("Pt_Theta", "Pt_Phi", "Box_Theta", "Box_Phi")]
        if any(angle is None or not math.isfinite(angle) for angle in angles):
            continue
        if abs(row["Pt_Phi"]) > 90 or abs(row["Box_Phi"]) > 90:
            continue
        if row["Box_W"] <= 0 or row["Box_H"] <= 0:
            continue
        samples.append((index, row))
        seen.add(row["image_path"])
        if len(samples) == SAMPLE_COUNT:
            return samples
    raise ValueError(f"Found only {len(samples)} valid annotations on distinct panoramas")


def render_view(panorama, yaw, pitch):
    """Sample ERP rays using the inverse of memory.projection's camera rotation."""
    src_h, src_w = panorama.shape[:2]
    x = (2 * (np.arange(WIDTH) + 0.5) / WIDTH - 1) * math.tan(math.radians(HFOV / 2))
    y = (2 * (np.arange(HEIGHT)[:, None] + 0.5) / HEIGHT - 1) * math.tan(math.radians(VFOV / 2))
    yaw, pitch = map(math.radians, (yaw, pitch))
    forward = math.cos(pitch) + y * math.sin(pitch)
    up = math.sin(pitch) - y * math.cos(pitch)
    lon = yaw + np.arctan2(x, forward)
    lat = np.arctan2(up, np.hypot(x, forward))

    # APRS puts yaw -180° at the left edge, and pitch increases upward.
    # As in memory.projection, arrays sample pixel centers at half-pixel ERP offsets.
    map_x = ((lon / (2 * np.pi) + 0.5) * src_w - 0.5).astype(np.float32)
    map_y = np.clip((0.5 - lat / np.pi) * src_h - 0.5, 0, src_h - 1).astype(np.float32)
    rgb = cv2.remap(panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return rgb, map_x, map_y


def verify_target_center(row, map_x, map_y):
    # 1920×1080 has four central pixels. Compare their mean source location
    # with the independently annotated normalized box center, in ERP pixels.
    center = np.s_[HEIGHT // 2 - 1:HEIGHT // 2 + 1, WIDTH // 2 - 1:WIDTH // 2 + 1]
    width, height = row["Img_W"], row["Img_H"]
    sampled_x, sampled_y = (float(mapping[center].mean()) + 0.5 for mapping in (map_x, map_y))
    box_x = width * (row["Box_X_Norm"] + row["Box_W_Norm"] / 2)
    box_y = height * (row["Box_Y_Norm"] + row["Box_H_Norm"] / 2)
    dx = (sampled_x - box_x + width / 2) % width - width / 2
    error = math.hypot(dx, sampled_y - box_y)
    if error > 0.25:
        raise ValueError(f"{row['Filename']}: target center error is {error:.3f} ERP pixels")
    return error


def main():
    for number, (index, row) in enumerate(sample_rows(), 1):
        source = DATASET / row["image_path"]
        with Image.open(source) as image:
            source_is_jpeg = image.format == "JPEG"
            panorama = image.convert("RGB")
        if panorama.size != (row["Img_W"], row["Img_H"]):
            raise ValueError(f"{source}: image dimensions differ from the annotation")
        rgb = np.asarray(panorama)
        initial = {"yaw_deg": row["Pt_Theta"], "pitch_deg": row["Pt_Phi"]}
        target = {"yaw_deg": row["Box_Theta"], "pitch_deg": row["Box_Phi"]}
        initial_rgb, _, _ = render_view(rgb, initial["yaw_deg"], initial["pitch_deg"])
        target_rgb, map_x, map_y = render_view(rgb, target["yaw_deg"], target["pitch_deg"])
        error = verify_target_center(row, map_x, map_y)

        directory = OUTPUT / f"{number:02d}_{source.stem}"
        directory.mkdir(parents=True, exist_ok=True)
        if source_is_jpeg:
            shutil.copyfile(source, directory / "panorama.jpg")
        else:
            panorama.save(directory / "panorama.jpg", quality=95)
        Image.fromarray(initial_rgb).save(directory / "initial_view.jpg", quality=95)
        Image.fromarray(target_rgb).save(directory / "target_view.jpg", quality=95)
        metadata = {
            "parquet_row_index": index,
            "annotation": row,
            "instruction": row["Description"],
            "initial_orientation": initial,
            "target_orientation": target,
            "projection": {"hfov_deg": HFOV, "vfov_deg": VFOV, "width": WIDTH, "height": HEIGHT},
            "target_center_error_erp_px": error,
        }
        (directory / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(
            f"[{number}/{SAMPLE_COUNT}] {metadata['instruction']}\n"
            f"  Initial yaw/pitch: {initial['yaw_deg']:+.2f}°, {initial['pitch_deg']:+.2f}°\n"
            f"  Target yaw/pitch:  {target['yaw_deg']:+.2f}°, {target['pitch_deg']:+.2f}°\n"
            f"  Target center error: {error:.3f} ERP px\n"
            f"  Output: {directory}",
            flush=True,
        )


if __name__ == "__main__":
    main()
