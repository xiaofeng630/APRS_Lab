"""Index local PanoWorld outdoor training archives and export APRS target tasks."""

import argparse
import gzip
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from PIL import Image

from tools.aprs_annotator.geometry import HFOV, VFOV

TRAIN_FILES = "aprs_train"
RELEASE = re.compile(r"(outdoor_\d+)__(.+)\.(?:jpg|jpeg)", re.I)
FRAME = re.compile(r"([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})_frame_(\d+)", re.I)
BFOV_KEYS = ("yaw_deg", "pitch_deg", "x_fov_deg", "y_fov_deg")
MIN_VISIBLE = 0.8
MIN_IOU = 0.9
MIN_SEMANTIC = 0.8
TAN_H, TAN_V = (math.tan(math.radians(angle / 2)) for angle in (HFOV, VFOV))


def unpack(dataset):
    images = {}
    for archive in sorted((dataset / "images").glob("outdoor-*.tar")):
        with tarfile.open(archive) as stream:
            for member in stream:
                name = Path(member.name).name
                match = RELEASE.fullmatch(name)
                if member.isdir():
                    continue
                if not member.isfile() or not match or name in images:
                    raise ValueError(f"Unexpected or duplicate archive entry: {archive.name}/{member.name}")
                relative = Path("images/outdoor") / name
                path = dataset / relative
                if not path.parent.resolve().is_relative_to(dataset) or path.is_symlink():
                    raise ValueError(f"Unsafe extraction destination: {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    if not path.is_file() or path.stat().st_size != member.size:
                        raise ValueError(f"Existing image differs in size: {path}")
                else:
                    with NamedTemporaryFile(dir=path.parent, delete=False) as partial:
                        temporary = Path(partial.name)
                        try:
                            with stream.extractfile(member) as source:
                                copyfileobj(source, partial)
                            partial.close()
                            temporary.replace(path)
                        finally:
                            temporary.unlink(missing_ok=True)
                with Image.open(path) as image:
                    width, height = image.size
                    if image.format != "JPEG" or width != 2 * height:
                        raise ValueError(f"Expected a 2:1 ERP JPEG: {path}")
                prefix, stem = match.groups()
                frame = FRAME.fullmatch(stem)
                images[name] = {
                    "image_path": relative.as_posix(), "width": width, "height": height,
                    "release_id": prefix, "archive": archive.name, "original_stem": stem,
                    "sequence_id": frame[1].lower() if frame else None,
                    "frame_number": int(frame[2]) if frame else None,
                }
    if not images:
        raise ValueError("No outdoor JPEGs found in the local image archives")
    return images


def read_matches(dataset, images, counts):
    by_stem = defaultdict(list)
    for name, image in images.items():
        by_stem[image["original_stem"]].append(name)
    shards = sorted((dataset / "metadata").glob("outdoor-*.jsonl.gz"))
    if not shards:
        raise ValueError("No local outdoor metadata shards")
    seen = set()
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                counts["metadata_rows"] += 1
                counts["metadata_entities"] += len(row["entities"])
                released = Path(row.get("released_image_path") or "").name
                original = Path(row.get("image_path") or "").stem
                scene = row.get("scene_id")
                release_id = Path(row.get("_source_json") or "").stem
                candidates = [released] if released in images else (
                    by_stem.get(original, []) if not released else [])
                if not candidates:
                    counts["metadata_without_local_image"] += 1
                    continue
                if len(candidates) != 1:
                    raise ValueError(f"Ambiguous local image for {scene}")
                name = candidates[0]
                image = images[name]
                if (original != image["original_stem"] or scene != original
                        or release_id and release_id != image["release_id"] or name in seen):
                    raise ValueError(f"Conflicting or duplicate metadata for {name}")
                seen.add(name)
                image["scene_id"] = scene
                image["data_source"] = row.get("data source")
                image["quality_stats"] = row.get("quality_stats")
                counts["exact_release_matches" if released else "original_stem_matches"] += 1
                yield image, row["entities"]


def mask_pixels(mask):
    """Decode foreground offsets in uncompressed COCO RLE, without a dense ERP."""
    h, w = mask["size"]
    if not (h > 0 and w == 2 * h):
        raise ValueError("Mask must have 2:1 ERP dimensions")
    runs = np.asarray(mask["counts"])
    if runs.ndim != 1 or runs.dtype.kind not in "iu" or np.any(runs < 0):
        raise ValueError("Expected uncompressed, non-negative integer RLE counts")
    ends = np.cumsum(runs, dtype=np.int64)
    if not len(ends) or ends[-1] != h * w:
        raise ValueError("RLE runs do not cover the ERP")
    lengths = runs[1::2].astype(np.int64)
    if not lengths.sum():
        raise ValueError("Empty foreground mask")
    start_offsets = ends[::2][:len(lengths)] - (np.cumsum(lengths) - lengths)
    offsets = np.repeat(start_offsets, lengths) + np.arange(lengths.sum())
    return offsets // h, offsets % h


@lru_cache(maxsize=4)
def erp_trig(h, w):
    lon = 2 * np.pi * ((np.arange(w) + 0.5) / w - 0.5)
    lat = np.pi * (0.5 - (np.arange(h) + 0.5) / h)
    return np.sin(lon), np.cos(lon), np.sin(lat), np.cos(lat)


def visibility(mask, x, y, bfov):
    """Score mask pixel centers in an upright pinhole frustum, weighting by solid angle."""
    sin_lon, cos_lon, sin_lat, cos_lat = erp_trig(*mask["size"])
    weights = cos_lat[y]
    east, up, north = weights * sin_lon[x], sin_lat[y], weights * cos_lon[x]
    total = float(weights.sum())
    yaw, pitch = bfov[:2]

    def score(yaw, pitch, rays):
        east, up, north, weights, total = rays
        yaw, pitch = map(math.radians, (yaw, pitch))
        ahead = north * math.cos(yaw) + east * math.sin(yaw)
        right = east * math.cos(yaw) - north * math.sin(yaw)
        down = ahead * math.sin(pitch) - up * math.cos(pitch)
        depth = ahead * math.cos(pitch) + up * math.sin(pitch)
        visible = (depth > 0) & (np.abs(right) <= depth * TAN_H) & (np.abs(down) <= depth * TAN_V)
        return float(weights[visible].sum() / total)

    full = east, up, north, weights, total
    centered = best = score(yaw, pitch, full)
    best_yaw, best_pitch = yaw, pitch
    if centered < MIN_VISIBLE:
        step = max(1, len(x) // 4096)
        sample = east[::step], up[::step], north[::step], weights[::step], float(weights[::step].sum())
        centroid = (math.degrees(math.atan2(east.sum(), north.sum())),
                    math.degrees(math.atan2(up.sum(), math.hypot(east.sum(), north.sum()))))
        candidates = {(yaw, pitch), centroid}
        for origin_yaw, origin_pitch in ((yaw, pitch), centroid):
            for dx in (-HFOV / 2, -HFOV / 4, 0, HFOV / 4, HFOV / 2):
                for dy in (-VFOV / 2, -VFOV / 4, 0, VFOV / 4, VFOV / 2):
                    candidates.add(((origin_yaw + dx + 180) % 360 - 180,
                                    max(-90, min(90, origin_pitch + dy))))
        for step_deg in (4, 2, 1):
            cy, cp = max(sorted(candidates), key=lambda pt: score(*pt, sample))
            candidates.update(((cy + dx + 180) % 360 - 180, max(-90, min(90, cp + dy)))
                              for dx in (-step_deg, 0, step_deg) for dy in (-step_deg, 0, step_deg))
        finalists = sorted(candidates, key=lambda pt: (-score(*pt, sample), pt))[:6]
        for cy, cp in finalists:
            fraction = score(cy, cp, full)
            if fraction > best:
                best, best_yaw, best_pitch = fraction, cy, cp
    return {"centered_fraction": centered, "fraction": best, "yaw_deg": best_yaw, "pitch_deg": best_pitch}


def distribution(values, bins=None):
    if not values:
        return {}
    quantiles = (0, 10, 25, 50, 75, 90, 100)
    result = {"count": len(values), "mean": float(np.mean(values)),
              "quantiles": dict(zip(("min", "p10", "p25", "p50", "p75", "p90", "max"),
                                    np.percentile(values, quantiles).tolist()))}
    if bins:
        result.update(bins=bins, histogram=np.histogram(values, bins=bins)[0].tolist())
    return result


def text_value(value):
    return value.strip() if isinstance(value, str) else ""


def prepare_target(image, entity, checks):
    semantic = entity.get("semantic") or {}
    local = entity.get("local_reground") or {}
    category = text_value(semantic.get("identify")).casefold() or text_value(entity.get("label_open")).casefold()
    descriptions = {key: text_value(semantic.get(key)) for key in ("reground_query", "caption_brief", "caption_dense")}
    query = descriptions["reground_query"]
    bfov = [entity["bfov"][key] for key in BFOV_KEYS]
    yaw, pitch, hfov, vfov = bfov
    original_bbox = entity["bbox_erp"]
    mask = entity.get("mask_rle")
    small_view = None
    bbox = None
    try:
        x, y = mask_pixels(mask)
    except (TypeError, KeyError, ValueError):
        checks["invalid_mask"] += 1
    else:
        h, w = mask["size"]
        # The release bbox uses half-open pixel edges. Check both area and pixel placement.
        area_ok = math.isclose(len(x) / (h * w), entity["area_ratio"], abs_tol=1 / (h * w))
        lon, lat = entity["lon_lat"]
        center_ok = abs((math.degrees(lon) - yaw + 180) % 360 - 180) < 1e-6 and abs(math.degrees(lat) - pitch) < 1e-6
        checks["mask_area_agrees"] += area_ok
        checks["lon_lat_agrees_with_bfov"] += center_ok
        # Use the shortest cyclic occupied column interval for the APRS edge box.
        columns = np.unique(x)
        gaps = np.diff(np.r_[columns, columns[0] + w])
        cut = int(gaps.argmax())
        left = int(columns[(cut + 1) % len(columns)])
        span = w - int(gaps[cut]) + 1
        right = left + span
        top, bottom = int(y.min()), int(y.max()) + 1
        crosses_seam = right > w
        bbox_ok = [left, top, right - w if crosses_seam else right, bottom] == original_bbox
        checks["mask_bbox_extrema_agree"] += bbox_ok
        checks["mask_crosses_seam"] += crosses_seam
        sx, sy = image["width"] / w, image["height"] / h
        bbox = [round(left * sx), round(top * sy), round(right * sx), round(bottom * sy)]
        if area_ok and bbox_ok and center_ok:
            small_view = visibility(mask, x, y, bfov)
    description_ok = (
        bool(category and query and descriptions["caption_brief"])
        and category not in {"object", "unknown", "thing", "unidentified"}
        and query.casefold().strip(".") not in {"the object", "an object", "object", "unknown", "n/a"}
        and any(char.isalpha() for char in query) and len(query) <= 500
        and "<image>" not in query and "<|" not in query
    )
    iou, semantic_score = local.get("consistency_iou"), semantic.get("confidence")
    quality_ok = iou is not None and iou >= MIN_IOU and semantic_score is not None and semantic_score >= MIN_SEMANTIC
    reasons = []
    if local.get("passed") is not True:
        reasons.append("reground_failed")
    if not description_ok:
        reasons.append("description_incomplete")
    if small_view is None:
        reasons.append("mask_unverified")
    elif small_view["fraction"] < MIN_VISIBLE:
        reasons.append("visibility_below_80")
    if not quality_ok:
        reasons.append("quality_below_threshold")
    entity_id = entity["entity_id"]
    task = {
        "schema_version": 1, "task_id": f'{image["release_id"]}/{entity_id}', "target_id": entity_id,
        **{key: image[key] for key in ("image_path", "scene_id", "sequence_id", "frame_number")},
        "category": category, **descriptions, "bfov": dict(zip(BFOV_KEYS, bfov)),
        "bbox_erp": original_bbox, "bbox_erp_size": mask.get("size") if mask else None,
        "bbox_xyxy": bbox, "mask_rle": mask,
        "quality": {"detection_confidence": entity.get("confidence"), "semantic_confidence": semantic_score,
                    "support_views": entity.get("support_views"), "local_reground": local},
        "camera": {"hfov_deg": HFOV, "vfov_deg": VFOV},
        "small_view": small_view, "eligible": not reasons, "exclusion_reasons": reasons,
    }
    if bbox is not None:
        left, top, right, bottom = bbox
        task.update(Description=query, Img_W=image["width"], Img_H=image["height"],
                    Box_X=left, Box_Y=top, Box_W=right - left, Box_H=bottom - top,
                    Box_Theta=small_view["yaw_deg"] if small_view else yaw,
                    Box_Phi=small_view["pitch_deg"] if small_view else pitch)
    return task


def jsonline(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare(dataset):
    output = dataset / TRAIN_FILES
    if not output.resolve().is_relative_to(dataset):
        raise ValueError(f"Unsafe output directory: {output}")
    images = unpack(dataset)
    counts, checks, categories, eligible_categories = (Counter() for _ in range(4))
    exclusions, resolutions, reground, archives = (Counter() for _ in range(4))
    widths, heights, visible, centered = [], [], [], []
    quality_metrics = defaultdict(list)
    sequences = defaultdict(lambda: {"frames": [], "matched_frames": 0})
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".prepare-") as staging:
        staging = Path(staging)
        with ExitStack() as stack:
            grouped, tasks, screening, browser = (
                stack.enter_context((staging / filename).open("w", encoding="utf-8"))
                for filename in ("panoramas.jsonl", "tasks.jsonl", "screening.jsonl", "browser.jsonl")
            )
            for image, entities in read_matches(dataset, images, counts):
                targets, summaries = [], []
                counts["matched_panoramas"] += 1
                for entity in entities:
                    task = prepare_target(image, entity, checks)
                    targets.append(task)
                    counts["targets"] += 1
                    categories[task["category"]] += 1
                    quality = task["quality"]
                    local = quality["local_reground"]
                    passed = local.get("passed")
                    reground[str(local.get("status", "missing"))] += 1
                    counts["reground_passed"] += passed is True
                    counts["reground_evaluated"] += type(passed) is bool
                    for name, value in (
                        ("detection_confidence", quality["detection_confidence"]),
                        ("semantic_confidence", quality["semantic_confidence"]),
                        ("reground_consistency_iou", local.get("consistency_iou")),
                        ("reground_pred_score", local.get("pred_score")),
                        ("support_views", quality["support_views"]),
                    ):
                        if value is not None:
                            quality_metrics[name].append(value)
                    widths.append(task["bfov"]["x_fov_deg"])
                    heights.append(task["bfov"]["y_fov_deg"])
                    small_view = task["small_view"]
                    if small_view is not None:
                        visible.append(small_view["fraction"])
                        centered.append(small_view["centered_fraction"])
                    exclusions.update(task["exclusion_reasons"])
                    if task["eligible"]:
                        counts["eligible_targets"] += 1
                        eligible_categories[task["category"]] += 1
                        jsonline(tasks, task)
                    summary = {key: task[key] for key in (
                        "task_id", "target_id", "category", "bfov", "bbox_xyxy",
                        "small_view", "eligible", "exclusion_reasons",
                    )}
                    summary.update(
                        reground_passed=passed, consistency_iou=local.get("consistency_iou"),
                        semantic_confidence=quality["semantic_confidence"],
                    )
                    jsonline(screening, {**summary, "image_path": image["image_path"],
                                         "scene_id": image["scene_id"], "sequence_id": image["sequence_id"]})
                    summaries.append({**summary, **{key: task[key] for key in (
                        "reground_query", "caption_brief", "caption_dense",
                    )}})
                counts["eligible_panoramas"] += any(target["eligible"] for target in targets)
                counts["matched_with_targets"] += bool(targets)
                jsonline(grouped, {**image, "entities": targets})
                image["target_count"] = len(targets)
                jsonline(browser, {"image_path": image["image_path"], "entities": summaries})

            for image in sorted(images.values(), key=lambda item: item["release_id"]):
                resolutions[f'{image["width"]}×{image["height"]}'] += 1
                archives[image["archive"]] += 1
                sequence = image["sequence_id"]
                if sequence:
                    sequences[sequence]["frames"].append(image["frame_number"])
                    sequences[sequence]["matched_frames"] += "scene_id" in image
                else:
                    counts["images_without_sequence"] += 1

        counts.update(
            panoramas=len(images), sequences=len(sequences),
            unmatched_panoramas=len(images) - counts["matched_panoramas"],
            visibility_evaluated=len(visible), visibility_at_least_80=sum(value >= MIN_VISIBLE for value in visible),
            centered_visibility_at_least_80=sum(value >= MIN_VISIBLE for value in centered),
        )
        stats = {
            "counts": dict(counts), "resolutions": dict(resolutions), "archives": dict(archives),
            "mean_targets_per_matched_panorama": counts["targets"] / max(1, counts["matched_panoramas"]),
            "mean_targets_per_local_panorama": counts["targets"] / len(images),
            "sequence_frames": {
                key: {"frame_count": len(value["frames"]), "matched_frames": value["matched_frames"],
                      "frame_numbers": sorted(value["frames"])} for key, value in sorted(sequences.items())
            },
            "categories": dict(categories.most_common()),
            "eligible_categories": dict(eligible_categories.most_common()),
            "bfov_deg": {axis: distribution(values, [0, 5, 10, 20, 30, 45, 60, 90, 180, 360])
                         for axis, values in (("width", widths), ("height", heights))},
            "quality": {key: distribution(value) for key, value in quality_metrics.items()},
            "reground_status": dict(reground),
            "reground_pass_rate": counts["reground_passed"] / max(1, counts["targets"]),
            "reground_pass_rate_evaluated": counts["reground_passed"] / max(1, counts["reground_evaluated"]),
            "coordinate_checks": dict(checks),
            "visibility": distribution(visible, [0, 0.25, 0.5, 0.8, 0.9, 0.99, 1]),
            "exclusion_reasons": dict(exclusions),
            "criteria": {"hfov_deg": HFOV, "vfov_deg": VFOV, "min_visibility": MIN_VISIBLE,
                         "min_consistency_iou": MIN_IOU, "min_semantic_confidence": MIN_SEMANTIC,
                         "description_check": "non-generic category and referring query, with brief caption",
                         "visibility_search": "BFOV center, mask centroid and local upright camera search",
                         "mask": "uncompressed COCO RLE, column-major, background first"},
        }
        for name, value in (("stats.json", stats), ("images.json", sorted(images.values(), key=lambda image: image["release_id"]))):
            (staging / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            path.replace(output / path.name)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args()
    stats = prepare(args.dataset.resolve(strict=True))
    print(json.dumps(stats["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
