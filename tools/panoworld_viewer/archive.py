"""Read a sample of the released PanoWorld outdoor archives without extracting files."""

import gzip
import json
import math
import random
import tarfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from data_builder.aprs_visibility import frustum_planes
from memory.projection import erp_to_perspective
from .prepare_train import BFOV_KEYS, HFOV, VFOV, erp_trig, mask_pixels

SAMPLE_SIZE = 100
OUTDOOR_SHARDS = {"000020": "000000", "000250": "000005"}


class OutdoorSample:
    def __init__(self, images, metadata, seed):
        self.images = images
        self.rows = []
        self.members = []
        self.scenes = []
        self.targets = []
        self.sources = Counter()
        with tarfile.open(images, "r:") as archive:
            members = {}
            for member in archive:
                name = Path(member.name).name
                if not member.isfile() or Path(name).suffix.lower() not in {".jpg", ".jpeg"}:
                    continue
                if name in members or member.issparse():
                    raise ValueError(f"Duplicate or sparse JPEG in archive: {name}")
                members[name] = member

            rows = {}
            with gzip.open(metadata, "rt", encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    name = Path(row.get("released_image_path") or "").name
                    if name not in members:
                        continue
                    if name in rows:
                        raise ValueError(f"Duplicate released_image_path basename: {name}")
                    source = source_details(name, row)
                    rows[name] = row, source
                    self.sources[source["source"]] += 1

            self.matched = len(rows)
            if self.matched < SAMPLE_SIZE:
                raise ValueError(f"Expected at least {SAMPLE_SIZE} matched panoramas, found {self.matched}")
            for name in random.Random(seed).sample(sorted(rows), SAMPLE_SIZE):
                member = members[name]
                row, source = rows[name]
                with archive.extractfile(member) as stream, Image.open(stream) as image:
                    width, height = image.size
                    if image.format != "JPEG" or width != 2 * height:
                        raise ValueError(f"Expected a 2:1 ERP JPEG: {name}")
                self.scenes.append({"name": name, "width": width, "height": height,
                                    "count": len(row["entities"]), **source})
                self.rows.append(row)
                self.members.append(member)
                self.targets.append([target_summary(entity) for entity in row["entities"]])

    def jpeg(self, index):
        member = self.members[index]
        with self.images.open("rb") as stream:
            stream.seek(member.offset_data)
            jpeg = stream.read(member.size)
        if len(jpeg) != member.size:
            raise ValueError(f"Incomplete JPEG: {member.name}")
        return jpeg

    @lru_cache(maxsize=2)
    def panorama(self, index):
        rgb = cv2.imdecode(np.frombuffer(self.jpeg(index), np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if rgb is None:
            raise ValueError(f"Cannot decode {self.members[index].name}")
        return rgb

    @lru_cache(maxsize=4)
    def target_rays(self, index, target):
        mask = self.rows[index]["entities"][target]["mask_rle"]
        x, y = mask_pixels(mask)
        sin_lon, cos_lon, sin_lat, cos_lat = erp_trig(*mask["size"])
        weights = cos_lat[y]
        rays = np.column_stack((weights * sin_lon[x], sin_lat[y], weights * cos_lon[x]))
        return rays, weights, float(weights.sum())

    def render(self, index, target, pan, tilt):
        fraction = None
        if target is not None:
            rays, weights, total = self.target_rays(index, target)
            planes = frustum_planes(math.radians(pan), math.radians(tilt), HFOV, VFOV)
            inside = np.all(np.einsum("ij,kj->ik", rays, planes) >= 0, axis=1)
            fraction = float(weights[inside].sum() / total)
        view, _, _ = erp_to_perspective(self.panorama(index), pan, tilt, 960, 540, HFOV, VFOV)
        ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("Could not encode perspective preview")
        return jpeg.tobytes(), fraction


def source_details(name, row):
    """Cross-check release identity and read provenance from the annotated source paths."""
    release_id, _, filename = name.partition("__")
    original = Path(row.get("image_path") or "")
    fixed = Path(row.get("fixed_source_image_path") or "")
    metadata = Path(row.get("_source_json") or "")

    def outdoor_path(path):
        if "outdoor" in path.parts:
            return path.parts[path.parts.index("outdoor") + 1:]
        return ()

    original_parts, fixed_parts = outdoor_path(original), outdoor_path(fixed)
    if ((metadata.name and metadata.stem != release_id)
            or any(path.name and path.name != filename for path in (original, fixed))
            or (original_parts and fixed_parts and original_parts != fixed_parts)):
        raise ValueError(f"Conflicting source metadata for {name}")
    parts = fixed_parts or original_parts
    if len(parts) >= 3:
        # Outdoor video frames use outdoor/images/<source>/<clip>/<frame>.
        # PanoX uses outdoor/panox/images/<image>.
        source = parts[1] if parts[0] == "images" else parts[0]
    else:
        source = row.get("data source") or "未标注"
    source_path = fixed if fixed.name else original
    return {"source": source, "data_source": row.get("data source"),
            "source_path": source_path.as_posix() if source_path.name else None}


def target_summary(entity):
    h, w = entity["mask_rle"]["size"]
    left, top, right, bottom = entity["bbox_erp"]
    if not (h > 0 and w == 2 * h and 0 <= top < bottom <= h
            and 0 <= left < w and 0 <= right <= w and left != right):
        raise ValueError(f"Invalid ERP box: {entity['entity_id']}")
    semantic = entity.get("semantic") or {}
    reground = entity.get("local_reground") or {}
    return {
        "id": entity["entity_id"],
        "label": semantic.get("identify") or entity.get("label_open"),
        "caption_brief": semantic.get("caption_brief"),
        "caption_dense": semantic.get("caption_dense"),
        "reground_query": semantic.get("reground_query"),
        "bfov": [entity["bfov"][key] for key in BFOV_KEYS],
        # Ratios place annotation pixel edges on any release resolution.
        "box": [left / w, top / h, right / w, bottom / h],
        "annotation_size": [w, h],
        "confidence": entity.get("confidence"),
        "consistency_iou": reground.get("consistency_iou"),
    }
