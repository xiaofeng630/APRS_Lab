"""Inverse spherical resampling for a calibrated ERP panorama."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from memory.projection import _sample_large_erp
from PIL import Image


def read_rotation(report_path, source_sha256):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["source_sha256"] != source_sha256:
        raise ValueError("水平校正报告与原图 SHA-256 不匹配")
    matrix = np.asarray(report["old_to_leveled_rotation_matrix"], dtype=np.float64)
    up = np.asarray(report["fitted_scene_up_original"], dtype=np.float64)
    if (matrix.shape != (3, 3) or up.shape != (3,) or not np.isfinite(matrix).all()
            or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(matrix), 1)
            or not np.allclose(matrix @ up, [0, -1, 0], atol=1e-8)):
        raise ValueError("报告中的三维旋转必须把拟合的现场向上方向对齐 ERP 北极")
    return matrix


def rotate_erp(panorama, old_to_leveled):
    height, width = panorama.shape[:2]
    lon = 2 * np.pi * ((np.arange(width) + 0.5) / width - 0.5)
    lat = np.pi * (0.5 - (np.arange(height) + 0.5) / height)
    leveled = np.empty_like(panorama)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    for start in range(0, height, 128):
        rows = slice(start, start + 128)
        cos_lat, sin_lat = np.cos(lat[rows, None]), np.sin(lat[rows, None])
        x, z = cos_lat * sin_lon, cos_lat * cos_lon
        rays = np.stack((x, np.broadcast_to(-sin_lat, x.shape), z), axis=-1)
        # Row vectors multiply by R to apply the inverse of the old-to-leveled rotation.
        ox, oy, oz = np.moveaxis(rays @ old_to_leveled, -1, 0)
        source_lon = np.arctan2(ox, oz)
        source_lat = np.arctan2(-oy, np.hypot(ox, oz))
        u = ((source_lon / (2 * np.pi) + 0.5) * width - 0.5).astype(np.float32)
        v = np.clip((0.5 - source_lat / np.pi) * height - 0.5, 0, height - 1).astype(np.float32)
        leveled[rows] = (cv2.remap(panorama, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                         if max(width, height) < 32767 else _sample_large_erp(panorama, u, v))
    return leveled


def save_leveled_erp(panorama, matrix, destination):
    with TemporaryDirectory(prefix=".level-", dir=destination.parent) as temporary:
        staging = Path(temporary) / destination.name
        Image.fromarray(rotate_erp(panorama, matrix)).save(staging, compress_level=3)
        staging.replace(destination)
