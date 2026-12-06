"""Keyboard-controlled PTZ preview of the latest local ERP panorama."""

from datetime import datetime
import re
from uuid import uuid4

import numpy as np
from PIL import Image

from camera.hikvision import pan_delta
from memory.projection import erp_pixel_to_angles, erp_to_perspective

from .geometry import HFOV, RGB_SIZE, VFOV, pose
from .session import StaleView, png

DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}


def latest_panorama(dataset):
    candidates = []
    for path in dataset.iterdir():
        if (path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not path.is_file()
                or path.resolve().parent != dataset):
            continue
        try:
            with Image.open(path) as image:
                if image.width != 2 * image.height or image.getexif().get(274, 1) != 1:
                    continue
                captured = image.getexif().get_ifd(34665).get(36867)
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        match = re.search(r"(\d{8})_(\d{6})(?:_(\d{3}))?", path.stem)
        try:
            if match:
                timestamp = datetime.strptime("".join(match.group(1, 2)), "%Y%m%d%H%M%S")
                timestamp = timestamp.replace(microsecond=int(match[3] or "0") * 1000)
            else:
                timestamp = datetime.strptime(captured, "%Y:%m:%d %H:%M:%S")
        except (TypeError, ValueError):
            timestamp = datetime.fromtimestamp(path.stat().st_mtime)
        candidates.append((timestamp, path))
    if not candidates:
        raise ValueError(f"未找到方向正常的 2:1 ERP 图片：{dataset}")
    return max(candidates)[1]


class PreviewSession:
    def __init__(self, dataset):
        self.source = latest_panorama(dataset)
        with Image.open(self.source) as image:
            width, height = image.size
            self.panorama = np.asarray(image.convert("RGB"))
        self.yaw, self.pitch = erp_pixel_to_angles(width / 2, height / 2, width, height)
        self.revision = uuid4().hex
        self.frame = None

    def state(self):
        return {"preview": True, "filename": self.source.name, "revision": self.revision,
                "current": pose(self.yaw, self.pitch),
                "download_name": f"{self.source.stem}_yaw{self.yaw:+.0f}_pitch{self.pitch:+.0f}.png"}

    def image(self, kind, revision):
        if revision != self.revision:
            raise StaleView("画面已更新")
        if kind != "rgb":
            raise ValueError("预览模式只提供当前 RGB")
        if self.frame is None:
            rgb, _, _ = erp_to_perspective(self.panorama, self.yaw, self.pitch, *RGB_SIZE, HFOV, VFOV)
            self.frame = png(rgb)
        return self.frame

    def apply(self, request):
        if request.get("revision") != self.revision:
            raise StaleView("视角已更新")
        direction = request.get("direction")
        if request.get("operation") != "nudge" or not isinstance(direction, str) or direction not in DIRECTIONS:
            raise ValueError("无效的预览操作")
        dy, dp = DIRECTIONS[direction]
        yaw, pitch = pan_delta(self.yaw + dy, 0), max(-90, min(90, self.pitch + dp))
        if (yaw, pitch) != (self.yaw, self.pitch):
            self.yaw, self.pitch = yaw, pitch
            self.revision = uuid4().hex
            self.frame = None
        return self.state()
