"""Keyboard-controlled PTZ preview of the latest local ERP panorama."""

from datetime import datetime
from io import BytesIO
import json
import math
import re
from uuid import uuid4
from zipfile import ZipFile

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
    def __init__(self, dataset, panorama_path=None):
        self.source = panorama_path or latest_panorama(dataset)
        with Image.open(self.source) as image:
            width, height = image.size
            if width != 2 * height or image.getexif().get(274, 1) != 1:
                raise ValueError("需要方向正常的 2:1 ERP 图片")
            self.panorama = np.asarray(image.convert("RGB"))
        self.values = {**pose(*erp_pixel_to_angles(width / 2, height / 2, width, height)),
                       "hfov_deg": HFOV, "vfov_deg": VFOV}
        self.fov_linked = False
        self.revision = uuid4().hex
        self.frame = None

    def state(self):
        return {"preview": True, "filename": self.source.name, "revision": self.revision,
                "current": self.values.copy(), "fov_linked": self.fov_linked,
                "download_name": f"{self.source.stem}_yaw{self.values['yaw_deg']:+.1f}"
                                 f"_pitch{self.values['pitch_deg']:+.1f}_{self.revision[:8]}.zip"}

    def image(self, kind, revision):
        if revision != self.revision:
            raise StaleView("画面已更新")
        if kind != "rgb":
            raise ValueError("预览模式只提供当前 RGB")
        if self.frame is None:
            rgb, _, _ = erp_to_perspective(self.panorama, self.values["yaw_deg"], self.values["pitch_deg"],
                                           *RGB_SIZE, self.values["hfov_deg"], self.values["vfov_deg"])
            self.frame = png(rgb)
        return self.frame

    def snapshot(self, revision):
        frame = self.image("rgb", revision)
        data = {"source_erp": str(self.source), **self.values, "rgb_width": RGB_SIZE[0],
                "rgb_height": RGB_SIZE[1], "fov_linked_16_9": self.fov_linked}
        payload = BytesIO()
        with ZipFile(payload, "w") as archive:
            archive.writestr("rgb.png", frame)
            archive.writestr("parameters.json", json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        return payload.getvalue()

    def apply(self, request):
        if request.get("revision") != self.revision:
            raise StaleView("视角已更新")
        operation = request.get("operation")
        values = self.values.copy()
        linked = self.fov_linked
        changed_fov = None
        if operation == "nudge":
            direction = request.get("direction")
            if not isinstance(direction, str) or direction not in DIRECTIONS:
                raise ValueError("无效的移动方向")
            dy, dp = DIRECTIONS[direction]
            step = 0.1 if request.get("fine") is True else 1
            values["yaw_deg"] = round(pan_delta(values["yaw_deg"] + step * dy, 0), 6)
            values["pitch_deg"] = round(max(-90, min(90, values["pitch_deg"] + step * dp)), 6)
        elif operation == "set_parameter":
            name, value = request.get("name"), request.get("value")
            if (not isinstance(name, str) or name not in values or type(value) not in (int, float)
                    or not -360 <= value <= 360):
                raise ValueError("请输入有限的角度值")
            if name == "yaw_deg":
                value = pan_delta(value, 0)
            elif name == "pitch_deg":
                if not -90 <= value <= 90:
                    raise ValueError("Pitch 必须在 ±90° 内")
            else:
                if not 0 < value < 180:
                    raise ValueError("FOV 必须在 0° 和 180° 之间")
                changed_fov = name
            values[name] = value
        elif operation == "link_fov" and type(request.get("enabled")) is bool:
            linked = request["enabled"]
            changed_fov = "hfov_deg"
        else:
            raise ValueError("无效的预览操作")

        if linked and changed_fov:
            other, scale = ("vfov_deg", 9 / 16) if changed_fov == "hfov_deg" else ("hfov_deg", 16 / 9)
            values[other] = math.degrees(2 * math.atan(scale * math.tan(math.radians(values[changed_fov] / 2))))
            if not 0 < values[other] < 180:
                raise ValueError("联动后的 FOV 超出可用范围")
        if values != self.values or linked != self.fov_linked:
            if values != self.values:
                self.frame = None
            self.values, self.fov_linked = values, linked
            self.revision = uuid4().hex
        return self.state()
