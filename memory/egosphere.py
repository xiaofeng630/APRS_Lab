"""EgoSphere 的 ERP 空间视觉记忆及其视觉提示。"""

from dataclasses import replace
from math import floor, hypot
from numbers import Integral

import cv2
import numpy as np

from camera.hikvision import Observation, pan_delta

from .projection import perspective_to_erp

_TRAIL_RGB = (255, 175, 48)
_CROSSHAIR_RGB = (77, 226, 255)
_POLICY_CROSSHAIR_RGB = (255, 67, 76)


class EgoSphere:
    """按调用顺序累计局部观测，最新有效像素覆盖已有记忆。"""

    def __init__(self, width: int = 1024, height: int = 512, *, center_on_initial_pan: bool = False):
        if not all(isinstance(size, Integral) and 0 < size < 32767 for size in (width, height)):
            raise ValueError("ERP 宽高必须为 [1, 32766] 内的整数")
        self._rgb = np.zeros((height, width, 3), np.uint8)
        self._mask = np.zeros((height, width), bool)
        self._trajectory: list[tuple[float, float]] = []
        self._center_on_initial_pan = center_on_initial_pan

    @property
    def rgb(self) -> np.ndarray:
        """返回原始 RGB 记忆副本。"""
        return self._rgb.copy()

    @property
    def mask(self) -> np.ndarray:
        """返回累计有效像素 Mask 副本。"""
        return self._mask.copy()

    @property
    def coverage(self) -> float:
        """返回累计有效 ERP 像素的比例，范围为 [0, 1]。"""
        return float(self._mask.mean())

    @property
    def trajectory(self) -> tuple[tuple[float, float], ...]:
        """按更新顺序返回 (Pan, Tilt)，单位为度。"""
        return tuple(self._trajectory)

    def clear(self):
        """清空 RGB、累计 Mask 和轨迹，保留画布尺寸。"""
        self._rgb.fill(0)
        self._mask.fill(False)
        self._trajectory.clear()

    def update(self, observation: Observation) -> tuple[np.ndarray, np.ndarray]:
        """累计一次观测，并返回本帧的 ERP 投影和有效 Mask。"""
        height, width = self._mask.shape
        view = replace(observation, pan=self._map_pan(observation.pan)) if self._center_on_initial_pan else observation
        projected, valid = perspective_to_erp(view, width, height)
        self._rgb[valid] = projected[valid]
        self._mask |= valid
        self._trajectory.append((observation.pan % 360, observation.tilt))
        return projected, valid

    def _map_pan(self, pan: float) -> float:
        if not self._center_on_initial_pan:
            return pan
        initial_pan = self._trajectory[0][0] if self._trajectory else pan
        # 投影器使用 [0, 360) 画布，训练 ERP 的初始经度位于 180° 列。
        return pan_delta(pan, initial_pan) + 180

    @staticmethod
    def _pixel(pan, tilt, width, height):
        # 允许 x 暂时越界，以短弧度经差跨接缝；纬度端点落在第一／最后一行。
        return floor(pan / 360 * width), min(height - 1, floor((90 - tilt) / 180 * height))

    def render(self) -> np.ndarray:
        """在 RGB 副本上叠加 30° 网格、方向轨迹和当前朝向准星。"""
        image = self._grid_image()
        height, width = self._mask.shape

        for (pan, tilt), (next_pan, next_tilt) in zip(self._trajectory, self._trajectory[1:]):
            map_pan = self._map_pan(pan)
            delta = pan_delta(next_pan, pan)
            if self._center_on_initial_pan and delta == -180:
                delta = 180
            x0, y0 = self._pixel(map_pan, tilt, width, height)
            x1, y1 = self._pixel(map_pan + delta, next_tilt, width, height)
            dx, dy = x1 - x0, y1 - y0
            if dx == dy == 0:
                continue
            arrow_x, arrow_y = x0 + round(0.65 * dx), y0 + round(0.65 * dy)
            arrow_length = hypot(arrow_x - x0, arrow_y - y0)
            # 周期复制并由 OpenCV 裁切，避免把 359°→1° 画成长横线。
            for offset in (-width, 0, width):
                start, end = (x0 + offset, y0), (x1 + offset, y1)
                cv2.line(image, start, end, _TRAIL_RGB, 2, cv2.LINE_AA)
                if arrow_length >= 3:
                    cv2.arrowedLine(image, start, (arrow_x + offset, arrow_y), _TRAIL_RGB,
                                    2, cv2.LINE_AA, tipLength=min(0.5, 6 / arrow_length))

        self._draw_crosshair(image, _CROSSHAIR_RGB)
        return image

    def _grid_image(self):
        image = self.rgb
        height, width = self._mask.shape
        grid = np.zeros_like(self._mask)
        for longitude in range(0, 360, 30):
            x, _ = self._pixel(longitude, 0, width, height)
            grid[:, x] = True
        for latitude in range(-60, 61, 30):
            _, y = self._pixel(0, latitude, width, height)
            grid[y, :] = True
        image[grid] = (image[grid].astype(np.uint16) + 160) // 2
        return image

    def _draw_crosshair(self, image, color, *, wrap_vertical=False):
        height, width = self._mask.shape
        if self._trajectory:
            pan, tilt = self._trajectory[-1]
            x, y = self._pixel(self._map_pan(pan), tilt, width, height)
            arm = min(10, min(width, height) // 4)
            for offset in (-width, 0, width):
                cv2.line(image, (x + offset - arm, y), (x + offset + arm, y),
                         color, 2, cv2.LINE_AA)
            for shift in ((-width, 0, width) if wrap_vertical else (0,)):
                cv2.line(image, (x + shift, y - arm), (x + shift, y + arm), color, 2, cv2.LINE_AA)

    def render_unmarked(self) -> np.ndarray:
        """Render the history and grid with only the current red crosshair."""
        image = self._grid_image()
        self._draw_crosshair(image, _POLICY_CROSSHAIR_RGB, wrap_vertical=True)
        return image

    def render_numbered(self) -> np.ndarray:
        """Render the numbered policy input; use rgb for the unadorned memory."""
        image = self._grid_image()
        h, w = image.shape[:2]
        layer = np.zeros((h, w, 4), dtype=np.uint8)
        visits = {}
        for index, (pan, tilt) in enumerate(self._trajectory, 1):
            x, y = self._pixel(self._map_pan(pan) % 360, tilt, w, h)
            visits.setdefault((x % w, y), []).append(str(index))

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.32, min(0.65, w / 3000))
        for (x, y), indices in visits.items():
            lines = [",".join(indices[i:i + 5]) for i in range(0, len(indices), 5)]
            text_height = cv2.getTextSize("1", font, scale, 1)[0][1]
            line_height = text_height + 6
            # Prefer above the viewpoint further than the crosshair's arms.
            first_y = max(0, min(h - len(lines) * line_height,
                                 y - 12 - len(lines) * line_height if y >= 12 + len(lines) * line_height
                                 else y + 12))
            for offset in (-w, 0, w):
                center = x + offset
                cv2.circle(layer, (center, y), 2, (245, 247, 250, 255), -1)
                for line, label in enumerate(lines):
                    tw = cv2.getTextSize(label, font, scale, 1)[0][0]
                    left = center - tw // 2
                    top = first_y + line * line_height
                    cv2.rectangle(layer, (left - 3, top), (left + tw + 3, top + line_height - 1),
                                  (22, 26, 35, 255), -1)
                    cv2.putText(layer, label, (left, top + text_height + 2),
                                font, scale, (245, 247, 250, 255), 1, cv2.LINE_AA)
        marked = layer[:, :, 3] != 0
        image[marked] = layer[marked, :3]
        self._draw_crosshair(image, _POLICY_CROSSHAIR_RGB, wrap_vertical=True)
        return image
