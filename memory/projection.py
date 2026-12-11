"""针孔相机与 ERP 画布之间的采样。"""

import math
from numbers import Integral

import cv2
import numpy as np

from camera.hikvision import Observation


def erp_pixel_to_angles(x, y, width, height):
    """Convert continuous ERP pixel-edge coordinates to APRS yaw/pitch degrees."""
    return (x % width) * 360 / width - 180, 90 - y * 180 / height


def perspective_angles(x, y, yaw, pitch):
    """Map pinhole rays (x right, y down, z=1) to longitude and latitude in radians."""
    yaw, pitch = map(math.radians, (yaw, pitch))
    forward = math.cos(pitch) + y * math.sin(pitch)
    up = math.sin(pitch) - y * math.cos(pitch)
    return yaw + np.arctan2(x, forward), np.arctan2(up, np.hypot(x, forward))


def erp_to_perspective(panorama, yaw, pitch, width, height, hfov, vfov):
    """采样左缘为 -180° 的 APRS 全景图，返回 RGB 及源像素坐标。"""
    src_h, src_w = panorama.shape[:2]
    x = (2 * (np.arange(width) + 0.5) / width - 1) * math.tan(math.radians(hfov / 2))
    y = (2 * (np.arange(height)[:, None] + 0.5) / height - 1) * math.tan(math.radians(vfov / 2))
    lon, lat = perspective_angles(x, y, yaw, pitch)

    map_x = ((lon / math.tau + 0.5) * src_w - 0.5).astype(np.float32)
    map_y = np.clip((0.5 - lat / np.pi) * src_h - 0.5, 0, src_h - 1).astype(np.float32)
    if max(src_h, src_w, width, height) < 32767:
        rgb = cv2.remap(panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    else:
        rgb = _sample_large_erp(panorama, map_x, map_y)
    return rgb, map_x, map_y


def _sample_large_erp(panorama, map_x, map_y):
    """Bilinear sampling above OpenCV remap's signed 16-bit image size limit."""
    height, width = panorama.shape[:2]
    rgb = np.empty((*map_x.shape, 3), dtype=np.uint8)
    for start in range(0, len(map_x), 64):
        rows = slice(start, start + 64)
        x, y = map_x[rows], map_y[rows]
        x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
        dx, dy = (x - x0)[..., None], (y - y0)[..., None]
        x0 %= width
        x1, y1 = (x0 + 1) % width, np.minimum(y0 + 1, height - 1)
        top = panorama[y0, x0] * (1 - dx) + panorama[y0, x1] * dx
        bottom = panorama[y1, x0] * (1 - dx) + panorama[y1, x1] * dx
        rgb[rows] = np.rint(top * (1 - dy) + bottom * dy).astype(np.uint8)
    return rgb


def perspective_to_erp(
    observation: Observation, width: int = 1024, height: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """返回 uint8 RGB (H, W, 3) 与 bool Mask (H, W)。

    画布从左向右为 Pan 0°–360°，从上向下为 Tilt +90°–−90°。
    像素中心位于各自角度区间的中点。已观测的黑色像素仍计入 Mask。
    """
    rgb = observation.rgb
    src_w, src_h = observation.width, observation.height
    if rgb.dtype != np.uint8 or rgb.shape != (src_h, src_w, 3):
        raise ValueError("Observation.rgb 必须是与元数据尺寸一致的三通道 uint8 RGB")
    if not all(isinstance(size, Integral) and 0 < size < 32767
               for size in (src_w, src_h, width, height)):
        raise ValueError("源图和 ERP 的宽高必须是 [1, 32766] 内的整数（OpenCV remap 限制）")
    pan, tilt, hfov, vfov = observation.pan, observation.tilt, observation.hfov, observation.vfov
    if not math.isfinite(pan) or not -90 <= tilt <= 90:
        raise ValueError("Pan 必须有限，Tilt 必须在 [-90°, 90°] 内")
    if not (0 < hfov < 180 and 0 < vfov < 180):
        raise ValueError("针孔相机的 HFOV、VFOV 必须在 (0°, 180°) 内")

    lon = 2 * np.pi * (np.arange(width) + 0.5) / width
    lat = np.pi / 2 - np.pi * (np.arange(height) + 0.5) / height
    heading = lon - math.radians(pan % 360)
    pitch = math.radians(tilt)

    # x 右 / y 下 / z 前。R_wc = Ry(pan) @ Rx(tilt)。
    # 先以相对经度消去 Pan，再旋转到相机坐标，等价于对世界射线乘 R_wc.T。
    cos_lat = np.cos(lat)[:, None]
    sin_lat = np.sin(lat)[:, None]
    sin_pitch, cos_pitch = math.sin(pitch), math.cos(pitch)
    x = cos_lat * np.sin(heading)
    forward = cos_lat * np.cos(heading)
    y = sin_pitch * forward - cos_pitch * sin_lat
    z = cos_pitch * forward + sin_pitch * sin_lat

    tan_h = math.tan(math.radians(hfov) / 2)
    tan_v = math.tan(math.radians(vfov) / 2)
    if min(tan_h, tan_v) == 0:
        raise ValueError("FOV 太小，半角无法用浮点数表示")
    mask = (z > 0) & (np.abs(x) <= z * tan_h) & (np.abs(y) <= z * tan_v)

    # FOV 指完整传感画幅，边界在 -0.5 和 size-0.5，中心在 (size-1)/2。
    # 先将方向归一到 [-1,1]，在窄 FOV 时也不需要构造可能极大的像素焦距。
    map_x = np.full(mask.shape, -1, dtype=np.float32)
    map_y = np.full(mask.shape, -1, dtype=np.float32)
    depth = z[mask]
    map_x[mask] = (src_w - 1) / 2 + (src_w / 2) * ((x[mask] / depth) / tan_h)
    map_y[mask] = (src_h - 1) / 2 + (src_h / 2) * ((y[mask] / depth) / tan_v)

    # 对有效画幅内的半像素边缘复用边缘颜色。几何 Mask 单独决定哪些射线有效。
    projected = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    projected[~mask] = 0
    return projected, mask
