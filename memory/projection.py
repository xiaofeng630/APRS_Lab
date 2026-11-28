"""用针孔相机把一个 RGB Observation 反向采样到 ERP 画布。"""

import math
from numbers import Integral

import cv2
import numpy as np

from camera.hikvision import Observation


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
