"""Stitch the calibrated Insta360 One2 dual fisheye and level its ERP with IMU."""

import struct
from hashlib import sha256
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

MAGIC = b"8db42d694ccc418790edff439fe026bf"
UP = np.array([0., -1., 0.])
IMU_SAMPLE = np.dtype([("timestamp", "<u8"), ("accel", "<f8", (3,)), ("gyro", "<f8", (3,))])


def trailer_records(data):
    if len(data) < 78 or not data.endswith(MAGIC):
        raise ValueError("缺少有效的 Insta360 尾部")
    size = struct.unpack_from("<I", data, len(data) - 40)[0]
    if not 78 <= size <= len(data):
        raise ValueError("INSP 尾部长度无效")
    start, end = len(data) - size, len(data) - 78
    records = {}
    while end >= start:
        tag, length = struct.unpack_from("<HI", data, end)
        begin = end - length
        if begin < start or tag in records:
            raise ValueError("INSP 尾部记录无效或重复")
        records[tag] = data[begin:end]
        end = begin - 6
    if end != start - 6:
        raise ValueError("INSP 尾部记录未完整对齐")
    return records


def metadata_fields(data):
    def varint(index):
        value = 0
        for shift in range(0, 70, 7):
            if index >= len(data):
                break
            byte = data[index]
            index += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value, index
        raise ValueError("INSP 元数据 varint 无效")

    fields, index = {}, 0
    while index < len(data):
        tag, index = varint(index)
        field, wire = divmod(tag, 8)
        if wire == 0:
            value, index = varint(index)
        else:
            if wire == 2:
                size, index = varint(index)
            elif wire in (1, 5):
                size = {1: 8, 5: 4}[wire]
            else:
                raise ValueError("不支持的 INSP 元数据字段格式")
            if index + size > len(data):
                raise ValueError("INSP 元数据字段被截断")
            value = data[index:index + size]
            index += size
        fields[field] = value
    return fields


def angle(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def stable_mean(samples, shutter, settings):
    t, acc, gyro = samples["timestamp"], samples["accel"], samples["gyro"]
    if (not len(t) or np.any(t[1:] < t[:-1]) or not np.isfinite(acc).all()
            or not np.isfinite(gyro).all() or not int(t[0]) <= shutter <= int(t[-1])):
        raise ValueError("IMU 数据或首帧时间码无效")

    window = settings["window_ms"]
    spans, means = [], []
    first, last = int(t[0]), int(t[-1])
    if last - first > 60 * 1000:
        raise ValueError("IMU 时长超出静态照片校正范围")
    for start in range(first, last - window + 1, window):
        lo, hi = np.searchsorted(t, [start, start + window])
        if hi - lo < settings["min_samples"] or np.max(np.diff(t[lo:hi])) > 10:
            continue
        a, g = acc[lo:hi], gyro[lo:hi]
        mean = a.mean(axis=0)
        rms = np.sqrt(np.mean(np.sum((g - g.mean(axis=0)) ** 2, axis=1)))
        if (np.linalg.norm(mean) == 0 or rms >= settings["max_gyro_rms_rad_s"]
                or np.percentile(angle(a, mean), 95) >= settings["max_accel_p95_deg"]):
            continue
        spans.append((lo, hi, start))
        means.append(mean)
    runs = []
    for i, (lo, hi, start) in enumerate(spans):
        if runs and spans[i - 1][1] == lo and spans[i - 1][2] + window == start:
            runs[-1].append(i)
        else:
            runs.append([i])
    if not runs:
        raise ValueError("未找到可靠的 IMU 静态采样窗口")
    run = max(runs, key=lambda ids: spans[ids[-1]][1] - spans[ids[0]][0])
    lo, hi = spans[run[0]][0], spans[run[-1]][1]
    if not int(t[lo]) <= shutter <= int(t[hi - 1]):
        raise ValueError("首帧时间码未落在最长稳定 IMU 区间")
    mean = acc[lo:hi].mean(axis=0)
    drift = float(np.max(angle(np.array(means)[run], mean)))
    if drift > settings["max_window_drift_deg"]:
        raise ValueError(f"IMU 稳定区间的方向漂移过大（{drift:.3f}°）")
    return mean, {
        "samples": len(t), "selected_samples": int(hi - lo), "first_ms": first, "last_ms": last,
        "shutter_ms": shutter, "start_ms": int(t[lo]), "end_ms": int(t[hi - 1]),
        "mean_acc_g": mean.tolist(), "mean_gyro_rad_s": gyro[lo:hi].mean(axis=0).tolist(),
        "max_window_drift_deg": drift,
    }


def imu_leveling(data, calibration):
    records = trailer_records(data)
    metadata = metadata_fields(records.get(0x101, b""))
    expected = (calibration["model"], calibration["firmware"], calibration["lens_profile"])
    if (not isinstance(metadata.get(1), bytes) or sha256(metadata[1]).hexdigest() != calibration["device_sha256"]
            or tuple(metadata.get(field) for field in (2, 3, 5)) != tuple(x.encode() for x in expected)):
        raise ValueError("相机、固件或镜头配置超出 IMU 标定适用范围")
    raw_bias = metadata.get(31)
    if not isinstance(raw_bias, bytes) or len(raw_bias) != 56:
        raise ValueError("缺少已验证格式的 IMU 偏置字段")
    bias = struct.unpack("<3d", raw_bias[:24])
    if not np.allclose(bias, calibration["accel_bias_g"], rtol=0, atol=1e-8):
        raise ValueError("加速度计偏置与标定不一致")
    payload = records.get(0x300, b"")
    shutter = metadata.get(24)
    if (not payload or len(payload) % IMU_SAMPLE.itemsize or metadata.get(62, 0) != 0
            or not isinstance(shutter, int) or shutter <= 0):
        raise ValueError("缺少已验证格式的浮点 IMU 记录或首帧时间码")
    mean, report = stable_mean(np.frombuffer(payload, dtype=IMU_SAMPLE), shutter, calibration["stable"])
    corrected = mean + bias
    norm = float(np.linalg.norm(corrected))
    low, high = calibration["corrected_accel_norm_g"]
    if not low <= norm <= high or corrected[0] >= 0:
        raise ValueError(f"校正后的加速度不在标定范围（模长 {norm:.3f} g）")
    yz = corrected[1:] / -corrected[0]
    hull = np.asarray(calibration["pose_hull_yz_over_negative_x"], dtype=np.float32)
    tolerance = np.tan(np.deg2rad(calibration["pose_tolerance_deg"]))
    if cv2.pointPolygonTest(hull, tuple(float(x) for x in yz), True) < -tolerance:
        raise ValueError("IMU 姿态超出验证范围，请使用适用于该姿态的标定")
    up = np.asarray(calibration["imu_to_erp"]) @ (corrected / norm)
    v = np.cross(up, UP)
    x, y, z = v
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    matrix = np.eye(3) + skew + skew @ skew / (1 + up @ UP)
    return {**report, "method": "insta360_one2_per_image_imu", "accel_bias_g": list(bias),
            "corrected_accel_g": corrected.tolist(), "corrected_accel_norm_g": norm,
            "fitted_scene_up_original": up.tolist(), "tilt_deg": float(angle(up, UP)),
            "old_to_leveled_rotation_matrix": matrix.tolist()}


def stitch_maps(calibration):
    width, height = calibration["size"]
    half = width // 2
    longitude = ((np.arange(width) + .5) / width - .5) * 2 * np.pi
    lenses = [(cv2.Rodrigues(np.array(p[:3]))[0], np.array(p[3:5]), p[5:])
              for p in calibration["lens_parameters"]]
    maps = np.empty((2, height, width, 2), dtype=np.float32)
    blend = np.empty((height, width, 1), dtype=np.float32)
    for start in range(0, height, 128):
        rows = slice(start, min(start + 128, height))
        lon, lat = np.meshgrid(longitude, (.5 - (np.arange(rows.start, rows.stop) + .5) / height) * np.pi)
        rays = np.stack((np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)), axis=-1)
        weights = []
        for i, (rotation, center, coeffs) in enumerate(lenses):
            lens = rays @ rotation.T
            length = np.linalg.norm(lens[..., :2], axis=-1)
            theta = np.arctan2(length, lens[..., 2])
            radius = theta * np.polynomial.polynomial.polyval(theta ** 2, coeffs)
            xy = center + lens[..., :2] * (radius / length.clip(1e-12))[..., None]
            maps[i, rows] = xy
            weight = np.clip((np.deg2rad(94) - theta) / np.deg2rad(8), 0, 1)
            weight *= np.clip((1492 - radius) / 23, 0, 1)
            x, y = np.moveaxis(xy, -1, 0)
            weight *= (x >= i * half) & (x < (i + 1) * half - 1) & (y >= 0) & (y < height - 1)
            weights.append(weight)
        a, b = weights
        if np.any(a + b == 0):
            raise ValueError("拼接标定无法覆盖整个球面")
        blend[rows, :, 0] = a / (a + b)
    return maps, blend


def stitch(data, size, maps, blend):
    with Image.open(BytesIO(data)) as image:
        if image.format != "JPEG" or image.size != tuple(size) or image.getexif().get(274, 1) != 1:
            raise ValueError("INSP 主图的格式、尺寸或方向与标定不一致")
        raw = np.asarray(image.convert("RGB"))
    # Work in strips to avoid two full-size float RGB temporaries.
    erp = np.empty_like(raw)
    for start in range(0, raw.shape[0], 128):
        rows = slice(start, start + 128)
        left, right = (cv2.remap(raw, m[rows], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                       for m in maps)
        w = blend[rows]
        erp[rows] = np.rint(left * w + right * (1 - w)).astype(np.uint8)
    return erp
