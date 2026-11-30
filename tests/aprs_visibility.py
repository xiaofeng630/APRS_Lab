"""Continuous spherical box containment for the APRS teacher test."""

import heapq
import math

import numpy as np

# Dot-product slack for unit rays and unit planes, about 6e-9 degrees at a boundary.
EPS = 1e-10


def box_angles(row):
    """Unwrapped longitude interval and latitude interval, in radians."""
    width, height = row["Img_W"], row["Img_H"]
    x, y, w, h = (row[key] for key in ("Box_X", "Box_Y", "Box_W", "Box_H"))
    if not (0 < w <= width and h > 0 and 0 <= y < y + h <= height):
        raise ValueError("invalid box extent in the panorama")
    start = (x % width) / width * math.tau - math.pi
    return start, start + w / width * math.tau, math.pi * (0.5 - (y + h) / height), math.pi * (0.5 - y / height)


def frustum_planes(yaw, pitch, hfov, vfov):
    """Inward unit plane normals, with world axes right, up and forward."""
    tan_h, tan_v = (math.tan(math.radians(value / 2)) for value in (hfov, vfov))
    sy, cy, sp, cp = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
    forward = np.array([cp * sy, sp, cp * cy])
    right = np.array([cy, 0, -sy])
    up = np.array([-sp * sy, cp, -sp * cy])
    return np.array([
        (tan_h * forward + right) / math.hypot(tan_h, 1),
        (tan_h * forward - right) / math.hypot(tan_h, 1),
        (tan_v * forward + up) / math.hypot(tan_v, 1),
        (tan_v * forward - up) / math.hypot(tan_v, 1),
    ])


def sinusoid_min(a, b, low, high):
    """Minimize a*sin(t)+b*cos(t) over a closed angular interval."""
    stationary = low + (np.arctan2(a, b) + np.pi - low) % math.tau
    ends = np.minimum(a * math.sin(low) + b * math.cos(low),
                      a * math.sin(high) + b * math.cos(high))
    return np.where(stationary <= high, -np.hypot(a, b), ends)


def frame_margin(box, planes):
    """Minimum signed dot product over all four view planes and the entire box."""
    left, right, bottom, top = box
    x, up, z = planes.T
    # cos(latitude) >= 0, so longitude can be minimized first for each plane.
    horizontal = sinusoid_min(x, z, left, right)
    return float(sinusoid_min(up, horizontal, bottom, top).min())


def fit_pose(box, hfov, vfov):
    """Find a witness, or certify no fit by bounding the margin over yaw/pitch cells."""
    left, right, bottom, top = box
    yaw, pitch = (left + right) / 2, (bottom + top) / 2
    if frame_margin(box, frustum_planes(yaw, pitch, hfov, vfov)) >= -EPS:
        return (yaw, pitch), None
    tan_h, tan_v = (math.tan(math.radians(value / 2)) for value in (hfov, vfov))
    half_diagonal = math.atan(math.hypot(tan_h, tan_v))
    if top - bottom > 2 * half_diagonal + 2 * EPS:
        return None, "latitude span exceeds the camera diagonal angular diameter"

    # Any fitting view contains the box center, so its pitch differs from the
    # box-center latitude by at most the frustum's half diagonal.
    low = max(-math.pi / 2, pitch - half_diagonal - EPS)
    high = min(math.pi / 2, pitch + half_diagonal + EPS)
    cells = []

    def add_cell(y, p, dy, dp):
        margin = frame_margin(box, frustum_planes(y, p, hfov, vfov))
        # Unit plane normals rotate by at most dy + dp within this cell.
        if margin + dy + dp >= -EPS:
            heapq.heappush(cells, (-(margin + dy + dp), margin, y, p, dy, dp))

    add_cell(yaw, (low + high) / 2, math.pi, (high - low) / 2)
    for _ in range(20_000):
        if not cells:
            return None, "no yaw/pitch can contain the spherical box (bounded pose search)"
        _, margin, y, p, dy, dp = heapq.heappop(cells)
        if margin >= -EPS:
            return (y, p), None
        if dy >= dp:
            add_cell(y - dy / 2, p, dy / 2, dp)
            add_cell(y + dy / 2, p, dy / 2, dp)
        else:
            add_cell(y, p - dp / 2, dy, dp / 2)
            add_cell(y, p + dp / 2, dy, dp / 2)
    return None, "containment feasibility unresolved within the pose search budget"


def box_mask(box, yaw, width, height):
    """ERP pixel centers in the original box, in the EgoSphere frame."""
    left, right, bottom, top = box
    lon = yaw + math.tau * ((np.arange(width) + 0.5) / width - 0.5)
    lat = math.pi * (0.5 - (np.arange(height)[:, None] + 0.5) / height)
    return ((lon - left) % math.tau <= right - left) & (lat >= bottom) & (lat <= top)


def visible_fraction(box, mask, current, planes):
    count = int(mask.sum())
    if count:
        return int(np.count_nonzero(mask & current)) / count
    # Small boxes can fall between ERP pixel centers. Sample rays within the
    # box against the same current frustum planes in that case.
    left, right, bottom, top = box
    u = (np.arange(32) + 0.5) / 32
    lon, lat = np.meshgrid(left + (right - left) * u, bottom + (top - bottom) * u)
    rays = np.stack((np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)), axis=-1)
    return float(np.all(rays @ planes.T >= -EPS, axis=-1).mean())
