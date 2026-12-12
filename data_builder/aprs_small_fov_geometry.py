"""Certified bounds for sampled target visibility on and off the APRS action grid."""

from heapq import heappop, heappush
from math import pi, sin

import numpy as np

from camera.hikvision import pan_delta
from data_builder.aprs_visibility import EPS, box_angles, frustum_planes
from tools.aprs_annotator.geometry import HFOV, VFOV, box_visibility, pose
from tools.aprs_annotator.small_fov_catalog import (
    ACTION_SPACE,
    STOP_THRESHOLD,
    unit_rays,
)

SAMPLES = 256


def legal_poses(row):
    yaws = [pan_delta(row["Pt_Theta"] + offset, 0) for offset in ACTION_SPACE[0]]
    pitches = [row["Pt_Phi"] + offset for offset in ACTION_SPACE[1] if -90 <= row["Pt_Phi"] + offset <= 90]
    return np.column_stack([axis.ravel() for axis in np.meshgrid(yaws, pitches)])


class BoxRays:
    def __init__(self, row):
        self.row = row
        self.left, self.right, self.bottom, self.top = box_angles(row)
        self.grids = {}

    def grid(self, size):
        if size not in self.grids:
            u = (np.arange(size) + 0.5) / size
            width, height = self.right - self.left, self.top - self.bottom
            rays = unit_rays(self.left + u * width, self.bottom + u[:, None] * height).reshape(-1, 3)
            # A block's fine rays lie within this distance of its center ray.
            radius = (width + height) * (1 / size - 1 / SAMPLES) / 2
            self.grids[size] = rays, radius
        return self.grids[size]


def grid_maximum(rays, witness=None):
    """Find the exact maximum of the annotator's 256² sample metric on the 15° grid."""
    row = rays.row
    locations = legal_poses(row)
    if witness is not None and not np.any(np.all(np.isclose(locations, list(witness.values()), rtol=0,
                                                            atol=1e-8), axis=1)):
        raise ValueError("previous witness is outside the current action lattice")
    best = witness or pose(*map(float, locations[np.argmin(
        np.square((locations[:, 0] - row["Box_Theta"] + 180) % 360 - 180)
        + np.square(locations[:, 1] - row["Box_Phi"]))]))
    value = box_visibility(row, *best.values())
    if value == 1:
        return value, best

    planes = np.stack([frustum_planes(yaw, pitch, HFOV, VFOV) for yaw, pitch in np.radians(locations)])
    coarse, radius = rays.grid(16)
    dots = (planes.reshape(-1, 3) @ coarse.T).reshape(len(locations), 4, -1).min(axis=1)
    upper = (dots >= -radius - EPS).mean(axis=1)
    # Evaluate plausible high-scoring candidates first, skipping only those
    # whose certified upper bound cannot improve the exact current maximum.
    order = np.argsort(-(dots >= 0).sum(axis=1), kind="stable")
    for index in order:
        if upper[index] <= value:
            continue
        candidate = pose(*map(float, locations[index]))
        score = box_visibility(row, *candidate.values())
        if score > value:
            value, best = score, candidate
            if value == 1:
                break
    return value, best


def continuous_fit(rays, grid_best, *, max_cells=16000):
    """Find an 80% witness or certify impossibility over continuous yaw/pitch."""
    row = rays.row
    center_yaw = (rays.left + rays.right) / 2
    center_pitch = (rays.bottom + rays.top) / 2
    for yaw, pitch in ((row["Box_Theta"], row["Box_Phi"]), tuple(grid_best.values()),
                       (np.degrees(center_yaw), np.degrees(center_pitch))):
        value = box_visibility(row, yaw, pitch)
        if value >= STOP_THRESHOLD:
            return "reachable", pose(pan_delta(yaw, 0), pitch), value

    cells = []
    # Pitch changes rotate the horizontal normals only through the forward
    # term; they rotate both vertical normals by the full pitch change.
    pitch_scale = np.array([sin(np.radians(HFOV / 2))] * 2 + [1, 1])[:, None]

    def visit(yaw, pitch, dy, dp):
        normals = frustum_planes(yaw, pitch, HFOV, VFOV)
        slack = 2 * sin(dy / 2) + pitch_scale * (2 * sin(dp / 2))
        for size in (16, 32, 64, 128, SAMPLES):
            samples, radius = rays.grid(size)
            dots = normals @ samples.T
            upper = float((dots >= -slack - radius - EPS).all(axis=0).mean())
            if upper < STOP_THRESHOLD:
                return None
            if (dots >= -radius).all(axis=0).mean() >= STOP_THRESHOLD:
                candidate = pose(pan_delta(float(np.degrees(yaw)), 0), float(np.degrees(pitch)))
                value = box_visibility(row, *candidate.values())
                if value >= STOP_THRESHOLD:
                    return candidate, value
            if radius < max(dy, dp) * 0.45:
                break
        heappush(cells, (-upper, dy + dp, yaw, pitch, dy, dp))
        return None

    result = visit(center_yaw, 0, pi, pi / 2)
    if result:
        return "reachable", *result
    for _ in range(max_cells):
        if not cells:
            return "unreachable", None, None
        _, _, yaw, pitch, dy, dp = heappop(cells)
        if dy >= dp:
            children = ((yaw - dy / 2, pitch, dy / 2, dp), (yaw + dy / 2, pitch, dy / 2, dp))
        else:
            children = ((yaw, pitch - dp / 2, dy, dp / 2), (yaw, pitch + dp / 2, dy, dp / 2))
        for child in children:
            result = visit(*child)
            if result:
                return "reachable", *result
    return ("unresolved" if cells else "unreachable"), None, None


def continuous_pitch_sweep(rays, *, max_cells=20000):
    """Tighten near-threshold cases by bounding each fine ray's pitch interval over yaw."""
    u = (np.arange(SAMPLES) + 0.5) / SAMPLES
    longitude = rays.left + u * (rays.right - rays.left)
    latitude = rays.bottom + u[:, None] * (rays.top - rays.bottom)
    cos_lat, up = np.cos(latitude), np.sin(latitude)
    center = (rays.left + rays.right) / 2
    tan_h = np.tan(np.radians(HFOV / 2))
    v_half = np.radians(VFOV / 2)

    def sweep(yaw, span):
        heading = longitude - yaw
        edges = np.array([heading - span, heading + span])
        cos_edges = np.cos(edges)
        # Bound the cosine at both endpoints and every possible extremum.
        far = np.where(abs((heading % (2 * pi)) - pi) <= span + EPS, -1, cos_edges.min(axis=0))
        near = np.where(abs((heading + pi) % (2 * pi) - pi) <= span + EPS, 1, cos_edges.max(axis=0))
        q_min, q_max = cos_lat * far, cos_lat * near
        x_min = cos_lat * np.where(abs((heading + pi / 2) % pi - pi / 2) <= span + EPS,
                                   0, np.abs(np.sin(edges)).min(axis=0))
        # For a fixed ray, beta=atan2(up,q) is the pitch that puts it on
        # the horizontal image midline. Horizontal FOV can shrink the
        # allowed pitch interval around beta further than vertical FOV.
        beta_a, beta_b = np.arctan2(up, q_min), np.arctan2(up, q_max)
        max_norm = np.hypot(up, np.maximum(abs(q_min), abs(q_max)))
        can_fit_horizontally = x_min <= tan_h * max_norm + EPS
        ratio = np.maximum(0.0, x_min - EPS) / np.maximum(tan_h * max_norm, EPS)
        half = np.minimum(v_half, np.arccos(np.minimum(1.0, ratio))) + EPS
        start = np.maximum(-pi / 2, np.minimum(beta_a, beta_b) - half)
        end = np.minimum(pi / 2, np.maximum(beta_a, beta_b) + half)
        possible = (start <= end) & can_fit_horizontally
        starts, ends = np.sort(start[possible]), np.sort(end[possible])
        if not len(starts):
            return 0.0, 0.0
        overlap = np.arange(1, len(starts) + 1) - np.searchsorted(ends, starts, side="left")
        best = np.argmax(overlap)
        return overlap[best] / SAMPLES**2, starts[best]

    # Mirror symmetry of the ERP box about center yaw makes one half-turn sufficient.
    cells = [(center + pi / 2, pi / 2)]
    for _ in range(max_cells):
        if not cells:
            return "unreachable", None, None
        yaw, span = cells.pop()
        upper, _ = sweep(yaw, span)
        if upper < STOP_THRESHOLD:
            continue
        value, pitch = sweep(yaw, 0)
        if value >= STOP_THRESHOLD:
            candidate = pose(pan_delta(float(np.degrees(yaw)), 0), float(np.degrees(pitch)))
            exact = box_visibility(rays.row, *candidate.values())
            if exact >= STOP_THRESHOLD:
                return "reachable", candidate, exact
        split = span / 2
        cells.extend(((yaw + split, split), (yaw - split, split)))
    return ("unresolved" if cells else "unreachable"), None, None
