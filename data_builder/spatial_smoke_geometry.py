"""Geometry primitives for the small-FOV spatial dataset.

All masks use the initial-yaw-centred EgoSphere convention. Areas are in
steradians on its ERP pixel grid, not the unweighted coverage metric.
"""

import math

import numpy as np

from camera.hikvision import Observation, pan_delta
from memory.projection import perspective_to_erp
from tools.aprs_annotator.geometry import HFOV, VFOV
from tools.aprs_annotator.small_fov_catalog import ACTION_SPACE


def legal_moves(yaw, pitch):
    """Enumerate every nonzero 15-degree MOVE accepted by the small-FOV policy."""
    if not -90 <= pitch <= 90 or not math.isfinite(yaw):
        raise ValueError("Invalid camera pose")
    return [
        {"delta_theta": dy, "delta_phi": dp,
         "yaw": pan_delta(yaw + dy, 0), "pitch": pitch + dp}
        for dy in ACTION_SPACE[0] for dp in ACTION_SPACE[1]
        if (dy != 0 or dp != 0) and -90 <= pitch + dp <= 90
    ]


def view_mask(yaw, pitch, initial_yaw, width, height):
    """Project a view using the same mapping as centered EgoSphere.update."""
    blank = np.zeros((1, 1, 3), dtype=np.uint8)
    obs = Observation(blank, pan_delta(yaw, initial_yaw) + 180, pitch,
                      1.0, HFOV, VFOV, 1, 1, "", 0)
    return perspective_to_erp(obs, width, height)[1]


def pixel_areas(width, height):
    """Exact spherical area of each ERP pixel row, in steradians."""
    edges = np.pi / 2 - np.arange(height + 1) * np.pi / height
    return (2 * np.pi / width * (np.sin(edges[:-1]) - np.sin(edges[1:])))[:, None]


def gain(history, view):
    """Return new fraction, overlap fraction and new area for one view."""
    if history.shape != view.shape or history.ndim != 2:
        raise ValueError("Masks must have identical two-dimensional shapes")
    history, view = history.astype(bool), view.astype(bool)
    weights = pixel_areas(view.shape[1], view.shape[0])
    total = float((view * weights).sum())
    if total == 0:
        raise ValueError("View does not cover any ERP pixel")
    new = float(((view & ~history) * weights).sum())
    overlap = float(((view & history) * weights).sum())
    return {"new_fraction": new / total, "overlap_fraction": overlap / total,
            "new_area_sr": new}


def relative_pose(current, reference):
    """Shortest signed yaw in [-180, 180), and unquantized pitch difference."""
    return {"delta_yaw": pan_delta(reference[0], current[0]),
            "delta_pitch": reference[1] - current[1]}
