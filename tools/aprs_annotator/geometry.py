"""PTZ geometry and display-only APRS overlays."""

import math
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image

from camera.hikvision import Observation, pan_delta
from data_builder.aprs_search import STOP_VISIBLE_FRACTION, close_pose, coverage_metrics
from data_builder.aprs_visibility import (
    EPS,
    box_angles,
    box_mask,
    frame_margin,
    frustum_planes,
    visible_fraction,
)
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective, perspective_to_erp

HFOV, VFOV = 52.76, 31.18
RGB_SIZE = (1920, 1080)
ERP_SIZE = (1920, 960)


def pose(yaw, pitch):
    return {"yaw_deg": yaw, "pitch_deg": pitch}


def move_to(current, u, v, action_space=None, *, fine=False):
    """Convert normalized display coordinates to the nearest reachable PTZ move."""
    if not all(type(value) in (int, float) and 0 <= value <= 1 for value in (u, v)):
        raise ValueError("点击坐标必须在全景图内")
    yaw, pitch = current["yaw_deg"], current["pitch_deg"]
    desired = pose(360 * u - 180, 90 - 180 * v)
    dy = round(pan_delta(desired["yaw_deg"], yaw))
    dy = 180 if dy == -180 else dy
    dp = round(desired["pitch_deg"] - pitch)
    dp = max(math.ceil(-90 - pitch), min(math.floor(90 - pitch), dp))
    if fine:
        dy = round(pan_delta(desired["yaw_deg"], yaw), 1)
        dy = 180 if dy == -180 else dy
        dp = round((desired["pitch_deg"] - pitch), 1)
        dp = max(math.ceil(-900 - 10 * pitch) / 10, min(math.floor(900 - 10 * pitch) / 10, dp))
    if action_space is not None:
        yaws, pitches = action_space
        dy = min(yaws, key=lambda offset: (abs(pan_delta(desired["yaw_deg"], yaw + offset)), abs(offset)))
        dp = min((offset for offset in pitches if -90 <= pitch + offset <= 90),
                 key=lambda offset: (abs(desired["pitch_deg"] - pitch - offset), abs(offset)))
    action = {"action": "move", "delta_theta": dy, "delta_phi": dp}
    return desired, action, pose(pan_delta(yaw + dy, 0), pitch + dp)


def box_visibility(row, yaw, pitch, *, hfov=HFOV, vfov=VFOV):
    """Sample equal-area cells in the original ERP pixel box against the view frustum."""
    u = (np.arange(256) + 0.5) / 256
    lon = ((row["Box_X"] + row["Box_W"] * u) / row["Img_W"] - 0.5) * math.tau
    lat = (0.5 - (row["Box_Y"] + row["Box_H"] * u[:, None]) / row["Img_H"]) * math.pi
    heading = lon - math.radians(yaw)
    sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
    x = np.cos(lat) * np.sin(heading)
    forward = np.cos(lat) * np.cos(heading)
    y = sp * forward - cp * np.sin(lat)
    z = cp * forward + sp * np.sin(lat)
    return float(np.mean((z > 0) & (abs(x) <= z * math.tan(math.radians(hfov / 2)))
                         & (abs(y) <= z * math.tan(math.radians(vfov / 2)))))


class Scene:
    def __init__(self, dataset, row, camera=(HFOV, VFOV, RGB_SIZE), teacher_metrics=False):
        self.hfov, self.vfov, self.rgb_size = camera
        self.teacher_metrics = teacher_metrics
        self.row = row
        fields = ("Pt_Theta", "Pt_Phi", "Box_Theta", "Box_Phi", "Box_X", "Box_Y", "Box_W", "Box_H")
        missing = [key for key in fields if row[key] is None or not math.isfinite(row[key])]
        if missing:
            raise ValueError("缺少有效标注：" + "、".join(missing))
        if not (abs(row["Pt_Theta"]) <= 180 and abs(row["Pt_Phi"]) <= 90
                and abs(row["Box_Theta"]) <= 180 and abs(row["Box_Phi"]) <= 90):
            raise ValueError("原始朝向超出球面角度范围")
        if not (0 < row["Box_W"] <= row["Img_W"]
                and 0 <= row["Box_Y"] < row["Box_Y"] + row["Box_H"] <= row["Img_H"]):
            raise ValueError("原始目标框尺寸超出全景图范围")
        if not (row["Description"] or "").strip() or not row["image_path"]:
            raise ValueError("缺少目标描述或全景图路径")

        with Image.open(dataset / row["image_path"]) as image:
            if image.size != (row["Img_W"], row["Img_H"]):
                raise ValueError("原图尺寸和标注不一致")
            self.panorama = np.asarray(image.convert("RGB"))
        self.display = cv2.resize(self.panorama, ERP_SIZE, interpolation=cv2.INTER_LINEAR)
        if teacher_metrics:
            self.box = box_angles(row)
            self.target_mask = box_mask(self.box, math.radians(row["Pt_Theta"]), *ERP_SIZE)
        self.clear()

    def clear(self):
        self.memory = EgoSphere(*ERP_SIZE, center_on_initial_pan=True)
        self.seen = np.zeros(ERP_SIZE[::-1], dtype=bool)
        self.previous_mask = None

    def render_rgb(self, orientation):
        yaw, pitch = orientation["yaw_deg"], orientation["pitch_deg"]
        rgb, _, _ = erp_to_perspective(self.panorama, yaw, pitch, *self.rgb_size, self.hfov, self.vfov)
        return rgb

    def observe(self, orientation, index, *, rgb=None):
        yaw, pitch = orientation["yaw_deg"], orientation["pitch_deg"]
        if rgb is None:
            rgb = self.render_rgb(orientation)
        view = Observation(rgb, yaw, pitch, 1.0, self.hfov, self.vfov, *self.rgb_size, "", index)
        if self.teacher_metrics:
            history, poses = self.memory.mask, self.memory.trajectory
        _, centered = self.memory.update(view)
        if self.teacher_metrics:
            planes = frustum_planes(math.radians(yaw), math.radians(pitch), self.hfov, self.vfov)
            margin = frame_margin(self.box, planes)
            fraction = visible_fraction(self.box, self.target_mask, centered, planes)
            current_pose = (yaw, pitch)
            self.metrics = {**coverage_metrics(centered, self.previous_mask, history),
                            "box_visible_fraction": fraction, "visibility_threshold_met": fraction >= STOP_VISIBLE_FRACTION,
                            "box_fully_visible": margin >= -EPS, "containment_margin": margin,
                            "revisit": any(close_pose(current_pose, old) for old in poses),
                            "immediate_backtrack": (len(poses) >= 2 and close_pose(current_pose, poses[-2])
                                                    and not close_pose(current_pose, poses[-1]))}
            self.previous_mask = centered
        # Project in the original panorama frame as well for pixel-aligned blind search.
        _, self.current = perspective_to_erp(replace(view, pan=yaw + 180), *ERP_SIZE)
        self.seen |= self.current
        return rgb

    @staticmethod
    def pixel(orientation):
        w, h = ERP_SIZE
        yaw, pitch = orientation["yaw_deg"], orientation["pitch_deg"]
        return round((yaw + 180) / 360 * w), min(h - 1, round((90 - pitch) / 180 * h))

    def preview(self, orientation, steps, aids):
        w, h = ERP_SIZE
        image = self.display.copy()
        if not aids["panorama"]:
            image[~self.seen] = 0
        if aids["grid_trail"]:
            for yaw in range(-180, 180, 30):
                x, _ = self.pixel(pose(yaw, 0))
                cv2.line(image, (x, 0), (x, h - 1), (85, 105, 118), 1)
            for pitch in range(-60, 61, 30):
                _, y = self.pixel(pose(0, pitch))
                cv2.line(image, (0, y), (w - 1, y), (85, 105, 118), 1)
            for step in steps:
                if step["action"]["action"] != "move":
                    continue
                first, second = step["before"], step["after"]
                yaw = first["yaw_deg"] + step["action"]["delta_theta"]
                x0, y0 = self.pixel(first)
                x1, y1 = self.pixel(pose(yaw, second["pitch_deg"]))
                for shift in (-w, 0, w):
                    cv2.arrowedLine(image, (x0 + shift, y0), (x1 + shift, y1),
                                    (255, 181, 64), 2, cv2.LINE_AA, tipLength=0.12)
        if aids["target"]:
            row = self.row
            x = (row["Box_X"] % row["Img_W"]) * w / row["Img_W"]
            y = row["Box_Y"] * h / row["Img_H"]
            box_w, box_h = row["Box_W"] * w / row["Img_W"], row["Box_H"] * h / row["Img_H"]
            cx, cy = self.pixel(pose(row["Box_Theta"], row["Box_Phi"]))
            for shift in (-w, 0, w):
                cv2.rectangle(image, (round(x) + shift, round(y)),
                              (round(x + box_w) + shift, round(y + box_h)), (255, 104, 141), 3)
                cv2.drawMarker(image, (cx + shift, cy), (255, 104, 141), cv2.MARKER_TILTED_CROSS, 20, 3)

        # An inner contour with wraparound yaw and no artificial polar edge.
        tiled = np.pad(self.current.astype(np.uint8), ((1, 1), (0, 0)), mode="edge")
        tiled = np.pad(tiled, ((0, 0), (1, 1)), mode="wrap")
        inner = cv2.erode(tiled, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
        image[self.current & ~inner.astype(bool)] = (74, 224, 255)
        x, y = self.pixel(orientation)
        for shift in (-w, 0, w):
            cv2.drawMarker(image, (x + shift, y), (74, 224, 255), cv2.MARKER_CROSS, 25, 3)
        return image
