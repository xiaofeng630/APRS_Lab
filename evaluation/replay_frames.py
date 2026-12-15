"""Shared CPU observation construction for live inference and lazy replay."""

import hashlib

from camera.hikvision import Observation
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective


def pixel_hash(pixels):
    return hashlib.sha256(pixels.tobytes()).hexdigest()


class Frames:
    def __init__(self, panorama, camera, ego_size, numbered):
        self.panorama, self.camera, self.numbered = panorama, camera, numbered
        self.memory = EgoSphere(*ego_size, center_on_initial_pan=True)
        self.index = 0

    def capture(self, yaw, pitch):
        hfov, vfov, size = self.camera
        rgb, _, _ = erp_to_perspective(self.panorama, yaw, pitch, *size, hfov, vfov)
        previous = self.memory.mask
        _, footprint = self.memory.update(
            Observation(rgb, yaw, pitch, 1.0, hfov, vfov, *size, "", self.index)
        )
        ego = self.memory.render_numbered() if self.numbered else self.memory.render()
        self.index += 1
        return (
            rgb,
            ego,
            {
                "yaw": yaw,
                "pitch": pitch,
                "coverage": self.memory.coverage,
                "view_pixels": int(footprint.sum()),
                "repeat_pixels": int((previous & footprint).sum()),
            },
        )
