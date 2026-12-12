"""Geometry checks for the independent APRS Test dataset builder."""

import unittest

from data_builder.aprs_small_fov_geometry import (
    BoxRays,
    continuous_fit,
    continuous_pitch_sweep,
    grid_maximum,
    legal_poses,
)
from tools.aprs_annotator.geometry import box_visibility


def make_row(width, height):
    return {"Img_W": 3600, "Img_H": 1800, "Box_X": 1800 - width * 5, "Box_Y": 900 - height * 5,
            "Box_W": width * 10, "Box_H": height * 10, "Pt_Theta": 7.5, "Pt_Phi": 7.5,
            "Box_Theta": 0, "Box_Phi": 0}


class TestSmallFOVGeometry(unittest.TestCase):
    def test_continuous_pose_distinguishes_two_exclusions(self):
        for width, height, expected in ((50, 31, "reachable"), (100, 60, "unreachable")):
            with self.subTest(width=width, height=height):
                row = make_row(width, height)
                rays = BoxRays(row)
                score, best = grid_maximum(rays)
                self.assertLess(score, 0.8)
                status, witness, visible = continuous_fit(rays, best)
                self.assertEqual(status, expected)
                if witness:
                    self.assertEqual(visible, box_visibility(row, *witness.values()))
                    self.assertGreaterEqual(visible, 0.8)

    def test_grid_maximum_matches_brute_force_for_seam_and_poles(self):
        cases = (
            {**make_row(55, 36), "Box_X": 3430, "Box_Theta": -169.5, "Pt_Theta": 179.5},
            {**make_row(80, 29), "Box_Y": 10, "Box_Phi": 74.5, "Pt_Phi": 84},
            {**make_row(48, 46), "Box_Y": 1300, "Box_Phi": -63, "Pt_Phi": -89},
        )
        for row in cases:
            score, best = grid_maximum(BoxRays(row))
            brute = max(box_visibility(row, yaw, pitch) for yaw, pitch in legal_poses(row))
            self.assertEqual(score, brute)
            self.assertEqual(score, box_visibility(row, *best.values()))

    def test_pitch_sweep_certifies_near_threshold_exclusion(self):
        row = {**make_row(24, 40), "Img_W": 1920, "Img_H": 960,
               "Box_X": 697, "Box_Y": 398, "Box_W": 115, "Box_H": 207,
               "Box_Theta": -38.54, "Box_Phi": -4.03}
        self.assertEqual(continuous_pitch_sweep(BoxRays(row)), ("unreachable", None, None))


if __name__ == "__main__":
    unittest.main()
