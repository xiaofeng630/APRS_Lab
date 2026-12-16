import math
import unittest

import numpy as np

from data_builder.spatial_smoke_geometry import (
    gain,
    legal_moves,
    pixel_areas,
    relative_pose,
    view_mask,
)


class SpatialGeometryTest(unittest.TestCase):
    def test_areas_and_extreme_gains(self):
        width, height = 360, 180
        self.assertAlmostEqual(pixel_areas(width, height).sum() * width, 4 * math.pi)
        view = view_mask(0, 0, 0, width, height)
        empty = np.zeros_like(view)
        self.assertEqual(gain(empty, view)["new_fraction"], 1)
        self.assertEqual(gain(view, view)["new_fraction"], 0)
        self.assertEqual(gain(view, view)["overlap_fraction"], 1)
        partial = gain(view, view_mask(15, 0, 0, width, height))
        self.assertTrue(0 < partial["new_fraction"] < 1)
        self.assertAlmostEqual(partial["new_fraction"] + partial["overlap_fraction"], 1)

    def test_seam_and_boundaries(self):
        self.assertTrue(np.array_equal(view_mask(179, 0, 179, 360, 180),
                                       view_mask(-181, 0, 179, 360, 180)))
        self.assertEqual(relative_pose((179, 10), (-179, -5)),
                         {"delta_yaw": 2, "delta_pitch": -15})
        self.assertTrue(any(m["delta_theta"] == 15 and m["delta_phi"] == 15
                            for m in legal_moves(0, 0)))
        moves = legal_moves(179, 90)
        self.assertTrue(all(-90 <= m["pitch"] <= 90 for m in moves))
        self.assertTrue(all((m["delta_theta"], m["delta_phi"]) != (0, 0) for m in moves))
        self.assertEqual(len({(m["yaw"], m["pitch"]) for m in moves}), len(moves))


if __name__ == "__main__":
    unittest.main()
