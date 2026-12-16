import unittest
import numpy as np
from data_builder.action_spatial_smoke import center, pose_after
from data_builder.spatial_smoke_geometry import view_mask, gain

class ActionSpatialTest(unittest.TestCase):
    def test_wrap_and_coordinates(self):
        self.assertEqual(pose_after([175, 0], [10, 5]), [-175, 5])
        self.assertEqual(center([-175, 5], 175)[0], [527.778, 472.222])
        self.assertTrue(np.array_equal(view_mask(179, 80, 0, 480, 240), view_mask(-181, 80, 0, 480, 240)))

    def test_boundary_and_gain(self):
        for action in ([0, 0], [5, 5], [3, 0], [55, 0]):
            with self.assertRaises(ValueError):
                pose_after([0, 90], action)
        mask = view_mask(0, 85, 0, 480, 240)
        self.assertEqual(gain(mask, mask)['new_fraction'], 0)
        self.assertEqual(gain(np.zeros_like(mask), mask)['new_fraction'], 1)

if __name__ == '__main__':
    unittest.main()
