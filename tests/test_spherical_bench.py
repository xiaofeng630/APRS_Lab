import unittest
import numpy as np
from data_builder.spherical_bench import box_center, pix, pt_at, relative_points
from data_builder.aprs_visibility import box_angles, box_mask
from camera.hikvision import pan_delta

class SphericalBenchTest(unittest.TestCase):
    def test_seam_box_center_and_mask(self):
        row = {'Img_W': 1920, 'Img_H': 960, 'Box_X': 1900., 'Box_Y': 440., 'Box_W': 80., 'Box_H': 80.}
        yaw, pitch = box_center(row)
        self.assertAlmostEqual(yaw, -176.25)
        self.assertEqual(pitch, 0)
        mask = box_mask(box_angles(row), 0., 480, 240)
        self.assertGreater(mask[:, 0].sum(), 0)
        self.assertGreater(mask[:, -1].sum(), 0)

    def test_pixel_center_and_cases(self):
        a, b, name = relative_points(3)
        self.assertEqual(name, 'seam')
        self.assertAlmostEqual(pan_delta(b[0], a[0]), 10)
        a, b, _ = relative_points(8)
        self.assertAlmostEqual(pan_delta(b[0], a[0]), -10)
        for p in ([175, 70], [-175, -10], [0, 0]):
            measured = pt_at(pix(p))
            self.assertLess(abs(pan_delta(p[0], measured[0])), .2)
            self.assertLess(abs(p[1] - measured[1]), .2)

if __name__ == '__main__':
    unittest.main()
