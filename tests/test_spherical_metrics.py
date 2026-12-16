import unittest
from evaluation.spherical_metrics import angular_error, score

class SphericalMetricsTest(unittest.TestCase):
    def test_wrap_and_pole(self):
        self.assertAlmostEqual(angular_error([179, 0], [-179, 0]), 2)
        self.assertAlmostEqual(angular_error([0, 90], [120, 90]), 0)

    def test_invalid_in_accuracy_denominator(self):
        result = score([{'prediction': '{"pan": -179, "tilt": 0}', 'label': {'pan': 179, 'tilt': 0}},
                        {'prediction': '{"pan": NaN, "tilt": 0}', 'label': {'pan': 0, 'tilt': 0}}])
        self.assertEqual(result['valid_count'], 1)
        self.assertEqual(result['invalid_count'], 1)
        self.assertEqual(result['acc_at_5'], .5)
        self.assertAlmostEqual(result['yaw_mae'], 2)

    def test_relative_execution_and_limits(self):
        r = score([{'prediction': '{"delta_pan": 4, "delta_tilt": 5}', 'start': [179, 10],
                    'label': {'delta_pan': 2, 'delta_tilt': 5}},
                   {'prediction': '{"delta_pan": 0, "delta_tilt": 100}', 'start': [0, 0],
                    'label': {'delta_pan': 0, 'delta_tilt': 0}}], relative=True)
        self.assertEqual(r['valid_count'], 1)
        self.assertAlmostEqual(r['yaw_mae'], 2)
        self.assertLess(r['mean_spherical_angular_error'], 2)

if __name__ == '__main__':
    unittest.main()
