"""Regression tests for the APRS Test search-stage metrics."""

import unittest

from evaluation.aprs_test import (
    angle_distance,
    official_metrics,
    score_track,
    strict_move,
    summarize,
)
from models.inference import Inference, SFTAction


class APRSTestMetrics(unittest.TestCase):
    def test_great_circle_wrap_and_latitude(self):
        self.assertAlmostEqual(angle_distance((179, 0), (-179, 0)), 2)
        self.assertAlmostEqual(angle_distance((0, 80), (180, 80)), 20)
        self.assertAlmostEqual(angle_distance((0, 90), (135, 90)), 0)
        self.assertAlmostEqual(angle_distance((0, 0), (180, 0)), 180)

    def test_stop_and_detection_are_distinct(self):
        row = {"Box_Theta": 0, "Box_Phi": 0, "Img_W": 360, "Img_H": 180,
               "Box_X": 175, "Box_Y": 85, "Box_W": 10, "Box_H": 10}

        def episode(yaws, ending):
            return {"end_reason": ending,
                    "steps": [{"inference_seconds": 1} for _ in yaws],
                    "observations": [{"yaw": yaw, "pitch": 0, "coverage": 0.1,
                                      "repeat_pixels": 0, "view_pixels": 10} for yaw in yaws]}

        success = episode((-90, 0), "model_stop")
        success["metrics"] = score_track(success, row, True)
        self.assertEqual(success["metrics"]["first_detection_frame"], 1)
        self.assertAlmostEqual(success["metrics"]["actual_path_deg"], 90)
        self.assertAlmostEqual(success["metrics"]["shortest_path_deg"], 90)
        self.assertAlmostEqual(success["metrics"]["spl_search"], 1)
        self.assertTrue(success["metrics"]["success"])

        failure = episode((-90, 0, -90), "model_stop")
        failure["metrics"] = score_track(failure, row, True)
        self.assertTrue(failure["metrics"]["detected"])
        self.assertEqual(failure["metrics"]["failure_reason"], "wrong_stop")
        self.assertEqual(failure["metrics"]["revisits"], 1)
        self.assertAlmostEqual(failure["metrics"]["actual_path_deg"], 180)

        timeout = episode((-90, 0), "step_limit")
        timeout["metrics"] = score_track(timeout, row, True)
        self.assertTrue(timeout["metrics"]["detected"])
        self.assertFalse(timeout["metrics"]["success"])
        summary = summarize({"success": success, "failure": failure, "timeout": timeout}, 3)
        self.assertEqual(summary["cr"], 2 / 3)
        self.assertEqual(summary["tdr"], 1)
        self.assertEqual(summary["sr_search"], 1 / 3)
        self.assertEqual(summary["as_search"], 2)
        self.assertAlmostEqual(summary["spl_search"], 1 / 3)
        self.assertTrue(all(entry["value"] is None for entry in official_metrics().values()))

    def test_off_grid_action_rejected_without_snapping(self):
        def request(*args, **kwargs):
            return Inference("test", 0, "", SFTAction("move", 10, 0, 10, 0), None, "test", None)
        result = strict_move(request, None, None, "object", pan=0, tilt=0)
        self.assertIsNone(result.action)
        self.assertIn("15°", result.validation_error)


if __name__ == "__main__":
    unittest.main()
