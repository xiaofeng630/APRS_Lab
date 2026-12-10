import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from data_builder.aprs_visibility import box_angles
from data_builder.hos_fov_pilot import CAMERAS, ERP_SIZE
from evaluation.hos_rollout import paired_outcomes, review_track, run_track, summarize
from memory.projection import erp_to_perspective
from models.inference import Inference, parse_action


class HOSRolloutTests(unittest.TestCase):
    def test_completion_rate_uses_early_stop_without_target_annotations(self):
        tracks = {}
        for i, (reason, decisions) in enumerate(
            [("model_stop", 9), ("model_stop", 10), ("step_limit", 10), ("invalid_action", 2), ("api_error", 1)]
        ):
            doc = {
                "observations": [{"coverage": 0.02}],
                "steps": [{"inference_seconds": 0.1}] * decisions,
                "end_reason": reason,
            }
            review_track(doc, CAMERAS["SmallFOV"], None)
            tracks[str(i)] = doc

        summary = summarize(tracks, 5)
        self.assertEqual(summary["search_completions"], 1)
        self.assertEqual(summary["search_failures"], 4)
        self.assertEqual(summary["cr"], 0.2)
        self.assertEqual(summary["mean_completed_steps"], 9)
        self.assertEqual(summary["step_distribution"], {1: 1, 2: 1, 9: 1, 10: 2})
        self.assertIsNone(summary["sr"])
        self.assertIsNone(summary["tdr"])
        self.assertIsNone(summarize(tracks, 6)["cr"])

        large = {**tracks, "0": tracks["1"], "1": tracks["0"]}
        pairs = paired_outcomes(tracks, {"exp007": large, "exp006": tracks}, "search_completed", "both_completed")
        self.assertEqual(pairs, {"both_completed": 0, "only_large": 1, "only_small": 1, "both_failed": 3, "pending": 0})

    def test_move_renders_next_model_input_and_terminal_move_does_not_count_as_stop(self):
        camera = CAMERAS["SmallFOV"]
        panorama = np.random.default_rng(7).integers(0, 256, (128, 256, 3), dtype=np.uint8)
        task = {"initial_pose_deg": [350, 0], "instruction": "A target in the original panorama"}
        poses = [(350, 0), (20, 5), (40, 5)]
        actions = [
            '{"action":"move","delta_theta":30,"delta_phi":5}',
            '{"action":"move","delta_theta":20,"delta_phi":0}',
        ]
        inputs = []

        def request(rgb, ego, instruction, *, pan, tilt):
            index = len(inputs)
            self.assertEqual((pan, tilt), poses[index])
            self.assertEqual(instruction, task["instruction"])
            expected, _, _ = erp_to_perspective(panorama, pan, tilt, *camera[2], *camera[:2])
            np.testing.assert_array_equal(rgb, expected)
            inputs.append(ego)
            raw = actions[index]
            return Inference("aprs-exp006", 0.1, raw, parse_action(raw, pan=pan, tilt=tilt), None, "local", None)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            track = run_track(path, "exp006", "hos_0_0", task, panorama, 2, request)
            self.assertEqual(track["end_reason"], "step_limit")
            observations = track["observations"]
            self.assertEqual([(o["yaw"], o["pitch"]) for o in observations], poses)
            self.assertGreater(observations[1]["coverage"], observations[0]["coverage"])
            self.assertGreater(observations[1]["repeat_pixels"], 0)
            self.assertEqual(inputs[0].shape, (ERP_SIZE[1], ERP_SIZE[0], 3))
            self.assertFalse(np.array_equal(inputs[0], inputs[1]))
            with Image.open(path / observations[1]["egosphere"]) as image:
                np.testing.assert_array_equal(inputs[1], np.asarray(image))

        box = box_angles(dict(Img_W=360, Img_H=180, Box_X=237, Box_Y=84, Box_W=4, Box_H=2))
        review_track(track, camera, box)
        self.assertTrue(track["metrics"]["detected"])
        self.assertEqual(track["metrics"]["first_detection_frame"], 2)
        self.assertFalse(track["metrics"]["success"])
        self.assertEqual(track["metrics"]["failure_reason"], "step_limit")

    def test_stop_scoring_requires_shared_target_annotation_and_handles_panorama_seam(self):
        camera = CAMERAS["SmallFOV"]
        box = box_angles(dict(Img_W=360, Img_H=180, Box_X=357, Box_Y=88, Box_W=6, Box_H=4))
        doc = {
            "observations": [{"yaw": 0, "pitch": 0, "coverage": 0.02}],
            "steps": [{"inference_seconds": 0.1}], "end_reason": "model_stop",
        }
        review_track(doc, camera, None)
        self.assertIsNone(doc["metrics"]["success"])
        review_track(doc, camera, box)
        self.assertTrue(doc["metrics"]["wrong_stop"])
        self.assertFalse(doc["metrics"]["detected"])
        doc["observations"][0]["yaw"] = 180
        review_track(doc, camera, box)
        self.assertTrue(doc["metrics"]["success"])
        self.assertTrue(doc["metrics"]["final_fully_in_frame"])
        self.assertEqual(doc["metrics"]["first_detection_frame"], 0)
