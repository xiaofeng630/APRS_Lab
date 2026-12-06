"""Exercise the teacher loop and journals without an API connection."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from data_builder import dog_teacher as teacher


class DogTeacherTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source, self.output = root / "samples", root / "result"
        sample = self.source / "sample_000001"
        sample.mkdir(parents=True)
        self.metadata = {
            "sample_id": sample.name, "description": "blue target", "panorama_size": [6080, 3040],
            "hfov_deg": teacher.HFOV, "vfov_deg": teacher.VFOV, "rgb_size": list(teacher.RGB_SIZE),
            "bbox_xyxy": [3020, 1500, 3060, 1540], "source_sha256": "a" * 64,
            "initial_yaw_deg": 0, "initial_pitch_deg": 0, "final_yaw_deg": 0, "final_pitch_deg": 0,
        }
        self.meta_path = sample / "meta.json"
        self.meta_path.write_text(json.dumps(self.metadata))
        (sample / "prompt.txt").write_text("blue target")
        Image.new("RGB", (6080, 3040), "blue").save(sample / "panorama.png")
        Image.new("RGB", teacher.RGB_SIZE, "red").save(sample / "initial_rgb.jpg")
        self.entry = teacher.sample_list(self.source, 1, 42)[0]
        self.args = SimpleNamespace(model=teacher.DEFAULT_MODEL, max_steps=8)

    @staticmethod
    def reply(action):
        analysis = json.dumps({"observation": "test view", "reasoning": "test reason", "action": action})
        return {"model": teacher.DEFAULT_MODEL, "requested": True, "analysis": analysis,
                "usage": {"total_tokens": 3}, "elapsed_seconds": 0.25}, "{}"

    def run_sample(self, request):
        return teacher.run_sample(self.source, self.output, self.entry, self.args, request)

    def test_eighth_move_is_executed_and_all_saved_requests_replay(self):
        move = {"action": "move", "delta_theta": 8, "delta_phi": 0}
        request = Mock(return_value=self.reply(move))
        doc = self.run_sample(request)
        self.assertEqual(request.call_count, 8)
        content = request.call_args_list[0].args[0]["input"][0]["content"]
        self.assertEqual([part["type"] for part in content], ["input_text", "input_image", "input_image"])
        self.assertNotIn("3020", content[0]["text"])
        self.assertEqual(doc["end_reason"], "step_limit")
        self.assertEqual(doc["metrics"]["first_80pct_step"], 0)
        self.assertEqual(doc["observations"][-1]["orientation"], teacher.pose(64, 0))
        self.assertEqual(len(doc["observations"]), 9)
        self.assertEqual(doc["steps"][-1]["action"], move)
        self.assertFalse(doc["success"])
        self.assertEqual(doc["metrics"]["usage"]["total_tokens"], 24)
        self.assertEqual(doc["metrics"]["inference_seconds"], 2.0)
        frames = self.output / self.entry["sample_id"] / "trajectory"
        with Image.open(frames / doc["observations"][0]["rgb"]) as rgb:
            self.assertEqual(rgb.size, teacher.RGB_SIZE)
            self.assertEqual(rgb.getpixel((0, 0)), (254, 0, 0))
        with Image.open(frames / doc["observations"][-1]["egosphere"]) as memory:
            self.assertEqual(memory.size, teacher.ERP_SIZE)
            self.assertEqual(memory.getpixel((0, 0)), (0, 0, 0))
        replay = Mock(side_effect=AssertionError("saved request was resent"))
        self.assertEqual(self.run_sample(replay), doc)
        replay.assert_not_called()

    def test_wrong_stop_keeps_final_observation_and_no_move(self):
        self.metadata["initial_yaw_deg"] = 90
        self.meta_path.write_text(json.dumps(self.metadata))
        self.entry = teacher.sample_list(self.source, 1, 42)[0]
        request = Mock(return_value=self.reply({"action": "stop"}))
        doc = self.run_sample(request)
        request.assert_called_once()
        self.assertEqual(doc["end_reason"], "model_stop")
        self.assertEqual(len(doc["observations"]), 1)
        self.assertTrue(doc["metrics"]["wrong_stop"])
        self.assertEqual(doc["steps"][0]["before"], doc["steps"][0]["after"])

    def test_unknown_request_is_never_resent(self):
        request = Mock(side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            self.run_sample(request)
        request.reset_mock()
        doc = self.run_sample(request)
        request.assert_not_called()
        self.assertEqual(doc["end_reason"], "interrupted_request")
        self.assertEqual(doc["metrics"]["model_requests"], 1)


if __name__ == "__main__":
    unittest.main()
