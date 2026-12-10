import base64
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests
from PIL import Image

from camera.hikvision import Observation, Pose
from evaluation import CHAT_TEMPLATE
from evaluation.compare import compare
from evaluation.diagnose_exp002 import (
    compare_ids,
    distribution,
    representative_rows,
    vllm_run,
)
from evaluation.live import run as live
from evaluation.metrics import summarize
from evaluation.offline import USER_PREFIX
from evaluation.offline import run as offline
from models.inference import SYSTEM_PROMPT


def args(**changes):
    return Namespace(**{
        "model": "base", "served_model": None, "base_url": None, "backend": "local",
        "model_revision": None, "max_tokens": 64, "temperature": 0.0, "top_p": 1.0, "timeout": 120,
        **changes,
    })


def response(model, content, finish="stop"):
    result = MagicMock()
    result.json.return_value = {"model": model, "choices": [{"message": {"content": content},
                                                            "finish_reason": finish}]}
    result.text = json.dumps(result.json.return_value)
    return result


def session(models, replies):
    mock = MagicMock()
    mock.__enter__.return_value = mock
    mock.get.return_value.json.return_value = {"data": [{"id": name} for name in models]}
    mock.post.side_effect = replies
    return mock


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def summary(self, model, mode):
        parent = self.root / model / mode
        return json.loads((max(parent.iterdir()) / "summary.json").read_text())

    def fixture_split(self):
        Image.new("RGB", (960, 720), "red").save(self.root / "rgb.png")
        Image.new("RGB", (1024, 512), "blue").save(self.root / "ego.png")
        registration = {"formatting": "sharegpt", "file_name": "test.jsonl",
                        "columns": {"system": "system", "images": "images", "messages": "conversations"}}
        (self.root / "dataset_info.json").write_text(json.dumps({"hos_test": registration}))
        rows = [
            {"scene_id": 1, "trajectory_id": "hos_1_0", "step": index,
             "orientation_deg": [0, 0], "images": ["rgb.png", "ego.png"], "system": SYSTEM_PROMPT,
             "conversations": [{"from": "human", "value": USER_PREFIX + "find a bottle"},
                               {"from": "gpt", "value": action}]}
            for index, action in enumerate(('{"action":"move","delta_theta":179,"delta_phi":8}',
                                            '{"action":"stop"}', '{"action":"stop"}', '{"action":"stop"}'))
        ]
        (self.root / "test.jsonl").write_text("\n".join(map(json.dumps, rows)))
        self.enterContext(patch.dict("evaluation.offline.SPLIT_SIZES", test=len(rows)))

    def test_offline_requests_metrics_and_comparison(self):
        self.fixture_split()
        values = ['{"action":"move","delta_theta":-179,"delta_phi":4}', '{"action":"stop"}',
                  '{"action":"move","delta_theta":0,"delta_phi":100}', "not json"]
        base = "Qwen3-VL-2B-Instruct"
        service = session([base, "aprs-exp001"], [response(base, value) for value in values]
                          + [response("aprs-exp001", value) for value in values])
        options = {"dataset_dir": self.root, "split": "test", "limit": None}
        with patch("models.inference._session", return_value=service):
            self.assertEqual(offline(args(**options), output=self.root), "completed")
            self.assertEqual(offline(args(model="exp001", **options), output=self.root), "completed")
        payload = service.post.call_args_list[0].kwargs["json"]
        self.assertEqual(payload["model"], base)
        self.assertEqual(payload["messages"][0]["content"], SYSTEM_PROMPT)
        parts = payload["messages"][1]["content"]
        self.assertEqual([parts[i]["text"] for i in (0, 2, 4)],
                         ["Current observation: ", "\nEgoSphere: ", "\nReferring instruction: find a bottle"])
        for index, size, color in ((1, (960, 720), (255, 0, 0)), (3, (1024, 512), (0, 0, 255))):
            data = parts[index]["image_url"]["url"].split(",")[1]
            with Image.open(io.BytesIO(base64.b64decode(data))) as image:
                self.assertEqual(image.size, size)
                self.assertEqual(image.getpixel((0, 0)), color)
        metrics = self.summary("base", "offline")["metrics"]
        for metric, value, count in (("json_valid_rate", 0.75, 4), ("usable_action_rate", 0.5, 4),
                                     ("action_type_accuracy", 0.5, 4), ("yaw_mae_deg", 2, 1),
                                     ("pitch_mae_deg", 4, 1), ("stop_precision", 1, 1),
                                     ("stop_recall", 1 / 3, 3)):
            self.assertEqual((metrics[metric]["value"], metrics[metric]["denominator"]), (value, count))
        result = compare(["base", "exp001"], "offline", output=self.root)
        self.assertTrue((result / "comparison.csv").is_file())
        # Same manifest and sample count with changed RGB bytes must fail comparison.
        Image.new("RGB", (960, 720), "green").save(self.root / "rgb.png")
        service.post.side_effect = [response("aprs-exp001", value) for value in values]
        with patch("models.inference._session", return_value=service):
            self.assertEqual(offline(args(model="exp001", **options), output=self.root), "completed")
        with self.assertRaisesRegex(ValueError, "ordered_image_sha256"):
            compare(["base", "exp001"], "offline", output=self.root)

    def test_wrong_model_fails_after_recording_attempt(self):
        self.fixture_split()
        service = session(["aprs-exp001"], [response("Qwen3-VL-2B-Instruct", '{"action":"stop"}')])
        with patch("models.inference._session", return_value=service):
            status = offline(args(model="exp001", dataset_dir=self.root, split="test", limit=2), output=self.root)
        self.assertEqual(status, "failed")
        self.assertEqual(service.post.call_count, 1)
        record = self.summary("exp001", "offline")
        self.assertEqual(record["error"]["type"], "model_mismatch")
        self.assertEqual(record["metrics"]["action_type_accuracy"]["numerator"], 0)
        row = json.loads((self.root / "exp001/offline" / record["run_id"] / "predictions.jsonl").read_text())
        self.assertIn("Qwen3-VL-2B-Instruct", row["raw_response"])

    def test_resume_reuses_complete_rows_and_recovers_partial_write(self):
        self.fixture_split()
        base = "Qwen3-VL-2B-Instruct"
        options = dict(dataset_dir=self.root, split="test", limit=2, retry_service_errors=True)
        service = session([base], [response(base, '{"action":"stop"}'), requests.Timeout("retry")])
        with patch("models.inference._session", return_value=service):
            self.assertEqual(offline(args(**options), output=self.root), "failed")
        directory = next((self.root / "base/offline").iterdir())
        journal = directory / "predictions.jsonl"
        original = journal.read_bytes()
        journal.write_bytes(original + b'{"partial":')
        service.post.side_effect = [response(base, '{"action":"stop"}')]
        with patch("models.inference._session", return_value=service):
            self.assertEqual(offline(args(resume=directory, **options), output=self.root), "completed")
        self.assertEqual(service.post.call_count, 3)
        self.assertEqual(journal.read_bytes().splitlines()[0], original.rstrip(b"\n"))
        self.assertEqual(len(journal.read_bytes().splitlines()), 2)

    def test_exp002_diagnosis_sample_and_angle_counts(self):
        rows = [{"scene_id": i, "trajectory_id": f"hos_{i}_0", "step": step,
                 "expected": {"action": "move", "delta_theta": 90, "delta_phi": 0} if step == 0
                 else {"action": "stop"}} for i in range(10) for step in range(2)]
        old = {("hos_9_0", 0): True}
        selected = representative_rows(rows, old)
        self.assertEqual({row["scene_id"] for row in selected}, set(range(10)))
        self.assertEqual(selected[0], rows[-2])
        summary = distribution(selected)
        self.assertEqual(summary["counts"], {"move": 5, "stop": 5})
        self.assertEqual(summary["joint_angles"], [{"theta": 90, "phi": 0, "count": 5}])
        self.assertEqual(compare_ids([1, 2, 4], [1, 2, 3])["first_difference"], 2)

    def test_exp002_diagnosis_vllm_records_raw_content_and_request_parity(self):
        from hashlib import sha256

        self.fixture_split()
        row = {"split": "train", "scene_id": 1, "trajectory_id": "hos_1_0", "step": 0,
               "images": ["rgb.png", "ego.png"], "target": "find a bottle", "expected": {"action": "stop"}}
        row["image_sha256"] = [sha256((self.root / file).read_bytes()).hexdigest() for file in row["images"]]
        reply = response("aprs-exp002", '{"action":"stop"}')
        service = session(["aprs-exp002"], [reply])
        options = args(model="exp002", directory=self.root, return_token_ids=True)
        destination = self.root / "vllm.jsonl"
        with patch("models.client._session", return_value=service):
            vllm_run(options, {"dataset_dir": str(self.root), "samples": [row]}, destination)
        payload = service.post.call_args.kwargs["json"]
        self.assertEqual(payload["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual((payload["temperature"], payload["max_tokens"], payload["return_token_ids"]), (0, 64, True))
        record = json.loads(destination.read_text())
        self.assertEqual(record["vllm_raw"], '{"action":"stop"}')
        self.assertEqual(record["raw_response"], reply.text)

    def test_incomplete_and_timeout_are_scored_and_counted(self):
        self.fixture_split()
        base = "Qwen3-VL-2B-Instruct"
        service = session([base], [requests.Timeout("test"), response(base, '{"action":"stop"}', "length")])
        with patch("models.inference._session", return_value=service):
            status = offline(args(dataset_dir=self.root, split="test", limit=2), output=self.root)
        self.assertEqual(status, "completed")
        metrics = self.summary("base", "offline")["metrics"]
        self.assertEqual(metrics["errors"], {"response_error": 1, "incomplete_response": 1})
        self.assertEqual(metrics["mean_inference_seconds"]["denominator"], 2)
        self.assertIsNone(metrics["stop_precision"]["value"])
        self.assertIsNone(summarize([])["yaw_mae_deg"]["value"])

    def live_args(self, **changes):
        return args(**{"target": "找矿泉水瓶", "scene": "lab-bottle-a", "initial_pt": [359.0, 0.0],
                       "revisit_deg": 2.0, "max_steps": 2, "camera_host": "mock", "camera_port": 8000,
                       "camera_user": "fake", "camera_password": "fake", "no_confirm": False, **changes})

    def mock_camera(self):
        camera = MagicMock()
        camera.__enter__.return_value = camera
        camera.move_absolute.side_effect = lambda pan, tilt: Pose(pan, tilt, 1.0)
        image = np.full((48, 64, 3), 95, dtype=np.uint8)
        camera.observe.side_effect = [Observation(image, pan, tilt, 1.0, 40, 30, 64, 48, "test", i)
                                      for i, (pan, tilt) in enumerate([(359, 0), (0, 1), (1, 2)])]
        return camera

    def test_live_continuous_move_then_stop_requires_confirmation(self):
        base = "Qwen3-VL-2B-Instruct"
        service = session([base], [response(base, '{"action":"move","delta_theta":1,"delta_phi":1}'),
                                   response(base, '{"action":"stop"}')])
        camera = self.mock_camera()
        with patch("models.inference._session", return_value=service):
            result = live(self.live_args(), output=self.root, camera_factory=lambda *a, **k: camera,
                          confirm=lambda _: False)
        self.assertEqual(result, "completed")
        self.assertEqual(camera.move_absolute.call_args_list[1].args, (0, 1))
        record = self.summary("base", "live")
        self.assertTrue(record["metrics"]["model_stopped"])
        self.assertFalse(record["human_confirmed_success"])
        self.assertEqual(record["metrics"]["total_rotation_deg"], 2)
        self.assertEqual(record["metrics"]["revisits"], 1)
        parent = self.root / "base/live" / record["run_id"]
        self.assertTrue((parent / record["final_rgb"]).is_file())
        with Image.open(parent / "step-0001/egosphere.png") as ego:
            self.assertEqual(ego.size, (1024, 512))
            self.assertEqual(ego.getpixel((512, 256)), (77, 226, 255))

    def test_live_max_steps_captures_final_view_and_bad_action_never_moves(self):
        base = "Qwen3-VL-2B-Instruct"
        camera = self.mock_camera()
        factory = lambda *a, **k: camera
        service = session([base], [response(base, '{"action":"move","delta_theta":1,"delta_phi":1}'),
                                   response(base, '{"action":"move","delta_theta":0,"delta_phi":180}')])
        with patch("models.inference._session", return_value=service):
            self.assertEqual(live(self.live_args(max_steps=1, no_confirm=True), output=self.root,
                                  camera_factory=factory), "completed")
            record = self.summary("base", "live")
            self.assertEqual(record["reason"], "max_steps")
            self.assertEqual(record["metrics"]["observations"], 2)
            self.assertEqual(record["final_rgb"], "final/rgb.png")
            self.assertIsNone(record["human_confirmed_success"])
            self.assertEqual(live(self.live_args(initial_pt=None), output=self.root, camera_factory=factory),
                             "failed")
        self.assertEqual(camera.move_absolute.call_count, 2)
        self.assertEqual(self.summary("base", "live")["reason"], "invalid_response")

    def test_live_motion_error_requests_stop_and_preserves_decision(self):
        base = "Qwen3-VL-2B-Instruct"
        camera = self.mock_camera()
        camera.move_absolute.side_effect = TimeoutError("camera did not settle")
        camera.stop_motion.return_value = Pose(2, 1, 1)
        service = session([base], [response(base, '{"action":"move","delta_theta":4,"delta_phi":8}')])
        with patch("models.inference._session", return_value=service):
            self.assertEqual(live(self.live_args(initial_pt=None), output=self.root,
                                  camera_factory=lambda *a, **k: camera), "failed")
        camera.stop_motion.assert_called_once()
        record = self.summary("base", "live")
        data = (self.root / "base/live" / record["run_id"] / "step-0001/step.json").read_text()
        self.assertEqual(json.loads(data)["action"]["target_pan"], 3)

    def test_chat_template_matches_training_turn_boundaries(self):
        from jinja2 import Environment

        template = Environment().from_string(CHAT_TEMPLATE.read_text())
        messages = [{"role": "system", "content": "SYSTEM"},
                    {"role": "user", "content": [{"type": "text", "text": "Current observation: "},
                                                 {"type": "image"}, {"type": "text", "text": "\nEgoSphere: "},
                                                 {"type": "image_url"},
                                                 {"type": "text", "text": "\nReferring instruction: search"}]}]
        vision = "<|vision_start|><|image_pad|><|vision_end|>"
        expected = ("<|im_start|>system\nSYSTEM<|im_end|>\n<|im_start|>user\n"
                    f"Current observation: {vision}\nEgoSphere: {vision}\nReferring instruction: search"
                    "<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(template.render(messages=messages, add_generation_prompt=True), expected)
        messages.append({"role": "assistant", "content": '{"action":"stop"}'})
        self.assertEqual(template.render(messages=messages, add_generation_prompt=False),
                         expected + '{"action":"stop"}<|im_end|>')


if __name__ == "__main__":
    unittest.main()
