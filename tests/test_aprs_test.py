"""Regression tests for the APRS Test search-stage metrics."""

import csv
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from requests import Response

from evaluation.aprs_test import (
    CAMERA,
    FULL,
    GENERATION,
    MAC,
    MAC_MODEL,
    SYSTEM,
    angle_distance,
    file_hash,
    official_metrics,
    read_json,
    retry_inference,
    run_full,
    score_track,
    strict_move,
    summarize,
)
from models.inference import Inference, SFTAction, infer_action


class APRSTestMetrics(unittest.TestCase):
    def test_cloud_uses_only_empty_bearer_for_explicit_http_endpoint(self):
        from models.client import _connection, _session

        base_url = "http://cloud.example.com:60532/v1"
        with patch.dict("os.environ", {"DASHSCOPE_API_KEY": "remote-key", "ACTOR_API_KEY": "local-key"}):
            endpoint, key = _connection("cloud", base_url, None)
        self.assertEqual(endpoint, base_url)
        with _session(key) as session:
            self.assertEqual(session.headers["Authorization"], "Bearer EMPTY")
            self.assertFalse(session.trust_env)
        with self.assertRaises(ValueError):
            _connection("cloud", base_url, "secret-key")
        with self.assertRaises(ValueError):
            _connection("cloud", None, None)

    def test_mac_api_preserves_double_image_protocol_and_parses_action(self):
        response = Response()
        response.status_code = 200
        response._content = json.dumps({
            "model": MAC_MODEL,
            "choices": [{"finish_reason": "stop", "message": {
                "content": '{"action":"move","delta_theta":15,"delta_phi":0}',
            }}],
            "usage": {"completion_tokens": 17},
        }).encode()
        rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        ego = np.full_like(rgb, 255)
        endpoint = "http://192.168.1.113:8000"
        with patch("models.client.requests.Session.post", autospec=True, return_value=response) as post:
            reply = strict_move(partial(infer_action, backend="lan", base_url=endpoint, served_model=MAC_MODEL,
                                        strict_response=True, system_prompt=SYSTEM, seed=42, **GENERATION),
                                rgb, ego, "the chair", pan=0, tilt=0)
        session, url = post.call_args.args
        self.assertEqual(url, f"{endpoint}/chat/completions")
        self.assertNotIn("Authorization", session.headers)
        self.assertFalse(session.trust_env)
        body = post.call_args.kwargs["json"]
        self.assertEqual({key: body[key] for key in GENERATION}, GENERATION)
        self.assertEqual(body["seed"], 42)
        self.assertEqual(body["messages"][0]["content"], SYSTEM)
        parts = body["messages"][1]["content"]
        self.assertEqual([part["type"] for part in parts], ["text", "image_url", "text", "image_url", "text"])
        self.assertNotEqual(parts[1]["image_url"], parts[3]["image_url"])
        self.assertEqual(reply.action, SFTAction("move", 15, 0, 15, 0))
        self.assertEqual(reply.usage["completion_tokens"], 17)

    def test_mac_fail_fast_archives_error_and_leaves_next_task_pending(self):
        row = {"Filename": "scene.jpg", "Box_Theta": 0, "Box_Phi": 0, "Img_W": 360, "Img_H": 180,
               "Box_X": 175, "Box_Y": 85, "Box_W": 10, "Box_H": 10}
        names = ["test-000001", "test-000002"]
        tasks = {name: {"instruction": name, "category": "EGO", "initial_pose_deg": [0, 0],
                        "annotation": {}, "small_fov_reachable": True} for name in names}
        catalog = {"tasks": {name: {"official": row} for name in names}, "statistics": {}}
        endpoint = "http://192.168.1.113:8000/v1"
        error = Inference(MAC_MODEL, 1.0, "server error body", None, "server error", "lan", None)
        request = Mock(return_value=error)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), \
                patch("evaluation.aprs_test._discover_model") as discover:
            dataset, output = Path(directory) / "dataset", Path(directory) / "output"
            output.mkdir()
            panorama = dataset / "panoramas/scene.jpg"
            panorama.parent.mkdir(parents=True)
            Image.new("RGB", (360, 180)).save(panorama)
            plan = {"selection": MAC, "camera": CAMERA, "served_model": MAC_MODEL, "fail_fast": True,
                    "scene_sha256": {"scene.jpg": file_hash(panorama)}}
            report = run_full(dataset, output, None, endpoint, None, plan, tasks, catalog, request)
            discover.assert_called_once()
            self.assertEqual(discover.call_args.args[1:], (endpoint, MAC_MODEL))
            request.assert_called_once()
            self.assertEqual(request.call_args.args[2], names[0])
            summary = report["summaries"]["exp011"]
            self.assertEqual((summary["completed"], summary["failed"], summary["pending"]), (0, 1, 1))
            failure = report["failed_tasks"][names[0]]
            step = read_json(output / failure["trajectory_url"])["steps"][0]
            self.assertEqual((step["raw_response"], step["inference_seconds"]), ("server error body", 1.0))

            names = [f"test-{index:06d}" for index in range(5)]
            tasks = {name: {**next(iter(tasks.values())), "instruction": name} for name in names}
            catalog["tasks"] = {name: {"official": row} for name in names}
            recurring = output / "consecutive"
            recurring.mkdir()
            plan.pop("fail_fast")
            plan["consecutive_api_error_limit"] = 2
            stop = Inference(MAC_MODEL, 1.0, '{"action":"stop"}', SFTAction("stop", 0, 0, 0, 0),
                             None, "lan", None)
            request.reset_mock()
            request.side_effect = [error, stop, error, error]
            report = run_full(dataset, recurring, None, endpoint, None, plan, tasks, catalog, request)
            self.assertEqual([call.args[2] for call in request.call_args_list], names[:4])
            self.assertEqual(report["pause_reason"], "连续 2 次 API 异常")
            summary = report["summaries"]["exp011"]
            self.assertEqual((summary["completed"], summary["failed"], summary["pending"]), (1, 3, 1))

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
        fine = strict_move(request, None, None, "object", pan=0, tilt=0, step=5)
        self.assertEqual(fine.action.delta_theta, 10)
        def off_grid(*args, **kwargs):
            return Inference("test", 0, "", SFTAction("move", 3, 0, 3, 0), None, "test", None)
        rejected = strict_move(off_grid, None, None, "object", pan=0, tilt=0, step=5)
        self.assertIsNone(rejected.action)
        self.assertIn("5°", rejected.validation_error)

    def test_full_pass_isolates_failures_and_resumes_only_unscored_tasks(self):
        row = {"Filename": "scene.jpg", "Box_Theta": 0, "Box_Phi": 0, "Img_W": 360, "Img_H": 180,
               "Box_X": 175, "Box_Y": 85, "Box_W": 10, "Box_H": 10}
        tasks = {
            f"test-{index:06d}": {"instruction": instruction, "category": category, "initial_pose_deg": [0, 0],
                                  "annotation": {}, "small_fov_reachable": True}
            for index, (instruction, category) in enumerate((("api", "EGO"), ("broken", "ALLO"), ("ok", "UNIQ")))
        }
        catalog = {"tasks": {name: {"official": row} for name in tasks}, "statistics": {}}
        calls = []
        stop = Inference("test", 0, "STOP", SFTAction("stop", 0, 0, 0, 0), None, "local", None)

        def request(rgb, ego, description, *, pan, tilt):
            self.assertEqual((pan, tilt), (0, 0))
            calls.append(description)
            if description == "api":
                return Inference("test", 0, "busy", None, "server busy", "local", None)
            if description == "broken":
                raise ValueError("task-specific exception")
            return stop

        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), \
                patch("evaluation.aprs_test.check_adapter"), patch("evaluation.aprs_test.sleep"):
            root = Path(directory)
            dataset, output = root / "dataset", root / "output"
            output.mkdir()
            source = dataset / "panoramas" / row["Filename"]
            source.parent.mkdir(parents=True)
            Image.new("RGB", (360, 180), (10, 20, 30)).save(source)
            plan = {"selection": FULL, "camera": CAMERA, "scene_sha256": {row["Filename"]: file_hash(source)}}
            args = dataset, output, Path("model"), "unused", {}, plan, tasks, catalog
            report = run_full(*args, partial(retry_inference, request))
            self.assertEqual(calls, ["api", "api", "api", "broken", "ok"])
            self.assertFalse(report["complete"])
            self.assertEqual(report["summaries"]["exp008"]["failed"], 2)
            failure = report["failed_tasks"]["test-000000"]
            failed_doc = read_json(output / failure["trajectory_url"])
            self.assertEqual(len(failed_doc["steps"][0]["api_attempts"]), 3)
            self.assertTrue((output / failed_doc["observations"][0]["egosphere"]).is_file())
            saved = output / "exp008/test-000002/trajectory.json"
            snap = saved.stat().st_mtime_ns
            rendezvous = Barrier(2, timeout=10)

            def resume(rgb, ego, description, *, pan, tilt):
                self.assertEqual((pan, tilt), (0, 0))
                calls.append(description)
                rendezvous.wait()
                return stop

            calls.clear()
            report = run_full(*args, resume, concurrency=2)
            self.assertCountEqual(calls, ["api", "broken"])
            self.assertTrue(report["complete"])
            self.assertEqual(report["summaries"]["exp008"]["sr_search"], 1.0)
            self.assertEqual(saved.stat().st_mtime_ns, snap)
            self.assertTrue((output / failure["trajectory_url"]).is_file())
            self.assertTrue((output / "index.html").is_file())
            with (output / "summary.csv").open() as stream:
                groups = {item["category"]: item for item in csv.DictReader(stream)}
            self.assertEqual(set(groups), {"all", "EGO", "ALLO", "UNIQ", "MULTIHOP"})
            self.assertEqual(groups["all"]["SR_search"], "1.0")


if __name__ == "__main__":
    unittest.main()
