"""CPU-only storage, replay and per-step input equivalence regression."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from data_builder.hos_fov_pilot import file_hash
from evaluation.aprs_replay import Replay
from evaluation.hos_rollout import run_track
from models.inference import Inference, SFTAction


class LightweightTests(unittest.TestCase):
    def test_lightweight_input_identity_rewind_and_no_images(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            panorama = np.random.default_rng(42).integers(
                0, 256, (64, 128, 3), dtype=np.uint8
            )
            source = root / "dataset/panoramas/scene.png"
            source.parent.mkdir(parents=True)
            Image.fromarray(panorama).save(source)
            task = {"instruction": "object", "initial_pose_deg": [179, 75]}
            inputs = []

            def request(rgb, ego, instruction, *, pan, tilt):
                inputs.append((rgb.copy(), ego.copy(), pan, tilt))
                action = (
                    SFTAction("move", 15, -15, -166, 60)
                    if len(inputs) % 2
                    else SFTAction("stop", 0, 0, pan, tilt)
                )
                return Inference(
                    "mock", 0.1, "original response", action, None, "local", None
                )

            camera = (52.76, 31.18, (96, 54))
            with patch("evaluation.hos_rollout.ERP_SIZE", (96, 48)):
                full = run_track(
                    root / "full",
                    "exp008",
                    "test-000000",
                    task,
                    panorama,
                    3,
                    request,
                    camera=camera,
                    numbered=True,
                )
                light = run_track(
                    root / "light",
                    "exp008",
                    "test-000000",
                    task,
                    panorama,
                    3,
                    request,
                    camera=camera,
                    numbered=True,
                    save_images=False,
                )
            for a, b in zip(inputs[:2], inputs[2:], strict=True):
                self.assertTrue(np.array_equal(a[0], b[0]))
                self.assertTrue(np.array_equal(a[1], b[1]))
                self.assertEqual(a[2:], b[2:])
            self.assertEqual(full, light)
            self.assertFalse(list((root / "light").rglob("*.png")))
            light["source"] = {"panorama_id": "scene.png"}
            trajectory = root / "light/exp008/test-000000/trajectory.json"
            trajectory.write_text(json.dumps(light))
            plan = {
                "dataset": str(root / "dataset"),
                "scene_sha256": {"scene.png": file_hash(source)},
                "camera": camera,
                "egosphere_size": [96, 48],
            }
            (root / "light/manifest.json").write_text(json.dumps(plan))
            replay = Replay(root / "light")
            for i in (1, 0, 1):
                rgb, ego = replay.frame(trajectory, i)
                self.assertTrue(np.array_equal(rgb, inputs[i][0]))
                self.assertTrue(np.array_equal(ego, inputs[i][1]))
            light["observations"][1]["rgb_sha256"] = "0" * 64
            trajectory.write_text(json.dumps(light))
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "pixel identity"):
                    replay.frame(trajectory, 1)
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                Replay(root / "light").frame(trajectory, 0)

    def test_lightweight_batch_failure_retry_and_resume(self):
        from evaluation.aprs_test import run_full

        row = {
            "Filename": "scene.png",
            "Box_Theta": 0,
            "Box_Phi": 0,
            "Img_W": 64,
            "Img_H": 32,
            "Box_X": 30,
            "Box_Y": 15,
            "Box_W": 2,
            "Box_H": 2,
        }
        tasks = {
            f"test-{i:06d}": {
                "instruction": str(i),
                "category": "EGO",
                "initial_pose_deg": [0, 0],
                "annotation": {},
                "small_fov_reachable": True,
            }
            for i in range(2)
        }
        catalog = {"tasks": {n: {"official": row} for n in tasks}, "statistics": {}}
        error = Inference("mock", 1, "timeout", None, "timeout", "local", None)
        stop = Inference(
            "mock", 1, "stop", SFTAction("stop", 0, 0, 0, 0), None, "local", None
        )
        with (
            TemporaryDirectory() as tmp,
            patch("evaluation.aprs_test.check_adapter"),
            patch("evaluation.hos_rollout.ERP_SIZE", (48, 24)),
            patch("evaluation.aprs_test.CAMERA", (52.76, 31.18, (48, 27))),
        ):
            root = Path(tmp)
            dataset = root / "dataset"
            output = root / "output"
            output.mkdir()
            image = dataset / "panoramas/scene.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (64, 32)).save(image)
            plan = {
                "selection": "benchmark",
                "camera": [52.76, 31.18, [48, 27]],
                "storage_mode": "lightweight",
                "scene_sha256": {"scene.png": file_hash(image)},
            }
            with patch("evaluation.aprs_test.publish", return_value={}):
                from unittest.mock import Mock

                request = Mock(side_effect=[error, stop])
                run_full(
                    dataset,
                    output,
                    None,
                    "http://unused",
                    None,
                    plan,
                    tasks,
                    catalog,
                    request,
                )
                self.assertEqual(request.call_count, 2)
                request.reset_mock()
                request.side_effect = [stop]
                run_full(
                    dataset,
                    output,
                    None,
                    "http://unused",
                    None,
                    plan,
                    tasks,
                    catalog,
                    request,
                )
                self.assertEqual(request.call_count, 1)
                request.reset_mock()
                run_full(
                    dataset,
                    output,
                    None,
                    "http://unused",
                    None,
                    plan,
                    tasks,
                    catalog,
                    request,
                )
                request.assert_not_called()
            self.assertFalse(list(output.rglob("*.png")))
            self.assertFalse((output / "panoramas").exists())
            self.assertEqual(len(list(output.glob("exp008/*/trajectory.json"))), 2)
            (dataset / "subsets").mkdir()
            for subset, names in {
                "original_200": ["test-000000"],
                "additional_200": ["test-000001"],
                "all_400": list(tasks),
            }.items():
                (dataset / f"subsets/{subset}.json").write_text(json.dumps(names))
            (output / "manifest.json").write_text(json.dumps(plan))
            from evaluation.aprs_replay import subsets

            summary = subsets(output, dataset)["subsets"]
            self.assertEqual(summary["all_400"]["completed"], 2)
            self.assertEqual(summary["original_200"]["completed"], 1)
            self.assertEqual(summary["additional_200"]["completed"], 1)

    def test_http_virtual_image_does_not_write_file(self):
        from io import BytesIO
        from unittest.mock import Mock

        from evaluation.aprs_replay import Handler

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            output = root / "run"
            output.mkdir()
            image = dataset / "panoramas/scene.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (64, 32), (50, 100, 150)).save(image)
            with Image.open(image) as im:
                panorama = np.asarray(im.convert("RGB"))
            from evaluation.replay_frames import Frames

            _rgb, ego, state = Frames(
                panorama, [52.76, 31.18, [48, 27]], [48, 24], True
            ).capture(0, 0)
            folder = output / "exp008/test-000001"
            folder.mkdir(parents=True)
            (folder / "trajectory.json").write_text(
                json.dumps(
                    {
                        "task_id": "test-000001",
                        "observations": [state],
                        "source": {"panorama_id": "scene.png"},
                    }
                )
            )
            (output / "manifest.json").write_text(
                json.dumps(
                    {
                        "dataset": str(dataset),
                        "camera": [52.76, 31.18, [48, 27]],
                        "egosphere_size": [48, 24],
                        "scene_sha256": {"scene.png": file_hash(image)},
                    }
                )
            )
            handler = Handler.__new__(Handler)
            handler.replay = Replay(output)
            handler.respond = Mock()
            handler.path = "/exp008/test-000001/00_egosphere.png"
            handler.do_GET()
            body, mime = handler.respond.call_args.args
            self.assertEqual(mime, "image/png")
            with Image.open(BytesIO(body)) as im:
                self.assertTrue(np.array_equal(np.asarray(im), ego))
            self.assertFalse(list(output.rglob("*.png")))

    def test_exception_preserves_partial_json_and_still_propagates(self):
        with (
            TemporaryDirectory() as tmp,
            patch("evaluation.hos_rollout.ERP_SIZE", (48, 24)),
        ):
            root = Path(tmp)

            def request(*args, **kwargs):
                raise TimeoutError("timeout")

            with self.assertRaises(TimeoutError):
                run_track(
                    root,
                    "exp008",
                    "test-000001",
                    {"instruction": "object", "initial_pose_deg": [0, 0]},
                    np.zeros((32, 64, 3), np.uint8),
                    2,
                    request,
                    camera=(52.76, 31.18, (48, 27)),
                    save_images=False,
                )
            doc = json.loads(
                (root / "exp008/test-000001/partial_trajectory.json").read_text()
            )
            self.assertEqual(doc["end_reason"], "task_error")
            self.assertIn("timeout", doc["exception"])
            self.assertEqual(len(doc["observations"]), 1)
            self.assertFalse(list(root.rglob("*.png")))


if __name__ == "__main__":
    unittest.main()
