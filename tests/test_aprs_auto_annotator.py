"""Exercise the local panorama builder with mocked teacher replies."""

import base64
import io
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from memory.projection import erp_to_perspective
from tools.aprs_annotator import build_dataset as builder


class AutoAnnotatorTest(unittest.TestCase):
    def test_single_image_uses_leveled_pixels_for_teacher_and_views(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, output = root / "input", root / "output"
            dataset.mkdir()
            raw = dataset / "scene.png"
            pixels = np.random.default_rng(4).integers(0, 256, (60, 120, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(raw)
            Image.new("RGB", (120, 60)).save(dataset / "other.png")
            fingerprint = sha256(raw.read_bytes()).hexdigest()
            angle = np.deg2rad(20)
            sine, cosine = np.sin(angle), np.cos(angle)
            report = root / "calibration.json"
            report.write_text(json.dumps({
                "source_sha256": fingerprint, "fitted_scene_up_original": [0, -cosine, sine],
                "old_to_leveled_rotation_matrix": [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]],
            }))
            payload = {"status": "completed", "model": "fixture", "output": [
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": json.dumps({
                    "targets": [{"category": "目标", "description": "找到目标", "size_category": "small",
                                 "target_kind": "small", "related_objects": [], "bbox_norm_xyxy": [450, 450, 550, 550]}]
                })}]}]}
            session = MagicMock()
            session.__enter__.return_value = session
            session.post.return_value.status_code = 200
            session.post.return_value.text = json.dumps(payload)
            args = ["build_dataset", "--image", str(raw), "--leveling-report", str(report),
                    "--output", str(output), "--rgb-width", "128", "--rgb-height", "72"]
            with (patch.object(builder, "_session", return_value=session),
                  patch.object(builder, "remote_connection", return_value=("https://example.test/v1", "fixture")),
                  patch("sys.argv", args)):
                self.assertEqual(builder.main(), 0)

            session.post.assert_called_once()
            group, = (output / "panoramas").iterdir()
            leveled = group / "leveled_erp.png"
            with Image.open(leveled) as image:
                corrected = np.asarray(image)
            self.assertEqual(corrected.shape, pixels.shape)
            self.assertFalse(np.array_equal(corrected, pixels))
            sent = session.post.call_args.kwargs["json"]
            self.assertEqual(sent, builder.request_body(corrected, builder.DEFAULT_MODEL))
            sample = group / "samples/01_目标"
            meta = json.loads((sample / "meta.json").read_text())
            self.assertEqual(meta["leveled_erp_path"], str(leveled))
            self.assertEqual(meta["source_image"], str(raw))
            camera = builder.camera_config(52.76, 31.18, 128, 72, 1)
            expected_view = builder.rgb_jpeg(corrected, 0, 0, camera)
            self.assertEqual((sample / "initial_rgb.jpg").read_bytes(), expected_view)
            self.assertEqual((sample / "final_rgb.jpg").read_bytes(), expected_view)
            self.assertEqual(sha256(raw.read_bytes()).hexdigest(), fingerprint)

    def test_full_erp_request_export_and_resume(self):
        target = {"category": "椅子", "description": "找到柜子旁的椅子", "size_category": "small",
                  "target_kind": "spatial", "related_objects": [{"object": "柜子", "relation": "在柜子旁"}],
                  "bbox_norm_xyxy": [970, 460, 30, 540]}
        payload = {
            "status": "completed", "model": "fixture",
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": json.dumps({"targets": [
                    target, target, {**target, "bbox_norm_xyxy": [10, 900, 30, 100]},
                    {**target, "bbox_norm_xyxy": [0, 10, 1000, 990]},
                ]})},
            ]}],
            "usage": {"input_tokens": 90, "output_tokens": 10, "total_tokens": 100},
        }
        session = MagicMock()
        session.__enter__.return_value = session
        session.post.return_value.status_code = 200
        session.post.return_value.text = json.dumps(payload)

        with tempfile.TemporaryDirectory() as temporary:
            dataset, output = Path(temporary) / "source", Path(temporary) / "output"
            dataset.mkdir()
            sizes = {"first.JPG": (200, 100), "second.png": (240, 120), "third.jpeg": (128, 64)}
            for filename, size in sizes.items():
                Image.new("RGB", size, "green").save(dataset / filename)
            (dataset / "broken.jpeg").write_text("unreadable")
            original = {path: path.read_bytes() for path in dataset.iterdir()}
            args = ["build_dataset", "--dataset", str(dataset), "--output", str(output)]

            with (patch.object(builder, "_session", return_value=session),
                  patch.object(builder, "remote_connection",
                               return_value=("https://example.test/v1", "fixture-token")) as connect,
                  patch("sys.argv", args)):
                self.assertEqual(builder.main(), 1)
                connect.assert_called_once_with(builder.TOKEN_PLAN_CONFIG, builder.TOKEN_PLAN_URL)

            self.assertEqual(session.post.call_count, 3)
            for call, size in zip(session.post.call_args_list, sizes.values(), strict=True):
                contents = call.kwargs["json"]["input"][0]["content"]
                encoded = contents[1]["image_url"].split(",", 1)[1]
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as upload:
                    self.assertEqual(upload.size, size)

            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual((summary["completed_images"], summary["failed_images"]), (3, 1))
            self.assertEqual((summary["candidates"], summary["retained"], summary["filtered"]), (12, 3, 9))
            self.assertEqual(summary["usage"]["requests"], 3)
            self.assertEqual(summary["usage"]["total_tokens"], 300)
            self.assertEqual(summary["filter_reasons"]["visible_ratio_below_threshold"], 3)
            for path, contents in original.items():
                self.assertEqual(path.read_bytes(), contents)

            group = output / "panoramas/first.JPG"
            raw = json.loads((group / "attempts/000001.json").read_text())
            self.assertEqual(json.loads(raw["raw"]), payload)
            annotation = json.loads((group / "annotations.json").read_text())
            self.assertEqual(len(annotation["rejected"]), 2)
            sample = group / "samples/01_椅子"
            meta = json.loads((sample / "meta.json").read_text())
            self.assertEqual(meta["bbox_pixel_xyxy_segments"], [[194, 46, 200, 54], [0, 46, 6, 54]])
            self.assertEqual(meta["bbox_center_xy"], [200, 50])
            self.assertEqual((meta["initial_yaw_deg"], meta["final_yaw_deg"]), (0, -180))
            self.assertEqual((sample / "prompt.txt").read_text().strip(), target["description"])
            for name in ("initial_rgb.jpg", "final_rgb.jpg"):
                with Image.open(sample / name) as frame:
                    self.assertEqual(frame.size, (1920, 1080))

            # Recover the parsed cache from the raw response and rebuild with a different fixed camera.
            (group / "annotations.json").unlink()
            with (patch.object(builder, "remote_connection") as connect,
                  patch("sys.argv", [*args, "--zoom", "1.2", "--rgb-width", "320", "--rgb-height", "180"])):
                self.assertEqual(builder.main(), 1)
                connect.assert_not_called()
            self.assertTrue((group / "annotations.json").is_file())
            meta = json.loads((sample / "meta.json").read_text())
            self.assertEqual(meta["zoom"], 1.2)
            self.assertLess(meta["hfov_deg"], meta["base_hfov_deg"])
            with Image.open(sample / "final_rgb.jpg") as frame:
                self.assertEqual(frame.size, (320, 180))
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["usage"]["requests"], 3)
            self.assertEqual(summary["this_run"]["usage"]["requests"], 0)

    def test_projection_above_opencv_size_limit(self):
        image = np.zeros((2, 32768, 3), dtype=np.uint8)
        image[:, 0] = 200
        rgb, _, _ = erp_to_perspective(image, -180, 0, 1, 1, 52.76, 31.18)
        self.assertEqual(rgb.tolist(), [[[100, 100, 100]]])
