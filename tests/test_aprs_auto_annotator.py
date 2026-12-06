"""Exercise the local preannotation entry point with a recorded-shape response."""

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from tools.aprs_annotator import auto


class AutoAnnotatorTest(unittest.TestCase):
    def test_full_erp_request_and_seam_box_output(self):
        target = {"category": "椅子", "description": "找到柜子旁的椅子", "size_category": "small",
                  "target_kind": "spatial", "related_objects": [{"object": "柜子", "relation": "在柜子旁"}],
                  "bbox_norm_xyxy": [950, 400, 50, 600]}
        payload = {
            "status": "completed", "model": "fixture",
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": json.dumps({"targets": [
                    target, target, {**target, "bbox_norm_xyxy": [10, 900, 30, 100]},
                ]})},
            ]}],
            "usage": {"input_tokens": 90, "output_tokens": 10, "total_tokens": 100},
        }
        session = MagicMock()
        session.__enter__.return_value = session
        session.post.return_value.status_code = 200
        session.post.return_value.text = json.dumps(payload)

        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            for filename in ("first.JPG", "second.JPG"):
                Image.new("RGB", (200, 100), "green").save(dataset / filename)
            checksums = {path: path.read_bytes() for path in dataset.glob("*.JPG")}
            with (patch.object(auto, "_session", return_value=session),
                  patch.object(auto, "remote_connection", return_value=("https://example.test/v1", "fixture-token")),
                  patch("sys.argv", ["auto", "--dataset", str(dataset)])):
                self.assertEqual(auto.main(), 0)

            self.assertEqual(session.post.call_count, 2)
            for call in session.post.call_args_list:
                contents = call.kwargs["json"]["input"][0]["content"]
                encoded = contents[1]["image_url"].split(",", 1)[1]
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as upload:
                    self.assertEqual(upload.size, (200, 100))

            summary_path, = (dataset / "auto_annotations").glob("run-*/summary.json")
            summary = json.loads(summary_path.read_text())
            self.assertEqual(summary["usage"]["requests"], 2)
            self.assertEqual(summary["usage"]["total_tokens"], 200)
            for path, contents in checksums.items():
                self.assertEqual(path.read_bytes(), contents)
                output = summary_path.parent / path.name
                info = json.loads((output / "annotations.json").read_text())
                self.assertFalse(info["target_count_met"])
                self.assertEqual(len(info["rejected"]), 2)
                target_file = json.loads((output / "targets/01.json").read_text())
                self.assertEqual(target_file["bbox_pixel_xyxy_segments"], [[190, 40, 200, 60], [0, 40, 10, 60]])
                self.assertEqual(target_file["center"], {"yaw_deg": -180, "pitch_deg": 0})
                for filename, size in (("panorama_boxed.jpg", (200, 100)), ("targets/01.jpg", (1920, 1080))):
                    with Image.open(output / filename) as image:
                        self.assertEqual(image.size, size)
