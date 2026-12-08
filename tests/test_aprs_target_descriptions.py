import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from tools.aprs_annotator.describe_targets import crop_target, describe_image, parse_descriptions
from tools.aprs_annotator.targets import ERP_SIZE, TargetStore, export_samples


class TargetDescriptionsTest(unittest.TestCase):
    def test_response_requires_the_exact_ids_and_preserves_object_relative_directions(self):
        row = {"number": 2, "category": "标牌", "description": "找到门右侧的白色标牌。"}
        self.assertEqual(parse_descriptions(json.dumps({"targets": [row]}), {2: None})[2]["description"],
                         row["description"])
        for description in ("找到画面右侧的白色标牌。", "找到门上方的标牌，而非右侧墙上的标牌。"):
            screen = {**row, "description": description}
            self.assertEqual(parse_descriptions(json.dumps({"targets": [screen]}), {2: None})[2]["description"], "")
        for rows in ([], [row, row], [{**row, "number": 1}], [{**row, "bbox_xyxy": [0, 0, 9, 9]}]):
            with self.assertRaises(ValueError):
                parse_descriptions(json.dumps({"targets": rows}), {2: None})

    def test_wrap_crop_uses_pixels_from_both_ends(self):
        image = Image.new("RGB", (400, 160), "red")
        image.paste("blue", (200, 0, 400, 160))
        crop = crop_target(image, [390, 70, 410, 90])
        self.assertEqual(crop.size, (116, 116))
        self.assertEqual(crop.getpixel((57, 58)), (0, 0, 255))
        self.assertEqual(crop.getpixel((58, 58)), (255, 0, 0))

    def test_one_request_preserves_human_fields_and_caches_abstentions(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, annotations, cache, samples = (root / name for name in
                                                     ("panoramas", "annotations", "cache", "samples"))
            for folder in (dataset, annotations, cache, samples):
                folder.mkdir()
            name = "source.png"
            Image.new("RGB", ERP_SIZE).save(dataset / name)
            store = TargetStore(dataset, annotations)
            targets = [
                {"id": "a" * 32, "bbox_xyxy": [2990, 1500, 3090, 1540], "description": "找到门上的标牌。"},
                {"id": "b" * 32, "bbox_xyxy": [5970, 1500, 6150, 1540], "category": "出口"},
                {"id": "c" * 32, "bbox_xyxy": [2990, 1500, 3090, 1540]},
            ]
            store.save({"image": name, "status": "done", "revision": 0, "targets": targets})
            args = SimpleNamespace(model="qwen4-max", crops="small", retry_unresolved=False)
            calls = []

            def request(body):
                parts = body["input"][0]["content"]
                self.assertEqual(sum(part["type"] == "input_image" for part in parts), 4)
                self.assertIn('"number": 2', parts[0]["text"])
                self.assertNotIn('"number": 1', parts[0]["text"])
                calls.append(body["model"])
                return {"analysis": json.dumps({"targets": [
                    {"number": 2, "category": "标牌", "description": "找到绿色的出口指示牌。"},
                    {"number": 3, "category": "", "description": "", "reason": "看不清"},
                ]}), "model": "qwen4-max"}, None

            first = describe_image(store, name, cache, args, request)
            self.assertEqual(first["filled_targets"], [2])
            self.assertEqual(first["unresolved_targets"], {3: "看不清"})
            resumed = TargetStore(dataset, annotations)
            second = describe_image(resumed, name, cache, args, request)
            self.assertFalse(second["requested"])
            self.assertEqual(calls, ["qwen4-max"])
            manual, generated, empty = resumed.docs[name]["targets"]
            self.assertEqual(manual["description"], targets[0]["description"])
            self.assertEqual(generated["category"], targets[1]["category"])
            self.assertEqual(generated["bbox_xyxy"], targets[1]["bbox_xyxy"])
            self.assertFalse(generated["description_reviewed"])
            self.assertEqual(empty["description"], "")
            report = export_samples(resumed, samples, 42)
            self.assertEqual([row["status"] for row in report["rows"]],
                             ["exported", "exported", "missing_description"])
