from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from tools.aprs_annotator.targets import DEFAULT_CATEGORY, ERP_SIZE, TargetStore, clean_draft, geometry, parse_box


class HumanTargetsTest(unittest.TestCase):
    def test_seam_box_keeps_exact_pixels_and_centers_on_the_seam(self):
        box = [6079, 1500, 6081, 1540]
        target = geometry(parse_box(box))
        self.assertEqual(target["bbox_xyxy"], box)
        self.assertEqual(target["bbox_pixel_xyxy_segments"],
                         [[6079, 1500, 6080, 1540], [0, 1500, 1, 1540]])
        self.assertEqual(target["center"], {"yaw_deg": -180.0, "pitch_deg": 0.0})
        self.assertEqual(target["visible_ratio_at_final"], 1.0)

    def test_export_gate_uses_visibility_without_a_minimum_pixel_size(self):
        self.assertTrue(geometry((3040, 1520, 3041, 1521))["eligible"])
        self.assertFalse(geometry((1000, 500, 5000, 2500))["eligible"])
        for invalid in ([6080, 0, 6081, 1], [0, 0, 6081, 1], [0, 0, 1.2, 1]):
            with self.assertRaises(ValueError):
                parse_box(invalid)

    def test_raw_draft_only_keeps_user_input_and_preserves_seam_box(self):
        target = {"id": "a" * 32, "category": " 标牌 ", "description": "找到白色标牌。",
                  "bbox_xyxy": [6079, 1520, 6081, 1521], "visible_ratio_at_final": .01}
        draft = clean_draft({"status": "done", "floor": " 1 ", "targets": [target]})
        self.assertEqual(draft["floor"], "1")
        self.assertEqual(draft["targets"][0],
                         {key: value.strip() if key == "category" else value
                          for key, value in target.items() if key != "visible_ratio_at_final"})

    def test_box_is_required_while_category_and_description_are_optional(self):
        target = {"id": "a" * 32, "description": "找到白色标牌。", "bbox_xyxy": [20, 15, 24, 19]}
        for draft in (target, {**target, "category": "  "}):
            self.assertEqual(clean_draft({"status": "done", "targets": [draft]})["targets"][0]["category"],
                             DEFAULT_CATEGORY)
        self.assertEqual(clean_draft({"status": "done", "targets": [{**target, "description": " "}]})
                         ["targets"][0]["description"], "")
        with self.assertRaises(ValueError):
            clean_draft({"status": "done", "targets": [{**target, "bbox_xyxy": None}]})

    def test_category_suggestions_keep_saved_categories_after_deletion_and_restart(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, annotations = root / "panoramas", root / "annotations"
            dataset.mkdir()
            annotations.mkdir()
            Image.new("RGB", ERP_SIZE).save(dataset / "first.png")
            (dataset / "second.png").hardlink_to(dataset / "first.png")
            store = TargetStore(dataset, annotations)
            target = {"id": "a" * 32, "category": " 标牌 ", "description": "找到白色标牌。",
                      "bbox_xyxy": [20, 15, 24, 19]}
            body = {"image": "first.png", "revision": 0, "status": "todo", "targets": [target]}
            store.save(body)
            self.assertEqual(store.state("second.png")["category_suggestions"], ["标牌"])
            store.save({**body, "revision": 1, "targets": [{**target, "category": ""}]})
            resumed = TargetStore(dataset, annotations)
            self.assertEqual(resumed.state("first.png")["targets"][0]["category"], DEFAULT_CATEGORY)
            self.assertEqual(resumed.state("second.png")["category_suggestions"], ["标牌"])
