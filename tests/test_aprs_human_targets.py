import unittest

from tools.aprs_annotator.targets import clean_draft, geometry, parse_box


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
