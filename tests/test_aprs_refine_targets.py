import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from tools.aprs_annotator.refine_targets import parse_refinement, refine_image
from tools.aprs_annotator.samples import sample_annotation
from tools.aprs_annotator.targets import ERP_SIZE, TargetStore, export_samples


class RefineTargetsTest(unittest.TestCase):
    def test_actions_seam_and_quality_checks(self):
        refs = {index: {"id": str(index) * 32, "bbox_xyxy": [20, 1400, 80, 1500]}
                for index in (1, 2, 3)}
        fields = {"category": "按钮", "description": "找到支架上的红色按钮。"}
        result = {
            "references": [
                {"number": 1, "action": "keep", **fields},
                {"number": 2, "action": "adjust", "bbox_norm_xyxy": [990, 480, 10, 520], **fields},
                {"number": 3, "action": "drop", "reason": "重复标注"},
            ],
            "additions": [
                {"bbox_norm_xyxy": [450, 480, 460, 490], **fields},
                {"bbox_norm_xyxy": [130, 440, 900, 550], **fields},
                {"bbox_norm_xyxy": [450, 480, 460, 490], **fields},
                {"bbox_norm_xyxy": [455, 550, 470, 560], **fields, "description": "找到画面左侧的按钮。"},
            ],
        }
        targets, decisions = parse_refinement(json.dumps(result), refs, "qwen4-max", "scene")
        self.assertEqual(len(targets), 3)
        self.assertEqual(targets[0]["bbox_xyxy"], refs[1]["bbox_xyxy"])
        self.assertEqual(targets[1]["bbox_xyxy"], [6019, 1459, 6141, 1581])
        self.assertEqual(targets[1]["bbox_model"], "qwen4-max")
        self.assertNotIn(targets[2]["id"], {target["id"] for target in refs.values()})
        self.assertEqual([row["action"] for row in decisions[:3]], ["keep", "adjust", "drop"])
        self.assertEqual([row["rejected"] for row in decisions[-3:]],
                         ["below_visibility_threshold", "duplicate_box", "invalid_search_description"])
        with self.assertRaises(ValueError):
            parse_refinement(json.dumps({**result, "references": result["references"][:-1]}),
                             refs, "qwen4-max", "scene")

    def test_proposals_are_separate_and_edited_results_survive_reruns(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, originals, proposals, cache = (root / name for name in ("erp", "original", "proposals", "cache"))
            for directory in (dataset, originals, proposals, cache):
                directory.mkdir()
            name = "test.png"
            Image.new("RGB", ERP_SIZE).save(dataset / name)
            source, output = TargetStore(dataset, originals), TargetStore(dataset, proposals)
            target = {"id": "a" * 32, "bbox_xyxy": [20, 1400, 80, 1500]}
            source.save({"image": name, "revision": 0, "status": "done", "targets": [target]})
            unchanged = source.record_path(name).read_bytes()
            args = SimpleNamespace(model="qwen4-max", crops="none")

            def request(body):
                prompt = body["input"][0]["content"][0]["text"]
                self.assertIn("主动视觉搜索", prompt)
                self.assertIn("52.76° × 31.18°", prompt)
                return {"analysis": json.dumps({"references": [
                    {"number": 1, "action": "keep", "category": "按钮", "description": "找到门框旁的红色按钮。"},
                ], "additions": []})}, None

            self.assertEqual(refine_image(source, output, cache, name, args, request)["candidate_count"], 1)
            doc = output.docs[name]
            self.assertEqual(doc["status"], "todo")
            updated = {**doc["targets"][0], "description": "找到门框旁的红色圆形按钮。"}
            output.save({**doc, "targets": [updated]})
            saved = output.record_path(name).read_bytes()
            resumed = TargetStore(dataset, proposals)
            self.assertFalse(refine_image(source, resumed, cache, name, args, None)["requested"])
            self.assertEqual(output.record_path(name).read_bytes(), saved)
            self.assertEqual(source.record_path(name).read_bytes(), unchanged)
            samples = root / "samples"
            samples.mkdir()
            self.assertEqual(export_samples(resumed, samples, 42)["rows"], [])
            resumed.save({**resumed.docs[name], "status": "done"})
            self.assertEqual(export_samples(resumed, samples, 42)["rows"][0]["status"], "exported")
            self.assertEqual(sample_annotation(samples / "sample_000001")["Description"], updated["description"])
