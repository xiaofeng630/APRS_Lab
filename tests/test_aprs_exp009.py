"""Regression coverage for stage229 evaluation directory initialization."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import aprs_exp009 as stage


class StageEvaluationTests(unittest.TestCase):
    def test_metadata_only_failed_start_recovers_and_resume_preserves_outputs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            registry, baseline, sample, result = [root / name for name in ("registry", "baseline", "sample", "result")]
            for path in (registry, baseline, sample, result):
                path.mkdir()
            registration = {"cpu_model_load_verified": True, "training_completed": False}
            names = [f"test-{i:06d}" for i in range(200)]
            (registry / "registration.json").write_text(json.dumps(registration))
            (baseline / "manifest.json").write_text(json.dumps({"tasks": names}))
            (sample / "sampling.json").write_text(json.dumps({"task_ids": names}))
            (result / "model_registration.json").write_text(json.dumps(registration))
            original_page, original_model = stage.aprs_test.write_page, stage.aprs_test.SERVED_MODEL

            def page(output, view, title):
                self.assertEqual(view["model_registration"], registration)
                self.assertIn("EXP009 stage229", title)
                (output / "index.html").write_text("EXP008 · 小 FOV")

            def run(*args, **kwargs):
                if not (result / "manifest.json").exists():
                    self.assertEqual({p.name for p in result.iterdir()}, {".lock"})
                    (result / "manifest.json").write_text("{}")
                else:
                    self.assertEqual((result / "trajectory.keep").read_text(), "saved")
                stage.aprs_test.write_page(result, {}, "EXP008 replay")
                return {}

            with (patch.multiple(stage, REGISTRY=registry, BASELINE=baseline, SAMPLE=sample, RESULT=result),
                  patch.object(stage.aprs_test, "load_full_selection", return_value={}),
                  patch.object(stage.aprs_test, "run", side_effect=run),
                  patch.object(stage.aprs_test, "print_full_summary"),
                  patch.object(stage.aprs_test, "write_page", side_effect=page) as writer):
                stage.evaluate()
                self.assertIs(stage.aprs_test.write_page, writer)
                (result / "trajectory.keep").write_text("saved")
                stage.evaluate()
            self.assertIs(stage.aprs_test.write_page, original_page)
            self.assertEqual(stage.aprs_test.SERVED_MODEL, original_model)
            self.assertEqual(json.loads((result / "model_registration.json").read_text()), registration)
            self.assertEqual((result / "index.html").read_text(), "EXP009 stage229 · 小 FOV")
