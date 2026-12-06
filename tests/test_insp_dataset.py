import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from tools.aprs_annotator.batch import Exports
from tools.aprs_annotator.build_dataset import target_annotation
from tools.aprs_annotator.insp import IMU_SAMPLE, stable_mean, trailer_records


class InspDatasetTest(unittest.TestCase):
    def test_missing_trailer_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Insta360"):
            trailer_records(b"not an INSP")

    def test_stable_interval_must_contain_shutter(self):
        samples = np.zeros(250, dtype=IMU_SAMPLE)
        samples["timestamp"] = np.arange(250) * 2 + 1000
        samples["accel"] = [-1, 0, 0]
        settings = {"window_ms": 250, "min_samples": 100, "max_gyro_rms_rad_s": .006,
                    "max_accel_p95_deg": .35, "max_window_drift_deg": .15}
        mean, report = stable_mean(samples, 1200, settings)
        np.testing.assert_array_equal(mean, [-1, 0, 0])
        self.assertEqual(report["selected_samples"], 125)
        json.dumps(report)
        with self.assertRaisesRegex(ValueError, "首帧"):
            stable_mean(samples, 1390, settings)

    def test_resume_preserves_allocated_sample_ids_and_panorama_links(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "samples").mkdir()
            directory = root / "panoramas" / "first"
            directory.mkdir(parents=True)
            panorama = directory / "panorama.png"
            pixels = np.zeros((32, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(panorama)
            target = {"category": "杯子", "description": "找到红色杯子", "size_category": "small",
                      "target_kind": "small", "related_objects": []}
            accepted = target_annotation({**target, "bbox_norm_xyxy": [480, 480, 520, 520]}, 64, 32)
            filtered = target_annotation({**target, "bbox_norm_xyxy": [0, 0, 1000, 1000]}, 64, 32)
            annotation = {"targets": [{"id": 1, **accepted}, {"id": 2, **filtered}]}

            exports = Exports(root, {}, "")
            plan = exports.export(directory, panorama, pixels, annotation, {})
            self.assertEqual(len(plan["filtered"]), 1)
            sample = root / "samples" / "sample_000001"
            self.assertTrue((sample / "panorama.png").samefile(panorama))
            (sample / "final_rgb.jpg").unlink()

            restarted = Exports(root, {}, "")
            self.assertEqual(restarted.next_id, 2)
            self.assertEqual(restarted.export(directory, panorama, pixels, annotation, {}), plan)
            self.assertTrue((sample / "final_rgb.jpg").is_file())
            self.assertEqual(sorted(path.name for path in (root / "samples").iterdir()), [sample.name])
