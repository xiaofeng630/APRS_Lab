"""Archive and exercise the manual queue without starting a teacher."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from data_builder.aprs_manual_queue import PROGRESS_FILE, read_queue
from data_builder.aprs_search import PITCH_DELTAS, YAW_DELTAS
from data_builder.aprs_trajectories import choose_rows, scan_tasks
from tools.aprs_annotator.prepare_retry import digest, prepare
from tools.aprs_annotator.retry import RetrySession
from tools.aprs_annotator.session import write_json


class ManualRetryTest(unittest.TestCase):
    def test_prepare_resume_and_publish_to_original_bucket(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_workflow(Path(tmp))

    def run_workflow(self, tmp):
        dataset, root = tmp / "source", tmp / "output"
        (dataset / "data").mkdir(parents=True)
        with Image.fromarray(np.full((64, 128, 3), 127, dtype=np.uint8)) as panorama:
            panorama.save(dataset / "image.jpg")
        row = {"Img_W": 128, "Img_H": 64, "Pt_Theta": 179.4, "Pt_Phi": -4.7,
               "Box_X": 50.0, "Box_Y": 10.0, "Box_W": 4.0, "Box_H": 4.0,
               "Box_Theta": -34.0, "Box_Phi": 56.0, "Description": "Find the object",
               "Category": "UNIQ", "image_path": "image.jpg"}
        parquet = dataset / "data/train.parquet"
        pq.write_table(pa.Table.from_pylist([row] * 5), parquet)
        split = root / "train"
        for bucket in ("pending", "failed", "timed_out", "success"):
            (split / bucket).mkdir(parents=True)
        for bucket, indices in {"failed": (0, 1), "timed_out": (1, 2), "success": (0,)}.items():
            for index in indices:
                target = split / bucket / f"row-{index:06d}"
                target.mkdir()
                write_json(target / "task.json", {"id": f"train:{index}", "split": "train",
                                                  "parquet_row_index": index, "status": bucket})
                (target / "sample").write_text(bucket)
        (split / "progress.json").write_text("original progress")
        write_json(split / "source.json", {"parquet": str(parquet), "sha256": digest(parquet), "rows": 5})
        summary = prepare(root, dataset)
        archive = Path(summary["archive"]) / "train"
        self.assertEqual((archive / "progress.json").read_text(), "original progress")
        for bucket in ("failed", "timed_out"):
            self.assertEqual(len(list((archive / bucket).glob("row-*/sample"))), 2)
            self.assertFalse(any((split / bucket).iterdir()))
        self.assertEqual((split / "success/row-000000/sample").read_text(), "success")
        queue = read_queue(root)
        self.assertEqual([(q["parquet_row_index"], q["bucket"]) for q in queue["tasks"]],
                         [(1, "failed"), (2, "timed_out")])
        self.assertEqual(queue["tasks"][0]["original_buckets"], ["failed", "timed_out"])
        with self.assertRaises(ValueError):
            prepare(root, dataset)

        session = RetrySession(dataset, root, queue)
        state = session.state()

        def apply(operation, **kwargs):
            nonlocal state
            state = session.apply(dict(revision=state["revision"], operation=operation, **kwargs))

        self.assertEqual((state["row"], state["total"], state["annotated"], state["threshold"]), (1, 2, 0, .95))
        self.assertEqual(state["current"], {"yaw_deg": 179.4, "pitch_deg": -4.7})
        self.assertFalse(state["stopped"])
        with self.assertRaises(ValueError):
            apply("save")
        apply("move", u=.17, v=.02)
        move, = session.doc["steps"]
        self.assertIn(move["action"]["delta_theta"], YAW_DELTAS)
        self.assertIn(move["action"]["delta_phi"], PITCH_DELTAS)
        self.assertLessEqual(abs(state["current"]["pitch_deg"]), 90)
        session = RetrySession(dataset, root, queue)
        state = session.state()
        self.assertEqual(state["moves"], 1)
        apply("undo")
        self.assertEqual(state["moves"], 0)
        apply("move", u=.17, v=.02)
        apply("stop")
        apply("save")
        self.assertEqual((state["row"], state["annotated"], state["remaining"]), (2, 1, 1))
        apply("stop")  # A human may confirm even below the 95% reference.
        apply("save")
        self.assertTrue(state["done"])
        self.assertEqual(state["remaining"], 0)

        for index, bucket in ((1, "failed"), (2, "timed_out")):
            result = split / bucket / f"row-{index:06d}"
            trajectory = json.loads((result / "trajectory.json").read_text())
            self.assertEqual(trajectory["status"], "pending_review")
            self.assertEqual(trajectory["action_source"], "human")
            for name, size in (("rgb.png", (1024, 768)), ("egosphere.png", (1920, 960))):
                with Image.open(result / "step-01" / name) as pixels:
                    self.assertEqual(pixels.size, size)
            for step in trajectory["steps"]:
                self.assertEqual(step["action_source"], "human")
                for field in ("observation", "reasoning", "reasoning_content"):
                    self.assertIsNone(step[field])
                self.assertIn("memory_coverage", step)
            self.assertEqual(trajectory["steps"][-1]["action"], {"action": "stop"})
        progress = json.loads((root / PROGRESS_FILE).read_text())
        self.assertEqual(progress["annotated"], 2)
        self.assertEqual((split / "progress.json").read_text(), "original progress")
        tasks = scan_tasks(split, reserved={1, 2})
        self.assertEqual(choose_rows(5, tasks, None, 5, reserved={1, 2}), [3, 4])
        self.assertEqual(choose_rows(5, tasks, [1, 2], 5, reserved={1, 2}), [])
