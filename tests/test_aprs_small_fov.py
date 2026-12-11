"""SmallFOV lattice, persistence and action-only regression tests."""

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from tools.aprs_annotator.geometry import box_visibility, pose
from tools.aprs_annotator.session import write_json
from tools.aprs_annotator.small_fov_catalog import click_move, reachable_pose
from tools.aprs_annotator.small_fov_layout import (
    LEGACY_IMAGES,
    record_path,
    record_tracks,
)
from tools.aprs_annotator.small_fov_session import SmallFOVSession, read_json


class SmallFOVTests(unittest.TestCase):
    def test_click_wrap_and_pitch_limits_preserve_initial_lattice(self):
        action, after = click_move(pose(177.4, 74.6), 0.54, 0, 177.4)
        self.assertEqual(action, {"action": "move", "delta_theta": 15, "delta_phi": 15})
        self.assertAlmostEqual(after["yaw_deg"], -167.6)
        self.assertAlmostEqual(after["pitch_deg"], 89.6)
        action, stationary = click_move(after, 0.54, 0, 177.4)
        self.assertEqual((action["delta_theta"], action["delta_phi"]), (0, 0))
        self.assertEqual(stationary, after)

    def test_stop_persistence_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "official", root / "annotations"
            (source / "data").mkdir(parents=True)
            (source / "train").mkdir()
            output.mkdir()
            image = np.zeros((64, 128, 3), dtype=np.uint8)
            image[:, :, 0] = np.arange(128) + 64
            Image.fromarray(image).save(source / "train/scene.jpg")
            row = {"Filename": "scene.jpg", "Category": "EGO", "Img_W": 128, "Img_H": 64,
                   "Pt_Theta": 179.4, "Pt_Phi": -4.7, "Box_Theta": -179.0, "Box_Phi": 0.0,
                   "Box_X": 124.0, "Box_Y": 27.0, "Box_W": 8.0, "Box_H": 10.0,
                   "Description": "Find the object", "image_path": "train/scene.jpg"}
            pq.write_table(pa.Table.from_pylist([row, {**row, "Box_W": 128.0}]),
                           source / "data/train.parquet")
            witness = reachable_pose(row)
            self.assertGreaterEqual(box_visibility(row, *witness.values()), 0.8)
            self.assertIsNone(reachable_pose({**row, "Box_W": 128.0}))
            translations = {row["Description"]: "找到目标物体"}
            session = SmallFOVSession(source, output, translations=translations)

            def apply(operation, **params):
                return session.apply({"revision": session.revision, "operation": operation, **params})["active"]

            self.assertEqual(len(session.tasks), 1)
            active = session.state()["active"]
            self.assertEqual(active["description"], row["Description"])
            self.assertEqual(active["description_zh"], "找到目标物体")
            self.assertTrue(active["assistance"])
            self.assertTrue(active["assisted"])
            self.assertTrue(session.image("target_view", session.revision))
            self.assertIsNone(session.state()["active"]["stop"])
            apply("assistance", enabled=False)
            with self.assertRaises(ValueError):
                session.image("target_view", session.revision)
            self.assertTrue(apply("open", id=active["id"])["assistance"])
            first = session.image("egosphere", session.revision)
            apply("move", u=0, v=0.53)
            seam = np.asarray(Image.open(BytesIO(session.image("egosphere", session.revision))))
            # The crosshair centered at x=0 must remain visible at the right edge.
            red = [255, 67, 76]
            self.assertTrue(np.any(np.all(seam[:, :4] == red, axis=-1)))
            self.assertTrue(np.any(np.all(seam[:, -4:] == red, axis=-1)))
            self.assertFalse(apply("stop")["stop"]["passed"])
            apply("undo")
            apply("move", u=0.5, v=0.53)
            repeated = session.image("egosphere", session.revision)
            self.assertNotEqual(repeated, first)
            session = SmallFOVSession(source, output)
            self.assertIsNone(session.state()["active"]["description_zh"])
            self.assertTrue(session.state()["active"]["assistance"])
            self.assertEqual(session.image("egosphere", session.revision), repeated)
            self.assertEqual(session.image("egosphere", session.revision, "0"), first)
            self.assertTrue(apply("stop")["stop"]["passed"])
            apply("save")
            self.assertEqual(session.export(), {"blind": 0, "assisted": 3})
            exported = [json.loads(line) for line in (output / "sft/assisted.jsonl").read_text().splitlines()]
            self.assertTrue(all(item["conversations"][0]["value"].endswith(row["Description"])
                                for item in exported))
            self.assertEqual(json.loads(exported[-1]["conversations"][1]["value"]), {"action": "stop"})
            self.assertEqual((output / "sft" / exported[0]["images"][1]).read_bytes(), first)
            self.assertEqual((output / "sft" / exported[-1]["images"][1]).read_bytes(), repeated)
            self.assertEqual((output / "panoramas/scene.jpg").read_bytes(),
                             (source / "train/scene.jpg").read_bytes())
            self.assertEqual(len(session.record["history"]), 1)

            task_id = session.task_id
            canonical = output / record_path(task_id)
            legacy = read_json(canonical)
            image_names = {}
            for track in record_tracks(legacy):
                for frame in track["frames"]:
                    for kind, path in frame["images"].items():
                        original_id = Path(path).name.split("_", 1)[0]
                        old_path = Path(LEGACY_IMAGES[kind]) / task_id / f"{original_id}.png"
                        image_names[path] = old_path
                        frame["images"][kind] = old_path.as_posix()
            for current, previous in image_names.items():
                destination = output / previous
                destination.parent.mkdir(parents=True, exist_ok=True)
                (output / current).rename(destination)
            (output / "trajectories").mkdir()
            write_json(output / "trajectories" / f"{task_id}.json", legacy)
            write_json(output / "metadata/export.json", {"samples": {"blind": 0, "assisted": 3}})
            canonical.unlink()
            # Resume a conversion interrupted after moving one legacy directory.
            backup = output / "metadata/layout-v1-backup"
            backup.mkdir()
            (output / "observations").rename(backup / "observations")
            expected = session.record
            session = SmallFOVSession(source, output)
            self.assertEqual(session.record, expected)
            self.assertEqual(session.image("egosphere", session.revision), repeated)
            self.assertFalse((output / "trajectories").exists())
            self.assertEqual(read_json(backup / "trajectories" / f"{task_id}.json"), legacy)
            self.assertEqual(read_json(output / "metadata/export.json")["image_paths_relative_to"], "sft")

            apply("edit")
            apply("assistance", enabled=False)
            self.assertTrue(apply("restart")["assistance"])
            self.assertTrue(apply("stop")["stop"]["passed"])
            apply("save")
            self.assertTrue(all(not Path(path).is_absolute() and (output / "sft" / path).is_file()
                                for row in exported for path in row["images"]))
            self.assertEqual(session.export(), {"blind": 0, "assisted": 1})


if __name__ == "__main__":
    unittest.main()
