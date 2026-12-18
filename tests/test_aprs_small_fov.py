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
from tools.aprs_annotator.small_fov_catalog import (
    FINE_STEP,
    camera_move,
    catalog,
    click_move,
    fov_outline,
    reachable_pose,
)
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

    def test_quick_turns_and_erp_outline(self):
        current = pose(175, 12)
        for turn, yaw in ((-90, 85), (90, -95), (180, -5)):
            action, location = camera_move(current, {"turn": turn}, current["yaw_deg"])
            self.assertEqual(action, {"action": "move", "delta_theta": turn, "delta_phi": 0})
            self.assertEqual(location, pose(yaw, 12))
        with self.assertRaises(ValueError):
            camera_move(current, {"turn": 45}, 175)
        outline = np.array(fov_outline(pose(-5, 0), 175))
        self.assertTrue(np.array_equal(outline[0], outline[-1]))
        self.assertTrue(np.any(outline[:, 0] < 0.075) and np.any(outline[:, 0] > 0.925))
        self.assertFalse(np.any(np.abs(outline[:, 0] - 0.5) < 0.4))
        pole = np.array(fov_outline(pose(175, 90), 175))
        self.assertTrue(np.all((pole[:, 1] >= 0) & (pole[:, 1] < 0.2)))

    def test_five_degree_preview_persistence_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "official", root / "annotations"
            (source / "data").mkdir(parents=True)
            (source / "train").mkdir()
            output.mkdir()
            Image.new("RGB", (128, 64)).save(source / "train/scene.jpg")
            row = {"Filename": "scene.jpg", "Category": "EGO", "Img_W": 128, "Img_H": 64,
                   "Pt_Theta": 179.4, "Pt_Phi": -4.7, "Box_Theta": -175.0, "Box_Phi": 0.0,
                   "Box_X": 126.0, "Box_Y": 30.0, "Box_W": 4.0, "Box_H": 4.0,
                   "Description": "Find the object", "image_path": "train/scene.jpg"}
            pq.write_table(pa.Table.from_pylist([{**row, "original_row_index": 42}]),
                           source / "data/train.parquet")
            manifest = catalog(source, output, step=FINE_STEP)
            with self.assertRaisesRegex(ValueError, "标注协议"):
                catalog(source, output)
            session = SmallFOVSession(source, output, manifest=manifest)
            self.assertEqual(session.task_id, "train-000042")
            self.assertEqual(session.state()["action_step_deg"], 5)

            def apply(operation, **params):
                return session.apply({"revision": session.revision, "operation": operation, **params})

            point = {"u": 0.5 + 5 / 360, "v": (90 - 0.3) / 180}
            preview = apply("preview", **point)
            self.assertEqual(preview["action"], {"action": "move", "delta_theta": 5, "delta_phi": 5})
            moved = apply("move", **point)["active"]
            self.assertEqual(moved["pose"], preview["pose"])
            self.assertAlmostEqual(moved["pose"]["yaw_deg"], -175.6)
            nudge = apply("preview", nudge="up")
            self.assertEqual(nudge["action"], {"action": "move", "delta_theta": 0, "delta_phi": 5})
            with self.assertRaisesRegex(ValueError, "俯仰边界"):
                camera_move(pose(0, 87), {"nudge": "up"}, 0, step=5)
            self.assertEqual(session.record["action_step_deg"], 5)
            self.assertTrue(apply("stop")["active"]["stop"]["passed"])
            apply("save")
            self.assertEqual(session.export(), {"blind": 2, "assisted": 0})
            exported = [json.loads(line) for line in (output / "sft/blind.jsonl").read_text().splitlines()]
            self.assertIn("both multiples of 5,", exported[0]["system"])
            self.assertEqual(json.loads(exported[0]["conversations"][1]["value"]), preview["action"])
            self.assertIn("aprs_small_fov_5deg_blind", read_json(output / "sft/dataset_info.json"))
            self.assertEqual(read_json(output / "metadata/export.json")["action_step_deg"], 5)
            resumed = SmallFOVSession(source, output, manifest=manifest)
            self.assertEqual(resumed.track["status"], "completed")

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
            self.assertFalse(active["assisted"])
            with self.assertRaises(ValueError):
                session.image("source_panorama", session.revision)
            state = apply("open", id=active["id"], surface="vr")
            self.assertFalse(state["assisted"])
            self.assertTrue(session.image("raw", session.revision))
            free = apply("free_browse", enabled=True, surface="vr")
            self.assertTrue(free["free_browse"])
            self.assertTrue(free["assisted"])
            self.assertEqual(free["steps"], 0)
            self.assertEqual(session.image("source_panorama", session.revision),
                             (source / "train/scene.jpg").read_bytes())
            with self.assertRaises(ValueError):
                apply("move", turn=180, surface="vr")
            with self.assertRaises(ValueError):
                apply("stop", surface="vr")
            self.assertTrue(apply("free_browse", enabled=False, surface="vr")["assisted"])
            with self.assertRaises(ValueError):
                session.image("source_panorama", session.revision)
            self.assertTrue(apply("open", id=active["id"])["assistance"])
            self.assertTrue(session.image("target_view", session.revision))
            self.assertIsNone(session.state()["active"]["stop"])
            apply("assistance", enabled=False)
            with self.assertRaises(ValueError):
                session.image("target_view", session.revision)
            self.assertTrue(apply("open", id=active["id"])["assistance"])
            first = session.image("egosphere", session.revision)
            before_preview = session.state()
            record_bytes = (output / record_path(session.task_id)).read_bytes()
            preview = session.apply({"operation": "preview", "revision": session.revision, "u": 0, "v": 0.53})
            self.assertEqual(session.state(), before_preview)
            self.assertEqual((output / record_path(session.task_id)).read_bytes(), record_bytes)
            self.assertEqual(session.image("egosphere", before_preview["revision"]), first)
            with self.assertRaises(ValueError):
                apply("move", turn=180, search_intent="unknown")
            moved = apply("move", turn=180, search_intent="spatial", surface="vr")
            self.assertEqual(moved["pose"], preview["pose"])
            self.assertEqual(moved["timeline"][0]["action"], preview["action"])
            self.assertEqual(moved["timeline"][0]["search_intent"], "spatial")
            seam = np.asarray(Image.open(BytesIO(session.image("egosphere", session.revision))))
            # The crosshair centered at x=0 must remain visible at the right edge.
            red = [255, 67, 76]
            self.assertTrue(np.any(np.all(seam[:, :4] == red, axis=-1)))
            self.assertTrue(np.any(np.all(seam[:, -4:] == red, axis=-1)))
            failed = apply("stop", search_intent="stop")
            self.assertFalse(failed["stop"]["passed"])
            self.assertEqual(failed["timeline"][-1]["search_intent"], "stop")
            self.assertIsNone(apply("undo")["timeline"][-1]["search_intent"])
            apply("move", u=0.5, v=0.53)
            repeated = session.image("egosphere", session.revision)
            self.assertNotEqual(repeated, first)
            session = SmallFOVSession(source, output)
            self.assertEqual(session.state()["active"]["timeline"][0]["search_intent"], "spatial")
            self.assertIsNone(session.state()["active"]["timeline"][1]["search_intent"])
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
