"""Regression checks for click quantization and resumable annotation labels."""

import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from data_builder.prepare import prepare_manual, read_jsonl
from tools.aprs_annotator.geometry import ERP_SIZE, RGB_SIZE, move_to, pose
from tools.aprs_annotator.local import LocalSession
from tools.aprs_annotator.session import (
    Session,
    StaleView,
    load_translations,
    write_json,
)


class ClickTests(unittest.TestCase):
    def test_wrap_both_axes_and_clip_to_integer_at_poles(self):
        current = pose(179.4, -4.7)
        desired, action, after = move_to(current, 1 / 360, 50 / 180)
        self.assertEqual(desired, pose(-179, 40))
        self.assertEqual(action, {"action": "move", "delta_theta": 2, "delta_phi": 45})
        self.assertAlmostEqual(after["yaw_deg"], -178.6)
        self.assertAlmostEqual(after["pitch_deg"], 40.3)
        _, action, after = move_to(pose(0, 89.6), 1, 0)
        self.assertEqual(action, {"action": "move", "delta_theta": 180, "delta_phi": 0})
        self.assertEqual(after, pose(-180, 89.6))
        _, action, after = move_to(pose(-179.4, -89.4), 359 / 360, 1)
        self.assertEqual(action, {"action": "move", "delta_theta": -2, "delta_phi": 0})
        self.assertAlmostEqual(after["yaw_deg"], 178.6)
        self.assertEqual(after["pitch_deg"], -89.4)
        with self.assertRaises(ValueError):
            move_to(current, float("nan"), 0.5)


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset, self.output = Path(tmp.name) / "dataset", Path(tmp.name) / "output"
        (self.dataset / "data").mkdir(parents=True)
        self.output.mkdir()
        image = np.zeros((64, 128, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(128) + 64
        image[:, :, 1] = np.arange(64)[:, None] + 64
        Image.fromarray(image).save(self.dataset / "scene.png")
        row = {"Img_W": 128, "Img_H": 64, "Pt_Theta": 179.4, "Pt_Phi": -4.7,
               "Box_X": 124.0, "Box_Y": 27.0, "Box_W": 8.0, "Box_H": 10.0,
               "Box_Theta": 180.0, "Box_Phi": 0.0, "Description": "Find the object",
               "image_path": "scene.png"}
        pq.write_table(pa.Table.from_pylist([row, {**row, "Pt_Phi": None}, row]),
                       self.dataset / "data/train.parquet")
        self.session = Session(self.dataset, self.output)
        self.state = self.session.state()

    def apply(self, operation, **details):
        self.state = self.session.apply({"operation": operation, "revision": self.state["revision"], **details})
        return self.state

    def test_bilingual_display_for_existing_draft(self):
        self.assertIsNone(self.state["instruction_zh"])
        original = self.state["instruction"]
        path = self.output / "descriptions.zh-CN.json"
        write_json(path, {original: "找到该物体"})
        self.session = Session(self.dataset, self.output, load_translations(path))
        self.state = self.session.state()
        self.assertEqual(self.state["instruction"], original)
        self.assertEqual(self.state["instruction_zh"], "找到该物体")
        self.apply("stop")
        self.assertEqual(self.session.doc["instruction"], original)
        self.assertNotIn("instruction_zh", self.session.doc)

    def test_target_reference_is_logged_without_adding_an_observation(self):
        # Older drafts have no target_view key in their assistance record.
        path = self.session.directory / "trajectory.json"
        self.session.doc["assistance_first_enabled_at_step"].pop("target_view")
        write_json(path, self.session.doc)
        self.session = Session(self.dataset, self.output)
        self.state = self.session.state()
        self.assertFalse(self.state["display"]["target_view"])
        with self.assertRaises(ValueError):
            self.session.image("target_view", self.state["revision"])

        self.apply("move", u=1 / 360, v=50 / 180)
        observations = list(self.session.doc["observations"])
        current = self.session.image("rgb", self.state["revision"])
        self.apply("display", name="target_view", enabled=True)
        reference = self.session.image("target_view", self.state["revision"])
        self.assertNotEqual(reference, current)
        with Image.open(BytesIO(reference)) as image:
            self.assertEqual(image.size, RGB_SIZE)
            # The fixture's green channel increases with source latitude rows.
            self.assertAlmostEqual(image.getpixel((960, 540))[1], 96, delta=1)
        self.assertEqual(self.session.doc["observations"], observations)
        self.assertEqual(self.session.image("rgb", self.state["revision"]), current)
        self.assertEqual(self.session.doc["assistance_first_enabled_at_step"]["target_view"], 1)
        self.apply("reset")
        self.assertFalse(self.state["display"]["target_view"])
        self.apply("display", name="target_view", enabled=True)
        self.assertEqual(self.session.doc["assistance_first_enabled_at_step"]["target_view"], 1)
        self.assertEqual(self.session.image("target_view", self.state["revision"]), reference)

    def test_move_undo_restart_stop_and_advance(self):
        self.assertEqual(self.state["initial"], pose(179.4, -4.7))
        self.assertTrue(all(not enabled for enabled in self.state["display"].values()))
        self.assertIsNone(self.state["box_visibility"])
        initial_revision = self.state["revision"]
        initial_memory = self.session.image("egosphere", initial_revision)
        initial_rgb = self.session.image("rgb", initial_revision)
        coverage = self.state["coverage"]
        self.apply("move", u=1 / 360, v=50 / 180)
        self.assertGreater(self.state["coverage"], coverage)
        self.assertNotEqual(self.session.image("rgb", self.state["revision"]), initial_rgb)
        with self.assertRaises(StaleView):
            self.session.apply({"operation": "stop", "revision": initial_revision})
        self.apply("display", name="panorama", enabled=True)
        self.apply("display", name="target", enabled=True)
        self.apply("display", name="visibility", enabled=True)
        self.assertIsNotNone(self.state["box_visibility"])
        self.assertEqual(self.session.doc["steps"][0]["observation_index"], 0)
        self.assertEqual(self.session.doc["steps"][0]["result_observation_index"], 1)
        self.assertEqual(self.session.doc["steps"][0]["before"], self.state["initial"])
        self.assertEqual(self.session.doc["steps"][0]["after"], self.state["current"])

        previous_pose = self.state["current"]
        self.session = Session(self.dataset, self.output)
        self.state = self.session.state()
        self.assertEqual(self.state["current"], previous_pose)
        self.assertEqual(self.state["moves"], 1)
        self.assertTrue(all(not enabled for enabled in self.state["display"].values()))
        self.apply("undo")
        self.assertEqual(self.state["current"], self.state["initial"])
        self.assertEqual(self.state["coverage"], coverage)
        self.assertEqual(self.session.image("egosphere", self.state["revision"]), initial_memory)
        self.assertEqual(self.session.image("rgb", self.state["revision"]), initial_rgb)
        self.assertEqual(len(list(self.session.directory.glob("frames/*.png"))), 2)
        self.apply("reset")
        self.assertEqual(self.session.doc["assistance_first_enabled_at_step"],
                         {"panorama": 1, "target": 1, "visibility": 1, "target_view": None})

        self.apply("stop")
        self.assertTrue(self.state["stopped"])
        stop, = self.session.doc["steps"]
        self.assertEqual(stop["action"], {"action": "stop"})
        self.assertEqual(stop["observation_index"], stop["result_observation_index"])
        self.assertEqual(stop["before"], stop["after"])
        self.apply("undo")
        self.assertFalse(self.state["stopped"])
        self.apply("stop")

        frames = self.session.directory / "frames"
        for name, size in (("000000_rgb.png", RGB_SIZE), ("000000_egosphere.png", ERP_SIZE)):
            with Image.open(frames / name) as image:
                self.assertEqual(image.size, size)
        self.apply("save")
        self.assertEqual(self.state["row"], 1)
        self.assertIn("Pt_Phi", self.state["problem"])
        self.apply("skip")
        self.assertEqual(self.state["row"], 2)
        self.session = Session(self.dataset, self.output)
        self.assertEqual(self.session.state()["row"], 2)


class LocalSessionTests(unittest.TestCase):
    def test_repeat_panorama_resume_and_export_pre_action_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            output = dataset / "annotations"
            output.mkdir()
            for filename in ("a.JPG", "b.JPG"):
                Image.new("RGB", (4000, 2000), "green").save(dataset / filename)
            session = LocalSession(dataset, output)

            def apply(operation, **details):
                return session.apply({"operation": operation, "revision": session.revision, **details})

            self.assertEqual(session.state()["images"], ["a.JPG", "b.JPG"])
            apply("select_image", filename="b.JPG")
            start = apply("start", description="找到狗", box=[0.99, 0.48, 0.01, 0.52], yaw=0, pitch=0)
            self.assertFalse(start["can_stop"])
            self.assertEqual(session.scene.panorama.shape[:2], (2000, 4000))
            self.assertEqual(session.doc["annotation"]["Box_W"], 80)
            self.assertEqual(session.doc["stop_visible_fraction"], 0.8)
            with self.assertRaisesRegex(ValueError, "80%"):
                apply("stop")
            at_target = apply("move", u=0, v=0.5)
            self.assertTrue(at_target["can_stop"])
            self.assertEqual(at_target["current"], pose(-180, 0))
            self.assertTrue(apply("stop")["stopped"])

            session = LocalSession(dataset, output)
            self.assertTrue(session.state()["stopped"])
            self.assertEqual(session.selected, "b.JPG")
            self.assertTrue(apply("save")["setup"])
            repeat = apply("start", description="另一个目标", box=[0.45, 0.45, 0.55, 0.55], random=True)
            self.assertEqual(repeat["row"], 1)
            self.assertEqual(repeat["filename"], "b.JPG")
            self.assertTrue(-180 <= repeat["initial"]["yaw_deg"] < 180)
            self.assertTrue(-90 <= repeat["initial"]["pitch_deg"] <= 90)

            prepare_manual(output, output / "sft")
            move, stop = read_jsonl(output / "sft/local_sft.jsonl")
            self.assertEqual(move["orientation_deg"], [0, 0])
            self.assertEqual(stop["orientation_deg"], [-180, 0])
            self.assertEqual(stop["conversations"][1]["value"], '{"action":"stop"}')
            for row, number in ((move, 0), (stop, 1)):
                self.assertEqual(row["scene_id"], "b.JPG")
                for path, kind, size in zip(row["images"], ("rgb", "egosphere"), (RGB_SIZE, ERP_SIZE)):
                    self.assertEqual(Path(path).name, f"{number:06d}_{kind}.png")
                    with Image.open(path) as frame:
                        self.assertEqual(frame.size, size)
