"""Test400 reader accepts frozen input and rejects identity/order corruption."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from data_builder.aprs_small_fov_test import CAMERA, sha
from data_builder.aprs_small_fov_test_expand import fingerprint, write
from evaluation.aprs_test import TEST265_CLEAN, TEST400_CLEAN, load_full_selection


class Test400ReaderTests(unittest.TestCase):
    def make_dataset(self, root, *, release="APRS_Test_SmallFOV_400"):
        (root / "tasks").mkdir()
        (root / "panoramas").mkdir()
        image = root / "panoramas/scene.png"
        Image.new("RGB", (4, 2)).save(image)
        row = {"Filename": "scene.png", "Description": "target", "Category": "EGO",
               "Pt_Theta": 0, "Pt_Phi": 0, "Box_Theta": 0, "Box_Phi": 0,
               "Box_X": 0, "Box_Y": 0, "Box_W": 1, "Box_H": 1, "Img_W": 4, "Img_H": 2}
        count = 265 if release == TEST265_CLEAN else 400
        tasks = [{"id": f"test-{i:06d}", "official_row_index": i, "official": row,
                  "panorama": "panoramas/scene.png", "retained": True, "max_visible_fraction": 1}
                 for i in range(count)]
        write(root / "tasks/test.json", tasks)
        write(root / "tasks/excluded.json", [])
        write(root / "sampling.json", {"seed": 42, "sample_size": count,
                                       "task_ids": [t["id"] for t in tasks]})
        write(root / "statistics.json", {})
        files = {"panoramas/scene.png": {"sha256": sha(image), "bytes": image.stat().st_size}}
        fingerprint_files = ["tasks/test.json", "tasks/excluded.json", "sampling.json"]
        if release in (TEST265_CLEAN, TEST400_CLEAN):
            (root / "subsets").mkdir()
            write(root / f"subsets/all_{count}.json", [t["id"] for t in tasks])
            write(root / "task_sources.json", {t["id"]: {"official_row_index": t["official_row_index"]} for t in tasks})
            fingerprint_files.extend((f"subsets/all_{count}.json", "task_sources.json"))
        if release == TEST400_CLEAN:
            write(root / "subsets/from_test265.json", [t["id"] for t in tasks[:265]])
            write(root / "subsets/additional_135.json", [t["id"] for t in tasks[265:]])
            fingerprint_files.extend(("subsets/from_test265.json", "subsets/additional_135.json"))
        fp = {n: sha(root / n) for n in fingerprint_files}
        fp["panoramas/scene.png"] = sha(image)
        write(root / "metadata.json", {"dataset": release,
                                       "schema_version": 1,
                                       "official_split": "test", "camera": CAMERA, "step_deg": 15,
                                       "minimum_visibility": 0.8, "samples_per_erp_box_axis": 256,
                                       "official_test_sha256": "test", "panoramas": files,
                                       "dataset_sha256": fingerprint(fp)})

    def test_frozen_400_and_tampered_pose(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_dataset(root)
            self.assertEqual(len(load_full_selection(root)["tasks"]), 400)
            tasks = json.loads((root / "tasks/test.json").read_text())
            tasks[0]["official"]["Pt_Theta"] = 15
            write(root / "tasks/test.json", tasks)
            with self.assertRaisesRegex(ValueError, "发布指纹"):
                load_full_selection(root)

    def test_task_order_corruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_dataset(root)
            sampling = json.loads((root / "sampling.json").read_text())
            sampling["task_ids"].reverse()
            write(root / "sampling.json", sampling)
            with self.assertRaisesRegex(ValueError, "抽样清单"):
                load_full_selection(root)

    def test_clean_release_uses_frozen_benchmark_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_dataset(root, release=TEST265_CLEAN)
            subset = root / "subsets/all_265.json"
            names = json.loads(subset.read_text())
            self.assertEqual(list(load_full_selection(root)["tasks"]), names)
            write(subset, names[::-1])
            with self.assertRaisesRegex(ValueError, "冻结任务清单"):
                load_full_selection(root)

    def test_clean_release_rejects_changed_task_provenance(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_dataset(root, release=TEST265_CLEAN)
            write(root / "task_sources.json", {})
            with self.assertRaisesRegex(ValueError, "发布指纹"):
                load_full_selection(root)

    def test_clean_400_requires_frozen_base_and_additional_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_dataset(root, release=TEST400_CLEAN)
            names = json.loads((root / "subsets/all_400.json").read_text())
            self.assertEqual(list(load_full_selection(root)["tasks"]), names)
            write(root / "subsets/additional_135.json", names[265:][::-1])
            with self.assertRaisesRegex(ValueError, "冻结补齐子集"):
                load_full_selection(root)
