"""CPU checks for frozen SmallFOV data and LoRA launch routing."""

import hashlib
import json
import os
import runpy
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training.runtime import (
    APRS_SMALL_FOV_CONFIG,
    APRS_SMALL_FOV_EXPERIMENTS,
    APRS_SMALL_FOV_V2_CONFIG,
    APRS_SMALL_FOV_V3_CONFIG,
    APRS_SMALL_FOV_V4_CONFIG,
    APRS_SMALL_FOV_V5_CONFIG,
    EXP003_CONFIG,
    LORA_EXPERIMENTS,
    load_config,
    setup_local_runtime,
)


class SmallFOVTrainingTests(unittest.TestCase):
    def test_exp013_fresh_run_archives_prior_outputs_without_loading_a_model(self):
        from training.exp001 import run_formal

        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "EXP013"
            config = {"output_dir": str(root)}
            for previous in ("failed", "completed"):
                with self.subTest(previous=previous):
                    root.mkdir(exist_ok=True)
                    (root / "previous.txt").write_text(previous)
                    (root / "final_adapter").mkdir()
                    (root / "final_adapter" / "retained.txt").write_text(previous)
                    with (patch("training.exp001.signal.signal"),
                          patch("training.exp001.update_registry"),
                          patch("training.exp001.version", return_value="test"),
                          patch("training.exp001.capture_log", return_value=nullcontext()),
                          patch("training.exp001.model_record", side_effect=RuntimeError("CPU probe")),
                          patch("training.exp001.traceback.print_exc"), patch("builtins.print"),
                          self.assertRaisesRegex(RuntimeError, "CPU probe")):
                        run_formal(config, None, None, None, experiment_id="EXP013")
                    archived = list((root.parent / "archive").glob("EXP013-*"))
                    self.assertEqual(len(archived), 1 if previous == "failed" else 2)
                    self.assertTrue(any((path / "final_adapter/retained.txt").read_text() == previous
                                        for path in archived))
                    self.assertFalse((root / "previous.txt").exists())
                    self.assertFalse((root / "final_adapter").exists())
                    self.assertEqual(json.loads((root / "metadata.json").read_text())["experiment_id"], "EXP013")

    def test_exp013_resume_does_not_archive_or_replace_outputs(self):
        from training.exp001 import run_formal

        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "EXP013"
            (root / "final_adapter").mkdir(parents=True)
            with (patch("training.exp001.signal.signal"),
                  self.assertRaisesRegex(ValueError, "already has a final adapter")):
                run_formal({"output_dir": str(root)}, Path("unused"), None, None, experiment_id="EXP013")
            self.assertTrue((root / "final_adapter").exists())
            self.assertFalse((root.parent / "archive").exists())

    def test_lora_entry_sets_allocator_before_launch_and_preserves_overrides(self):
        for env in ({}, {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"},
                    {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}):
            observed = []
            with (self.subTest(env=env), patch.dict(os.environ, env, clear=True),
                  patch("training.training_common.run_training",
                        side_effect=lambda *args, captured=observed, **kwargs: captured.append(dict(os.environ)))):
                runpy.run_module("training.train_lora", run_name="__main__")
            self.assertEqual(len(observed), 1)
            actual = {key: observed[0][key] for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
                      if key in observed[0]}
            self.assertEqual(actual, env or {"PYTORCH_ALLOC_CONF": "expandable_segments:True"})

    def test_v2_inherits_v1_and_overrides_are_scoped(self):
        with patch.dict(os.environ, {"APRS_SMALL_FOV_MODEL_PATH": "", "APRS_SMALL_FOV_DATASET_PATH": ""}):
            v1 = load_config(APRS_SMALL_FOV_CONFIG)
            v2 = load_config(APRS_SMALL_FOV_V2_CONFIG)
            v3 = load_config(APRS_SMALL_FOV_V3_CONFIG)
            v4 = load_config(APRS_SMALL_FOV_V4_CONFIG)
            v5 = load_config(APRS_SMALL_FOV_V5_CONFIG)
            hos = load_config(EXP003_CONFIG)
        self.assertEqual(v2, {
            **v1,
            "dataset_dir": "/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v2",
            "output_dir": str(Path(v1["output_dir"]).with_name("EXP011_qwen3vl4b_aprs_small_fov_v2_lora_r64")),
        })
        self.assertEqual(v3, {**v1,
            "dataset_dir": "/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v3",
            "output_dir": str(Path(v1["output_dir"]).with_name("EXP012_qwen3vl4b_aprs_small_fov_v3_lora_r64"))})
        self.assertEqual(v4, {**v3,
            "dataset_dir": "/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v4",
            "output_dir": str(Path(v3["output_dir"]).with_name("EXP013_qwen3vl4b_aprs_small_fov_v4_lora_r64"))})
        self.assertEqual(v5, {**v4,
            "dataset_dir": "/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v5",
            "dataset": "aprs_small_fov_v5",
            "output_dir": str(Path(v4["output_dir"]).with_name("EXP016_qwen3vl4b_aprs_small_fov_v5_lora_r64"))})
        self.assertFalse(v5.get("adapter_name_or_path"))
        self.assertEqual(v2["dataset"], "aprs_small_fov_v1")
        self.assertFalse(v2.get("adapter_name_or_path"))
        model = "/root/sj-fs/models/Qwen3-VL-4B-Instruct"
        data = "/root/sj-tmp/datasets/APRS_SFT_SmallFOV_Train_v2"
        with patch.dict(os.environ, {"APRS_SMALL_FOV_MODEL_PATH": model, "APRS_SMALL_FOV_DATASET_PATH": data}):
            for name, default in ((APRS_SMALL_FOV_CONFIG, v1), (APRS_SMALL_FOV_V2_CONFIG, v2), (APRS_SMALL_FOV_V3_CONFIG, v3), (APRS_SMALL_FOV_V4_CONFIG, v4)):
                self.assertEqual(load_config(name), {**default, "model_name_or_path": model, "dataset_dir": data})
            self.assertEqual(load_config(EXP003_CONFIG), hos)

    def test_manifest_checks_both_inventory_formats_and_rejects_wrong_version_or_changed_image(self):
        from training.exp001 import dataset_manifest

        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "images" / "frame.png"
            path.parent.mkdir()
            relative = path.relative_to(root).as_posix()
            train = json.dumps({"scene_id": "scene.jpg", "images": [relative]}) + "\n"
            (root / "train.jsonl").write_text(train)
            (root / "dataset_info.json").write_text(json.dumps({"aprs_small_fov_v1": {
                "file_name": "train.jsonl", "formatting": "sharegpt",
                "columns": {"messages": "conversations", "system": "system", "images": "images"},
            }}))
            image_hash = hashlib.sha256(b"frozen image")
            inventories = {
                "v1": relative.encode() + b"\0" + image_hash.digest(),
                "v2": json.dumps({relative: image_hash.hexdigest()}, sort_keys=True).encode(),
                "v3": json.dumps({relative: image_hash.hexdigest()}, sort_keys=True).encode(),
                "v4": json.dumps({relative: image_hash.hexdigest()}, sort_keys=True).encode(),
            }
            for version, experiment, other in (("v1", "EXP008", "EXP011"), ("v2", "EXP011", "EXP008"), ("v3", "EXP012", "EXP011"), ("v4", "EXP013", "EXP012")):
                with self.subTest(experiment=experiment):
                    path.write_bytes(b"frozen image")
                    digest = hashlib.sha256(inventories[version]).hexdigest()
                    (root / "metadata.json").write_text(json.dumps({
                        "version": version, "official_split": "train", "train_jsonl_sha256":
                            hashlib.sha256(train.encode()).hexdigest(),
                        "split": {"train": 1}, "panorama_scenes": 1, "images": 1,
                        "image_inventory_sha256": digest, "camera": {}, "trajectories": 1,
                        "actions": {"move": 0, "stop": 1},
                    }))
                    self.assertEqual(dataset_manifest(root, experiment_id=experiment)["splits"]["train"][
                        "images_sha256"], digest)
                    with self.assertRaisesRegex(ValueError, "Invalid APRS SmallFOV"):
                        dataset_manifest(root, experiment_id=other)
                    path.write_bytes(b"modified image")
                    with self.assertRaisesRegex(ValueError, "differ from the frozen snapshot"):
                        dataset_manifest(root, experiment_id=experiment)

    def test_launch_forwards_the_selected_config_to_the_fresh_verifier(self):
        setup_local_runtime()
        from training.training_common import run_training

        for config in APRS_SMALL_FOV_EXPERIMENTS:
            for mode, options in (("smoke", []), ("train", ["--resume", "/tmp/checkpoint-116"])):
                with (self.subTest(config=config, mode=mode),
                      patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=True),
                      patch.object(sys, "argv", ["train_lora", mode, "--config", config, *options]),
                      patch("training.training_common.subprocess.run") as launch,
                      patch("training.training_common.os.execv", side_effect=SystemExit(0)) as verify):
                    launch.return_value.returncode = 0
                    with self.assertRaises(SystemExit) as exit_info:
                        run_training("lora", entrypoint="training.train_lora", inspect_base=None,
                                     extra_configs=tuple(LORA_EXPERIMENTS))
                    self.assertEqual(exit_info.exception.code, 0)
                    self.assertEqual(launch.call_args.args[0][7:], sys.argv[1:])
                    root = Path(load_config(config)["output_dir"])
                    adapter = root.with_name(f"{root.name}-smoke") if mode == "smoke" else root / "final_adapter"
                    command = [sys.executable, "-m", "training.verify_aprs_small_fov", str(adapter),
                               "--config", config]
                    if mode == "smoke":
                        command.append("--smoke")
                    verify.assert_called_once_with(sys.executable, command)

    def test_verifier_loads_the_requested_model_and_dataset(self):
        from training.verify_aprs_small_fov import main

        env = {"APRS_SMALL_FOV_MODEL_PATH": "/server/base", "APRS_SMALL_FOV_DATASET_PATH": "/server/data"}
        with TemporaryDirectory() as temp, patch.dict(os.environ, env):
            adapter = Path(temp) / "final_adapter"
            adapter.mkdir()
            for options, config in (([], APRS_SMALL_FOV_CONFIG),
                                    (["--config", APRS_SMALL_FOV_V2_CONFIG], APRS_SMALL_FOV_V2_CONFIG),
                                    (["--config", APRS_SMALL_FOV_V4_CONFIG], APRS_SMALL_FOV_V4_CONFIG)):
                with (self.subTest(config=config),
                      patch.object(sys, "argv", ["verify_aprs_small_fov", str(adapter), *options]),
                      patch("training.exp001.verify_saved_adapter", return_value={}) as verify,
                      patch("builtins.print")):
                    main()
                    self.assertEqual(verify.call_args.args, (load_config(config), adapter))


if __name__ == "__main__":
    unittest.main()
