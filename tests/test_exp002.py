"""CPU-only tests for EXP002. Run with python -m unittest discover -s tests."""

import json
import os
import subprocess
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from training.runtime import EXP001_CONFIG, load_config, setup_local_runtime

setup_local_runtime()

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from configs.paths import ROOT
from training.exp002 import (MODEL_CONFIG, checkpoint_step, export_checkpoint, manage_run, model_files,
                            publish_final, steps_per_epoch, validate_saving, verify_reload)
from training.full_worker import (check_gpu_architecture, collective_probe, deepspeed_diagnostics,
                                  inspect_full_model, param_size)
from training.train_full import CONFIG_NAME, configure_allocator, resolve_options, resolve_training


def gloo_worker(rank, file):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group("gloo", init_method=Path(file).as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        assert collective_probe(torch.device("cpu")) == 3
    finally:
        dist.destroy_process_group()


def fake_model(path):
    for name in MODEL_CONFIG:
        (path / name).write_text("{}")
    save_file({"weight": torch.ones(2, dtype=torch.bfloat16)}, path / "model.safetensors")


def fake_checkpoint(output, plan, step):
    path = output / f"checkpoint-{step}"
    path.mkdir()
    fake_model(path)
    gpus, strategy = plan["gpus"], plan["strategy"]
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    (path / "scheduler.pt").write_text("test")
    for name in ["rng_state.pth"] if gpus == 1 else [f"rng_state_{rank}.pth" for rank in range(gpus)]:
        (path / name).write_text("test")
    if strategy.startswith("zero"):
        tag = f"global_step{step}"
        (path / "latest").write_text(tag)
        shard_dir = path / tag
        shard_dir.mkdir()
        for rank in range(gpus):
            if strategy == "zero3":
                (shard_dir / f"zero_pp_rank_{rank}_mp_rank_00_model_states.pt").write_text("test")
            (shard_dir / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_text("test")
        if strategy == "zero2":
            (shard_dir / "mp_rank_00_model_states.pt").write_text("test")
    else:
        (path / "optimizer.pt").write_text("test")
    return path


class Exp002Tests(unittest.TestCase):
    def test_launch_plan_and_hos_invariants(self):
        from llamafactory.hparams.parser import _parse_train_args

        base = load_config(CONFIG_NAME)
        lora = load_config(EXP001_CONFIG)
        for key in ("model_name_or_path", "template", "image_max_pixels", "image_min_pixels", "flash_attn",
                    "dataset_dir", "dataset", "eval_dataset", "cutoff_len", "train_on_prompt", "packing",
                    "seed", "data_seed"):
            self.assertEqual(base[key], lora[key])
        for strategy in ("single", "ddp", "zero2", "zero3"):
            for gpus in {"single": (1,), "ddp": (2, 4, 8)}.get(strategy, (1, 2, 4, 8)):
                with self.subTest(strategy=strategy, gpus=gpus):
                    config, plan = resolve_training(base, strategy, gpus)
                    self.assertEqual(plan["gradient_accumulation_steps"], 8 // gpus)
                    self.assertEqual(steps_per_epoch(plan), 270)
                    ds = config.pop("deepspeed", None)
                    if ds:
                        zero = ds["zero_optimization"]
                        self.assertEqual(zero["stage"], int(strategy[-1]))
                        self.assertNotIn("offload_optimizer", zero)
                        self.assertNotIn("offload_param", zero)
                        if strategy == "zero3":
                            self.assertTrue(zero["stage3_gather_16bit_weights_on_model_save"])
                    _, _, args, finetuning, _ = _parse_train_args({**config, "use_cpu": True, "ddp_backend": None})
                    self.assertEqual(args.learning_rate, 1e-5)
                    self.assertEqual(args.optim.value, "adamw_torch_fused")
                    self.assertEqual(args.save_strategy.value, "no")
                    self.assertTrue(args.save_only_model)
                    self.assertTrue(args.bf16)
                    self.assertEqual(finetuning.finetuning_type, "full")
                    self.assertFalse(finetuning.freeze_vision_tower)
                    self.assertFalse(finetuning.freeze_multi_modal_projector)
                    self.assertFalse(finetuning.freeze_language_model)
        self.assertEqual(resolve_training(base, "ddp", 2, 2, 16)[1]["gradient_accumulation_steps"], 4)
        with self.assertRaisesRegex(ValueError, "divisible"):
            resolve_training(base, "ddp", 3)
        with self.assertRaisesRegex(ValueError, "positive"):
            resolve_training(base, "zero3", 0)

    def test_epochs_saving_and_smoke(self):
        config, plan = resolve_training(load_config(CONFIG_NAME), "zero3", 2)
        options = SimpleNamespace(epochs=6, save_checkpoints=False, mode="train")
        formal = resolve_options(config, options, plan)
        self.assertEqual(formal["num_train_epochs"] * steps_per_epoch(plan), 1620)
        self.assertEqual(formal["eval_strategy"], "epoch")
        with self.assertRaisesRegex(ValueError, "requires --save-checkpoints"):
            validate_saving(formal, plan, smoke=False, resume=Path("checkpoint-270"))
        with self.assertRaisesRegex(ValueError, "save_only_model"):
            validate_saving({**formal, "save_only_model": False}, plan, smoke=False, resume=None)
        options.epochs, options.mode = None, "smoke"
        smoke = resolve_options(config, options, plan)
        self.assertEqual((smoke["max_steps"], smoke["max_samples"]), (2, 16))
        self.assertEqual((smoke["save_strategy"], smoke["eval_strategy"]), ("no", "no"))
        self.assertTrue(smoke["do_eval"])
        options.save_checkpoints = True
        smoke = resolve_options(config, options, plan)
        self.assertEqual((smoke["save_strategy"], smoke["save_steps"]), ("steps", 1))
        self.assertFalse(smoke["save_only_model"])

    def test_allocator_and_preflight_compatibility(self):
        for env in ({}, {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"},
                    {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                configure_allocator()
                self.assertEqual(dict(os.environ), env or {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        ds = SimpleNamespace(__version__="0.20.1")
        with patch("training.full_worker.import_module", return_value=SimpleNamespace(installed_ops={"cpu_adam": False})):
            self.assertEqual(deepspeed_diagnostics(ds), {"deepspeed": "0.20.1", "installed_ops": {"cpu_adam": False},
                                                        "compatible_ops": None})
        with patch("training.full_worker.import_module", side_effect=ImportError):
            self.assertIsNone(deepspeed_diagnostics(ds)["installed_ops"])
        check_gpu_architecture("NVIDIA GeForce RTX 3090", (8, 6), "12.6", ["sm_86"])
        check_gpu_architecture("NVIDIA GeForce RTX 5090", (12, 0), "13.0", ["sm_120"])
        with self.assertRaisesRegex(RuntimeError, "sm_120"):
            check_gpu_architecture("NVIDIA GeForce RTX 5090", (12, 0), "12.8", ["sm_86"])

    def test_qwen_parameter_inventory_on_meta_device(self):
        base = load_config(CONFIG_NAME)["model_name_or_path"]
        config = AutoConfig.from_pretrained(base, local_files_only=True)
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(config)
            model.tie_weights()
        groups = inspect_full_model(model)
        self.assertEqual(sum(param_size(entry) for entries in groups.values() for entry in entries), 2127532032)
        groups["vision"][0][1].requires_grad_(False)
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            inspect_full_model(model)

    def test_cpu_gloo_collective(self):
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(gloo_worker, args=(str(Path(directory) / "rendezvous"),),
                                        nprocs=2, join=True)

    def test_checkpoint_layouts_and_cpu_export(self):
        for strategy, gpus in (("single", 1), ("ddp", 2), ("zero2", 2), ("zero3", 2)):
            with self.subTest(strategy=strategy), TemporaryDirectory() as folder:
                root = Path(folder) / "EXP002"
                smoke_root = root.with_name("EXP002-smoke")
                output = root / "checkpoints" / "attempt-0001"
                output.mkdir(parents=True)
                plan = {"strategy": strategy, "gpus": gpus}
                checkpoint = fake_checkpoint(output, plan, 1)
                self.assertEqual(checkpoint_step(checkpoint, plan), 1)
                exported = Path(folder) / "export"
                export_checkpoint(checkpoint, exported, root, smoke_root)
                self.assertEqual(model_files(exported), model_files(checkpoint))
                with self.assertRaises(FileExistsError):
                    export_checkpoint(checkpoint, exported, root, smoke_root)
                with self.assertRaises(ValueError):
                    export_checkpoint(checkpoint, root / "model", root, smoke_root)
                if strategy.startswith("zero"):
                    (checkpoint / "global_step1/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt").unlink()
                else:
                    (checkpoint / "optimizer.pt").unlink()
                with self.assertRaises(ValueError):
                    checkpoint_step(checkpoint, plan)

    def test_invalid_safetensors_and_index(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            fake_model(path)
            index = path / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"wrong_key": "model.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                model_files(path)
            index.unlink()
            save_file({"weight": torch.empty(0)}, path / "model.safetensors")
            with self.assertRaisesRegex(ValueError, "placeholder"):
                model_files(path)

    def test_transformers_cpu_reload(self):
        base = load_config(CONFIG_NAME)["model_name_or_path"]
        config = AutoConfig.from_pretrained(base, local_files_only=True)
        config.text_config.update({"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                                   "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                                   "rope_scaling": {"rope_type": "default", "mrope_section": [2, 3, 3]}})
        config.vision_config.update({"depth": 1, "deepstack_visual_indexes": [], "num_heads": 2,
                                     "hidden_size": 32, "intermediate_size": 64, "out_hidden_size": 32,
                                     "num_position_embeddings": 16})
        model = AutoModelForImageTextToText.from_config(config)
        processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        with TemporaryDirectory() as folder:
            source = Path(folder) / "saved"
            final = Path(folder) / "final_model"
            model.save_pretrained(source, max_shard_size="10MB")
            processor.save_pretrained(source)
            self.assertIn("model.safetensors.index.json", model_files(source))
            publish_final(source, final)
            self.assertFalse(list(source.glob("*.safetensors")))
            for file in final.glob("*.safetensors"):
                with safe_open(file, framework="pt") as shard:
                    self.assertTrue(all(shard.get_slice(key).get_dtype() == "BF16" for key in shard.keys()))
            verify_reload(final)

    def test_default_runs_publish_without_checkpoints(self):
        for smoke in (False, True):
            with self.subTest(smoke=smoke), TemporaryDirectory(dir=ROOT) as folder, patch(
                "training.exp002.model_record", return_value={"path": "test"}
            ), patch("training.exp002.verify_reload") as reload:
                root = Path(folder) / "EXP002"
                config, plan = resolve_training(load_config(CONFIG_NAME), "zero3", 2)
                config = resolve_options(
                    config, SimpleNamespace(epochs=None, save_checkpoints=False, mode="smoke" if smoke else "train"), plan
                )

                def fake_launch(gpus, mode, snapshot, report, strategy, start, end, *, rank_logs):
                    self.assertEqual((start, end), (0, 2 if smoke else 810))
                    output = root / "checkpoints" / "attempt-0001"
                    fake_model(output)
                    for name in ("trainer_state.json", "train_results.json", "eval_results.json"):
                        (output / name).write_text("{}")
                    report.write_text(json.dumps({"gpus": [], "trainable_parameters": 10,
                                                  "optimizer_steps": end, "train_samples_per_second": 3.0,
                                                  "cuda_build": None, "nccl_version": None}))

                manage_run(root, config, plan, smoke=smoke, resume=None, launch=fake_launch)
                output = root / "checkpoints" / "attempt-0001"
                reload.assert_called_once_with(output / "model-export")
                destination = root / "final_model"
                if smoke:
                    destination /= "attempt-0001"
                self.assertTrue((destination / "model.safetensors").is_file())
                self.assertFalse(list(output.glob("checkpoint-*")))
                self.assertFalse(list(output.glob("*.safetensors")))

    def test_launch_failure_resume_and_publish(self):
        config, plan = resolve_training(load_config(CONFIG_NAME), "ddp", 2)
        config.update(save_strategy="epoch", save_only_model=False)
        with TemporaryDirectory(dir=ROOT) as directory, patch(
            "training.exp002.model_record", return_value={"path": "test"}
        ), patch("training.exp002.verify_reload") as reload:
            root = Path(directory) / "EXP002"
            registry_path = root.parent / "registry.json"
            registry_path.write_text(json.dumps({"EXP001": {"status": "running"}}))
            snapshots = []

            def fake_launch(gpus, mode, snapshot, report, strategy, start, end, *, rank_logs):
                import yaml

                snapshots.append(snapshot)
                output = Path(yaml.safe_load(snapshot.read_text())["output_dir"])
                if start == 0:
                    fake_checkpoint(output, plan, 270)
                    (output / "checkpoint-540").mkdir()
                    raise subprocess.CalledProcessError(1, ["torchrun"])
                self.assertEqual((gpus, mode, strategy, start, end), (2, "train", "ddp", 270, 810))
                for step in (540, 810):
                    fake_checkpoint(output, plan, step)
                fake_model(output)
                for name in ("trainer_state.json", "train_results.json", "eval_results.json"):
                    (output / name).write_text("{}")
                report.write_text(json.dumps({"gpus": [{"rank": 0}, {"rank": 1}], "trainable_parameters": 10,
                                              "optimizer_steps": 540, "train_samples_per_second": 3.0,
                                              "cuda_build": None, "nccl_version": None}))

            def run(resume=None):
                manage_run(root, config, plan, smoke=False, resume=resume, launch=fake_launch)

            with self.assertRaises(subprocess.CalledProcessError):
                run()
            metadata_path = root / "metadata.json"
            self.assertEqual(json.loads(metadata_path.read_text())["status"], "failed")
            self.assertIn("CalledProcessError", (root / "logs/attempt-0001.log").read_text())
            first = root / "checkpoints" / "attempt-0001"
            with self.assertRaises(FileExistsError):
                run()
            with self.assertRaises(ValueError):
                run(first / "checkpoint-540")
            run(first / "checkpoint-270")
            registry = json.loads(registry_path.read_text())
            self.assertEqual(registry["EXP001"], {"status": "running"})
            self.assertEqual(registry["EXP002"]["status"], "completed")
            self.assertEqual(len(snapshots), 2)
            self.assertTrue((first / "checkpoint-540").is_dir())
            self.assertTrue((root / "final_model/model.safetensors").is_file())
            reload.assert_called_once_with(root / "checkpoints" / "attempt-0002" / "model-export")
            with self.assertRaises(ValueError):
                run(first / "checkpoint-270")


if __name__ == "__main__":
    unittest.main()
