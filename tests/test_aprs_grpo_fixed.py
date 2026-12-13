"""CPU checks for fixed-rollout drift and checkpoint group accounting."""

import io
import json
import math
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from training.aprs_grpo_checkpoint import read_checkpoint, write_checkpoint
from training.aprs_grpo_fixed import (
    DriftLimits,
    Progress,
    fixed_checkpoint,
    train,
    train_group,
)
from training.aprs_grpo_loss import behavior_statistics


class FixedRolloutTests(unittest.TestCase):
    def test_behavior_metrics_weight_equal_trajectories_not_equal_tokens(self):
        unchanged = torch.zeros(3, dtype=torch.float64)
        doubled = torch.tensor([math.log(2)], dtype=torch.float64)
        stats = behavior_statistics([(unchanged, 1 / 6), (doubled, 1 / 2)])
        self.assertAlmostEqual(stats["behavior_to_current_kl"], (1 - math.log(2)) / 2)
        self.assertAlmostEqual(stats["effective_sample_fraction"], 0.9)
        self.assertEqual((stats["ratio_p05"], stats["ratio_p50"], stats["ratio_p95"]), (1.0, 1.0, 2.0))
        same = behavior_statistics([(unchanged, 1 / 3)])
        self.assertEqual(same["behavior_to_current_kl"], 0)
        self.assertEqual(same["effective_sample_fraction"], 1)

    def test_drift_limits_are_independent_and_fail_closed(self):
        limits = DriftLimits()
        acceptable = {"behavior_to_current_kl": 0.02, "clip_fraction": 0.25, "effective_sample_fraction": 0.80}
        self.assertEqual(limits.violations(acceptable), [])
        for key, bad_value in (("behavior_to_current_kl", 0.021), ("clip_fraction", 0.251),
                               ("effective_sample_fraction", 0.799)):
            with self.subTest(key=key):
                self.assertEqual(limits.violations({**acceptable, key: bad_value}), [key])
        self.assertEqual(limits.violations({**acceptable, "behavior_to_current_kl": math.nan}),
                         ["nonfinite_policy_drift"])
        with self.assertRaises(ValueError):
            DriftLimits(max_behavior_kl=math.inf)

    def test_cursor_is_saved_separately_from_adam_step(self):
        class Model:
            def save_pretrained(self, path, **_):
                (path / "current").mkdir(parents=True)

        with TemporaryDirectory() as temporary, patch("training.aprs_grpo_checkpoint.rng_state", return_value={}):
            progress = Progress().consume(skipped=True)
            folder = fixed_checkpoint(Path(temporary), progress)
            self.assertEqual(folder.name, "checkpoint-00000000-group-000001")
            optimizer = SimpleNamespace(state_dict=lambda: {"state": {}})
            write_checkpoint(folder, progress.optimizer_steps, vars(progress), Model(), optimizer, "digest")
            self.assertEqual(read_checkpoint(folder), {
                "global_step": 0, "cursor": {"next_group": 1, "skipped_zero_variance": 1},
                "optimizer": {"state": {}}, "rng": {}, "current_sha256": "digest",
            })

    def test_training_stops_and_checkpoints_before_drifted_group(self):
        def mock_group(_args, _model, _groups, optimizer, _worker, group, _rows, _index):
            if group["group_id"] == "second":
                optimizer.steps += 1
                return {"status": "updated"}
            return {"status": "stopped_policy_drift", "violations": ["clip_fraction"]}

        archive = [({"group_id": name, "reward_std": variance}, [])
                   for name, variance in (("zero", 0), ("second", 2), ("drift", 3), ("unused", 1))]
        groups = {name: {} for name in ("base", "old", "reference", "current")}
        with (TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()),
              patch("training.aprs_grpo_step.load_policies", return_value=(None, groups)),
              patch("training.aprs_grpo_step.parameter_digest", return_value="original"),
              patch("torch.optim.AdamW", return_value=SimpleNamespace(steps=0)),
              patch("training.aprs_grpo_fixed.adam_step", side_effect=lambda optimizer: optimizer.steps),
              patch("training.aprs_grpo_fixed.processor_worker", return_value=nullcontext(None)),
              patch("training.aprs_grpo_fixed.train_group", side_effect=mock_group) as update,
              patch("training.aprs_grpo_fixed.save_progress", return_value=Path("checkpoint")) as checkpoint):
            output = Path(temporary)
            args = SimpleNamespace(output=output, resume=False, learning_rate=1e-6,
                                   max_optimizer_steps=None, checkpoint_interval=25)
            status = train(args, {"base": "base", "source_adapter": "adapter"}, archive)
            result = json.loads((output / "summary.json").read_text())
            metrics = [json.loads(path.read_text()) for path in sorted((output / "metrics").glob("*.json"))]
        self.assertEqual(status, "stopped_policy_drift")
        self.assertEqual((result["next_group"], result["optimizer_steps"], result["skipped_zero_variance"]), (2, 1, 1))
        self.assertEqual(result["stopping_group"], "drift")
        self.assertEqual([row["status"] for row in metrics], ["skipped_zero_variance", "updated", "stopped_policy_drift"])
        self.assertEqual([call.args[5]["group_id"] for call in update.call_args_list], ["second", "drift"])
        self.assertEqual(checkpoint.call_args.args[1], Progress(next_group=2, skipped_zero_variance=1))

    def test_drifted_gradient_accumulation_never_reaches_adamw(self):
        with (TemporaryDirectory() as temporary,
              patch("training.aprs_grpo_fixed.prepare_jobs",
                    return_value=({"decisions": 1, "generated_tokens": 1, "preparation_seconds": 0}, [])),
              patch("training.aprs_grpo_fixed.frozen_logprobs",
                    return_value=([], {"mean_abs_error": 0.001, "max_abs_error": 0.01}, True)),
              patch("training.aprs_grpo_step.select_adapter"),
              patch("training.aprs_grpo_step.phase", side_effect=lambda *_: nullcontext()),
              patch("training.aprs_grpo_step.evaluate_group",
                    return_value={"behavior_to_current_kl": 0.03, "clip_fraction": 0, "effective_sample_fraction": 1})):
            optimizer = Mock()
            args = SimpleNamespace(output=Path(temporary), drift_limits=DriftLimits())
            result = train_group(args, None, {}, optimizer, None, {"group_id": "group"}, [], 0)
        self.assertEqual(result["status"], "stopped_policy_drift")
        self.assertEqual(result["violations"], ["behavior_to_current_kl"])
        self.assertEqual(optimizer.zero_grad.call_count, 2)
        optimizer.step.assert_not_called()
