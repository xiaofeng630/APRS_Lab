"""CPU-only checks for the EXP009 search rewards and group normalization."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.aprs_rl_reward import RewardConfig, normalize_advantages, score_rollout, score_trajectory


def trajectory(distances, termination, visibility=1.0):
    steps = [{"action": {"action": "move"}, "observation_index": i, "result_observation_index": i + 1}
             for i in range(len(distances) - 1)]
    if termination != "step_limit":
        last_frame = len(distances) - 1
        steps.append({"action": {"action": "stop"} if termination == "model_stop" else None,
                      "observation_index": last_frame, "result_observation_index": last_frame})
    return {"steps": steps, "end_reason": termination,
            "observations": [{"target_angle_error_deg": distance, "target_visible_fraction": visibility}
                             for distance in distances]}


class SearchRewardTests(unittest.TestCase):
    def score(self, distances, termination, visibility=1.0):
        doc = trajectory(distances, termination, visibility)
        return score_trajectory(doc, RewardConfig(), max_steps=len(doc["steps"]))

    def test_fast_and_inefficient_success(self):
        fast = self.score([40, 10], "model_stop", 0.8)
        slow = self.score([40, 55, 35, 10], "model_stop", 0.8)
        self.assertTrue(fast["success"])
        self.assertAlmostEqual(fast["distance_reward"], 0.6)
        self.assertEqual((fast["decisions"], fast["moves"]), (2, 1))
        self.assertAlmostEqual(fast["total_reward"], 5.5)
        self.assertAlmostEqual(slow["distance_reward"], 0.6)
        self.assertAlmostEqual(slow["total_reward"], 5.3)

    def test_wrong_stop_and_invalid_action_never_earn_move_credit_at_terminal(self):
        wrong = self.score([30], "model_stop", 0.7999)
        invalid = self.score([40, 10], "invalid_action")
        self.assertFalse(wrong["success"])
        self.assertEqual((wrong["moves"], wrong["total_reward"]), (0, -3.0))
        self.assertFalse(invalid["success"])
        self.assertEqual((invalid["decisions"], invalid["moves"]), (2, 1))
        self.assertAlmostEqual(invalid["total_reward"], -2.5)

    def test_move_penalties_and_last_move_on_a_step_limit(self):
        cycle = self.score([40, 10, 40, 10, 40], "step_limit")
        close_at_limit = self.score([40, 30, 23, 12, 10], "step_limit")
        self.assertFalse(cycle["success"])
        self.assertEqual((cycle["moves"], cycle["terminal_reward"]), (4, -3.0))
        self.assertAlmostEqual(cycle["distance_reward"], 0.0)
        self.assertAlmostEqual(cycle["total_reward"], -3.4)
        self.assertAlmostEqual(close_at_limit["distance_reward"], 0.6)
        self.assertAlmostEqual(close_at_limit["total_reward"], -2.8)

    def test_rejects_technical_failures_and_broken_transitions(self):
        doc = trajectory([40, 10], "step_limit")
        with self.assertRaises(ValueError):
            score_trajectory(doc, RewardConfig(), max_steps=2)
        doc["end_reason"] = "api_error"
        with self.assertRaises(ValueError):
            score_trajectory(doc, RewardConfig(), max_steps=1)
        doc = trajectory([40, 10], "invalid_action")
        doc["steps"][0]["result_observation_index"] = 0
        with self.assertRaises(ValueError):
            score_trajectory(doc, RewardConfig(), max_steps=2)

    def test_custom_weights_and_threshold(self):
        config = RewardConfig(distance_weight=0.1, move_penalty=-0.2, success_reward=2,
                              failure_reward=-1, stop_visibility=0.9)
        good = score_trajectory(trajectory([10, 0], "model_stop"), config, max_steps=2)
        wrong = score_trajectory(trajectory([10, 0], "model_stop", 0.85), config, max_steps=2)
        self.assertAlmostEqual(good["total_reward"], 2.8)
        self.assertAlmostEqual(wrong["total_reward"], -0.2)

    def test_advantage_uses_population_std_and_relative_order(self):
        # Both rewards describe failures, yet the better one has positive advantage.
        center, spread, advantages = normalize_advantages([-5.0, -3.0])
        self.assertEqual((center, spread), (-4.0, 1.0))
        self.assertEqual(advantages, [-1 / (1 + 1e-8), 1 / (1 + 1e-8)])
        self.assertEqual(normalize_advantages([2.0] * 8), (2.0, 0.0, [0.0] * 8))
        self.assertEqual(normalize_advantages([2.0]), (2.0, 0.0, [0.0]))

    def test_groups_are_independent_and_incomplete_group_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = {"task_ids": ["a", "b"], "group_size": 2, "max_steps": 2,
                    "policy": {"logprobs_mode": "raw_logprobs"}, "generation": {"temperature": 0.8}}
            (root / "run.json").write_text(json.dumps(plan))
            for task in plan["task_ids"]:
                for slot in (1, 2):
                    group_id, identity = f"{task}-group", f"{task}-trajectory-{slot}"
                    doc = trajectory([40, 10], "model_stop" if task == "a" and slot == 1 else "invalid_action")
                    doc.update(task_id=task, group_id=group_id, group_slot=slot, trajectory_id=identity,
                               policy=plan["policy"], generation=plan["generation"])
                    path = root / "groups" / group_id / identity / "trajectory.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(doc))
            scores = score_rollout(root, RewardConfig())
            values = [row["advantage"] for row in scores["trajectories"]]
            self.assertGreater(values[0], 0)
            self.assertLess(values[1], 0)
            self.assertEqual(values[2:], [0.0, 0.0])
            path.unlink()
            with self.assertRaisesRegex(ValueError, "组不完整"):
                score_rollout(root, RewardConfig())
