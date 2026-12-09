import unittest

from evaluation.rollout_compare import model_summary, task_metrics

CAMERA = {"hfov_deg": 52.76, "vfov_deg": 31.18}


def rollout(fractions, *, stop=True):
    positions = [{"yaw_deg": yaw, "pitch_deg": 0} for yaw in (179, -179, -179)[:len(fractions)]]
    steps = []
    decisions = len(positions) if stop else len(positions) - 1
    for index in range(decisions):
        moved = index + 1 < len(positions)
        result = index + moved
        steps.append({"index": index, "observation_index": index, "result_observation_index": result,
                      "before": positions[index], "after": positions[result],
                      "action": {"action": "move" if moved else "stop"},
                      "api": {"requested": True, "elapsed_seconds": 0.5}})
    return {
        "sample_id": "sample_000001", "scene_id": "scene", "instruction": "target",
        "initial_orientation": positions[0], "target_orientation": positions[-1],
        "observations": [{"index": i, "orientation": position, "box_visible_fraction": fraction}
                         for i, (position, fraction) in enumerate(zip(positions, fractions))],
        "steps": steps, "end_reason": "model_stop" if stop else "step_limit",
    }


def compute(doc, limit=10):
    return task_metrics(doc, "sample_000001", limit, CAMERA, None)


class RolloutCompareTests(unittest.TestCase):
    def test_initial_view_counts_for_discovery_and_not_for_move_or_inference(self):
        row = compute(rollout([0.8]))
        self.assertTrue(row["success"])
        self.assertEqual((row["first_hit_move"], row["moves"], row["decisions"], row["stops"]), (0, 0, 1, 1))
        self.assertIsNone(row["search_overlap"])
        self.assertEqual(row["inference_total_seconds"], 0.5)

    def test_discovery_move_is_search_and_later_move_is_post_discovery(self):
        row = compute(rollout([0.2, 0.8, 0.7]))
        self.assertTrue(row["discovered"])
        self.assertTrue(row["wrong_stop"])
        self.assertEqual((row["first_hit_move"], row["search_moves"], row["post_hit_moves"]), (1, 1, 1))
        self.assertEqual((row["yaw_deg"], row["search_yaw_deg"], row["post_hit_yaw_deg"]), (2, 2, 0))
        self.assertLess(row["search_overlap"], 1)
        self.assertEqual(row["post_hit_overlap"], 1)

    def test_step_limit_is_failure_even_if_the_last_move_finds_the_target(self):
        row = compute(rollout([0.2, 1.0], stop=False), limit=1)
        summary = model_summary([row], [])
        self.assertEqual((summary["sr"], summary["tdr"], summary["step_limit"]), (0, 1, 1))
        self.assertIsNone(summary["stop_precision"])

    def test_missing_visibility_and_timing_preserve_known_motion(self):
        doc = rollout([None, 0.8])
        del doc["steps"][0]["api"]["elapsed_seconds"]
        row = compute(doc)
        self.assertTrue(row["success"])
        self.assertEqual(row["moves"], 1)
        self.assertIsNone(row["first_hit_move"])
        self.assertIsNone(row["search_overlap"])
        self.assertIsNone(row["inference_total_seconds"])

    def test_bad_trajectory_index_is_explicit(self):
        doc = rollout([0.2, 0.8])
        doc["steps"][0]["result_observation_index"] = 0
        with self.assertRaisesRegex(ValueError, "invalid result PT/index"):
            compute(doc)
