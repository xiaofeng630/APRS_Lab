"""CPU checks for native rollout extraction and online training bookkeeping."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training.runtime import setup_local_runtime

setup_local_runtime()

import numpy as np
import torch

from evaluation.hos_rollout import track_loop
from training.aprs_grpo_online import adam_step, cursor, snapshot_old
from training.aprs_grpo_sampling import action_reply, sampled_tokens


class OnlineGrpoTests(unittest.TestCase):
    def test_batch_scores_keep_eos_and_exclude_finished_row_padding(self):
        scores = (torch.tensor([[0., 1., 2.], [1., 2., 3.]]),
                  torch.tensor([[3., 2., 1.], [0., 1., 2.]]),
                  torch.tensor([[0., 1., 2.], [2., 1., 0.]]))
        prefix = [91, 92]
        tokens, logprobs, reason = sampled_tokens(torch.tensor(prefix + [1, 2, 0]), scores, 0, 2, [2])
        self.assertEqual((tokens, reason), ([1, 2], "stop"))
        torch.testing.assert_close(logprobs, torch.stack(
            [scores[0][0].log_softmax(0)[1], scores[1][0].log_softmax(0)[2]]))
        tokens, _, reason = sampled_tokens(torch.tensor(prefix + [0, 1, 0]), scores, 1, 2, [2])
        self.assertEqual((tokens, reason), ([0, 1, 0], "length"))

    def test_compact_track_keeps_transitions_without_frames_on_disk(self):
        task = {"initial_pose_deg": [0., 0.], "instruction": "Flower"}
        pano = np.zeros((32, 64, 3), dtype=np.uint8)
        with TemporaryDirectory() as path:
            root = Path(path)
            track = track_loop(root, "task", task, pano, 1, camera=(52.76, 31.18, (16, 8)), numbered=True)
            next(track)
            with self.assertRaises(StopIteration) as finished:
                track.send(action_reply('{"action":"stop"}', "stop", 0., 0., 0.))
            doc = finished.exception.value
            self.assertEqual(doc["end_reason"], "model_stop")
            self.assertEqual(doc["steps"][0]["result_observation_index"], 0)
            self.assertNotIn("rgb", doc["observations"][0])
            self.assertEqual(list(root.iterdir()), [])

    def test_snapshot_preserves_param_identity_and_frozen_reference(self):
        current = torch.nn.Parameter(torch.tensor([1., 2.]))
        old = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        reference = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        groups = {"current": {"weight": current}, "old": {"weight": old}, "reference": {"weight": reference}}
        optimizer = torch.optim.AdamW([current], lr=1e-6)
        self.assertEqual(adam_step(optimizer), 0)
        snapshot_old(groups)
        self.assertIs(groups["old"]["weight"], old)
        self.assertTrue(torch.equal(old, current))
        self.assertFalse(old.requires_grad)
        torch.testing.assert_close(reference, torch.zeros(2))
        self.assertEqual(cursor(1, 2), {"epoch": 0, "task_index": 1})
        self.assertEqual(cursor(2, 2), {"epoch": 1, "task_index": 0})
