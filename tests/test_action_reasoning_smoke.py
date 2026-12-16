import random
import unittest

import numpy as np

from data_builder.action_reasoning_smoke import MIN_GAP, WINNER_GAP, candidate_overlay, select_candidates
from data_builder.action_spatial_smoke import pose_after
from data_builder.spatial_smoke_geometry import view_mask


class ActionReasoningSmokeTest(unittest.TestCase):
    def test_separated_executable_candidates_at_pitch_limit(self):
        history = view_mask(175, 90, 175, 480, 240)
        candidates = select_candidates(history, [175, 90], 175, random.Random(42))
        self.assertEqual(len({tuple(c['action']) for c in candidates}), 4)
        scores = sorted(c['new_fraction'] for c in candidates)
        self.assertGreaterEqual(min(np.diff(scores)), MIN_GAP)
        self.assertGreaterEqual(scores[-1]-scores[-2], WINNER_GAP)
        for c in candidates:
            self.assertEqual(pose_after([175, 90], c['action']), c['pose'])

    def test_cross_seam_footprint_has_no_false_vertical_edge(self):
        base = np.zeros((180, 360, 3), np.uint8)
        output = candidate_overlay(base, [{'pose': [179, 0]}], 0)
        # The equatorial seam lies inside this FOV, so it is not a footprint edge.
        self.assertTrue(np.array_equal(output[90, 0], base[90, 0]))
        self.assertTrue(np.array_equal(output[90, -1], base[90, -1]))
        self.assertTrue(np.any(output[70:110]))
        self.assertFalse(np.any(base))  # Rendering leaves the shared plain input intact.


if __name__ == '__main__':
    unittest.main()
