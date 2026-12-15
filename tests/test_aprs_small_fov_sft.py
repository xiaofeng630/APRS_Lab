"""CPU checks for panorama and exact-task SFT holdout policies."""

import unittest

from data_builder.aprs_small_fov_sft import holdout_matches, panorama_id, task_signature


class SmallFOVHoldoutTests(unittest.TestCase):
    def test_task_policy_allows_different_target_or_start_on_shared_panorama(self):
        row = {"Description": "the chair", "Category": "UNIQ", "Pt_Theta": 0,
               "Pt_Phi": 0, "Box_X": 100, "Box_Y": 200, "Box_W": 30, "Box_H": 40}
        scene, digest = "scene.jpg", "original-panorama-sha256"
        signature = task_signature(row)
        task_groups = {"test": ({(panorama_id(scene), signature)}, {(digest, signature)})}
        panorama_groups = {"test": ({panorama_id(scene)}, {digest})}
        self.assertEqual(holdout_matches(task_groups, scene, digest, row, True), ["test"])
        # A renamed byte-identical panorama still represents the same task.
        self.assertEqual(holdout_matches(task_groups, "alias.png", digest, row, True), ["test"])
        for changed in ({"Description": "the table"}, {"Box_X": 300}, {"Pt_Theta": 15}):
            with self.subTest(changed=changed):
                other = {**row, **changed}
                self.assertEqual(holdout_matches(task_groups, scene, digest, other, True), [])
                self.assertEqual(holdout_matches(panorama_groups, scene, digest, other), ["test"])


if __name__ == "__main__":
    unittest.main()
