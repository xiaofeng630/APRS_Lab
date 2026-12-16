import unittest

from evaluation.action_reasoning_smoke import score
from evaluation.action_reasoning_v2 import pair_score, pair_summary


ACTIONS = [[25,0],[-25,0],[0,25],[0,-25]]


def row(raw,label):
    return dict(label=label,actions=ACTIONS,**score(raw,label,[.1,.6,.3,.2]))


class ActionReasoningV2EvaluationTest(unittest.TestCase):
    def test_two_correct_is_also_correct_change(self):
        result = pair_score(row('1',1),row('2',2))
        self.assertTrue(result['both_correct'])
        self.assertTrue(result['decision_changed'])
        self.assertTrue(result['correct_decision_changed'])

    def test_change_and_correct_change_have_different_denominators(self):
        results = [pair_score(row('1',1),row('2',2)),
                   pair_score(row('3',1),row('4',2)),
                   pair_score(row('1',1),row('1',2))]
        metrics = pair_summary(results)
        self.assertEqual(metrics['paired_accuracy'],1/3)
        self.assertEqual(metrics['decision_change_rate'],2/3)
        self.assertEqual(metrics['correct_decision_change_rate'],1/3)
        self.assertEqual(metrics['correct_among_changed_rate'],.5)

    def test_invalid_outputs_do_not_create_action_changes(self):
        result = pair_score(row('invalid',1),row('2',2))
        self.assertFalse(result['both_valid'])
        self.assertFalse(result['decision_changed'])
        self.assertFalse(result['correct_decision_changed'])
        metrics = pair_summary([result])
        self.assertIsNone(metrics['correct_among_changed_rate'])

    def test_pair_requires_same_candidates_and_flipped_gold(self):
        with self.assertRaises(ValueError):
            pair_score(row('1',1),row('1',1))
        b = row('2',2)
        b['actions'] = list(reversed(ACTIONS))
        with self.assertRaises(ValueError):
            pair_score(row('1',1),b)


if __name__=='__main__':
    unittest.main()
