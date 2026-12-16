import tempfile
import unittest
from pathlib import Path

from evaluation.action_reasoning_smoke import aggregate, baselines, fingerprints, score


class ActionReasoningEvaluationTest(unittest.TestCase):
    def test_strict_parser_and_invalid_penalty(self):
        gains=[.1,.3,.6,.9]
        self.assertTrue(score(' 4\n',4,gains)['correct'])
        for raw in ('Option 4','4 or 3','04','4.0','```\n4\n```','0','5',''):
            row=score(raw,4,gains)
            self.assertFalse(row['valid'])
            self.assertFalse(row['correct'])
            self.assertEqual(row['selected_gain'],0)
            self.assertAlmostEqual(row['regret'],.9)

    def test_denominators_and_valid_only_metrics(self):
        rows=[score('4',4,[.1,.3,.6,.9]),score('invalid',4,[.1,.3,.6,.9])]
        metrics=aggregate(rows)
        self.assertEqual(metrics['accuracy'],.5)
        self.assertEqual(metrics['valid_output_rate'],.5)
        self.assertAlmostEqual(metrics['mean_selected_gain'],.45)
        self.assertAlmostEqual(metrics['mean_regret'],.45)
        self.assertAlmostEqual(metrics['valid_only_mean_selected_gain'],.9)

    def test_baseline_tie_is_label_independent_and_random_expectation_exact(self):
        sample=dict(state_id='test',variant='plain',label=4,gains=[.1,.3,.6,.9],actions=[[30,40],[-50,0],[5,0],[0,5]])
        summary,records=baselines([sample])
        self.assertEqual(records[0]['largest_rotation_option'],1)
        self.assertEqual(summary['random_exact_expectation']['accuracy'],.25)
        self.assertAlmostEqual(summary['random_exact_expectation']['mean_selected_gain'],.475)
        self.assertAlmostEqual(summary['random_exact_expectation']['mean_regret'],.425)
        self.assertEqual(baselines([sample]),baselines([sample]))

    def test_dataset_fingerprints_detect_content_change(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'sample';p.write_text('a')
            before=fingerprints(root)
            p.write_text('b')
            self.assertNotEqual(before,fingerprints(root))


if __name__=='__main__':
    unittest.main()
