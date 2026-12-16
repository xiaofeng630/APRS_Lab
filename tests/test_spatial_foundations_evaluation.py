import json
from pathlib import Path
import tempfile
import unittest

from evaluation.spatial_foundations import aggregate,load_records,pair_score,score


def row(raw,label):
    return dict(label=label,question='same question',regions=[dict(name='R',bbox=[200,100,212,112])],**score(raw,label))


class SpatialFoundationsEvaluationTest(unittest.TestCase):
    def test_binary_parser_rejects_other_options_and_prose(self):
        self.assertTrue(score(' 2\n',2)['correct'])
        for text in ('3','4','0','12','01','1.0','Option 1','```\n1\n```',''):
            self.assertFalse(score(text,1)['valid'])
            self.assertFalse(score(text,1)['correct'])

    def test_distribution_counts_invalid_in_denominator(self):
        m=aggregate([row('1',1),row('2',1),row('invalid',2)])
        self.assertEqual(m['accuracy'],1/3)
        self.assertEqual(m['valid_output_rate'],2/3)
        self.assertEqual(m['answer_counts'],{'1':1,'2':1,'invalid':1})
        self.assertEqual(m['gold_counts'],{'1':2,'2':1})

    def test_pair_change_is_not_pair_correctness(self):
        self.assertTrue(pair_score(row('1',1),row('2',2))['both_correct'])
        switched_wrong=pair_score(row('2',1),row('1',2))
        self.assertTrue(switched_wrong['decision_changed'])
        self.assertFalse(switched_wrong['both_correct'])
        self.assertFalse(pair_score(row('3',1),row('2',2))['decision_changed'])
        self.assertFalse(pair_score(row('1',1),row('1',2))['decision_changed'])

    def test_pair_guard_and_resume_scoring_integrity(self):
        with self.assertRaises(ValueError): pair_score(row('1',1),row('1',1))
        s=dict(id='sample',label=1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            saved=dict(s,raw_output='3',prediction=3,valid=True,correct=False)
            (p/'sample.json').write_text(json.dumps(saved))
            with self.assertRaises(ValueError): load_records(p,[s],complete=True)


if __name__=='__main__':
    unittest.main()
