"""Offline checks for EXP012 routing and fixed task order (no model or API)."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import aprs_exp012 as exp


class Exp012Tests(unittest.TestCase):
    def test_rejects_changed_task_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            names = [f'test-{i:06d}' for i in range(200)]
            (root / 'sampling.json').write_text(json.dumps({'task_ids': names}))
            (root / 'manifest.json').write_text(json.dumps({'tasks': names}))
            with patch.multiple(exp, SAMPLE=root, BASELINE=root):
                self.assertEqual(exp.selection(), names)
                (root / 'manifest.json').write_text(json.dumps({'tasks': names[::-1]}))
                with self.assertRaisesRegex(ValueError, 'order'):
                    exp.selection()

    def test_evaluate_routes_to_exp012_and_restores_globals_after_error(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'registration.json').write_text(json.dumps({'adapter_sha256': 'hash'}))
            original = exp.aprs_test.SERVED_MODEL, exp.aprs_test.write_page

            def run(*args, **kwargs):
                self.assertEqual(exp.aprs_test.SERVED_MODEL, 'aprs-exp012')
                self.assertEqual(args[1], root / 'result')
                self.assertEqual(args[6], {exp.aprs_test.BENCHMARK: ['task']})
                self.assertEqual(kwargs['concurrency'], 2)
                raise RuntimeError('mock interruption')

            with (patch.multiple(exp, REGISTRY=root, RESULT=root / 'result'),
                  patch.object(exp, 'sha', return_value='hash'),
                  patch.object(exp, 'selection', return_value=['task']),
                  patch.object(exp.aprs_test, 'load_full_selection', return_value={}),
                  patch.object(exp.aprs_test, 'run', side_effect=run)):
                with self.assertRaisesRegex(RuntimeError, 'mock interruption'):
                    exp.evaluate()
            self.assertEqual((exp.aprs_test.SERVED_MODEL, exp.aprs_test.write_page), original)

    def test_four_way_compare_writes_six_pairs_and_rejects_protocol_drift(self):
        from evaluation import aprs_exp009 as comparison
        with TemporaryDirectory() as temp:
            root = Path(temp)
            directories = [root / name for name in ('EXP008', 'EXP009', 'EXP011', 'EXP012')]
            plan = {key: 'same' for key in comparison.PROTOCOL_KEYS}
            plan.update(tasks=['test-1'], selection='benchmark')
            doc = {'task_id': 'test-1', 'task': {'category': 'EGO'}, 'end_reason': 'model_stop',
                   'metrics': {'success': True, 'detected': True, 'spl_search': 1,
                               'revisits': 0, 'moves': 1, 'wrong_stop': False}}
            for directory in directories:
                (directory / 'exp008/test-1').mkdir(parents=True)
                (directory / 'manifest.json').write_text(json.dumps(plan))
                (directory / 'exp008/test-1/trajectory.json').write_text(json.dumps(doc))
            summary = dict(sr_search=1, tdr=1, spl_search=1, revisit_rate=0)
            with (patch.multiple(comparison, BASELINE=directories[0], RESULT=directories[1]),
                  patch.object(comparison.aprs_test, 'summarize', return_value=summary),
                  patch.object(comparison, 'oscillations', return_value=0)):
                destination = directories[3] / 'comparison'
                comparison.compare(directories[2], exp012=directories[3], destination=destination)
                result = json.loads((destination / 'paired.json').read_text())
                self.assertEqual(len(result['models']), 4)
                self.assertEqual(len(result['pairs']), 12)  # Six deltas and six outcome counts.
                plan['max_steps'] = 'changed'
                (directories[3] / 'manifest.json').write_text(json.dumps(plan))
                with self.assertRaisesRegex(ValueError, 'protocol mismatch'):
                    comparison.compare(directories[2], exp012=directories[3], destination=destination)
