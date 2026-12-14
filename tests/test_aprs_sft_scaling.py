"""Statistical estimator checks; no real data, model or inference service."""

import unittest
import numpy as np

from tools.report_aprs_sft_scaling import FEATURES, estimates, exact_mcnemar, holm, paired_bootstrap, oscillations


class ScalingTests(unittest.TestCase):
    def test_exact_mcnemar_and_holm(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertAlmostEqual(exact_mcnemar(1, 9), 22 / 1024)
        self.assertEqual(exact_mcnemar(1, 9), exact_mcnemar(9, 1))
        np.testing.assert_allclose(holm([.04, .001, .03]), [.06, .003, .06])

    def test_ratio_of_sums_and_success_conditional_mean(self):
        data = np.zeros((2, len(FEATURES)))
        for name, values in {'success':[1,0], 'success_decisions':[4,0],
                             'revisits':[1,0], 'moves':[1,9], 'decisions':[4,10]}.items():
            data[:, FEATURES.index(name)] = values
        result = estimates(data.sum(axis=0), 2)
        self.assertEqual(result['SR_search'], .5)
        self.assertEqual(result['AS_search'], 4)
        self.assertEqual(result['Revisit Rate'], .1)  # Not the mean of 1/1 and 0/9.
        self.assertEqual(result['Mean Decisions'], 7)
        boot = paired_bootstrap(data, data, repetitions=1000)
        self.assertEqual(boot['SR_search']['ci_low'], 0)
        self.assertEqual(boot['SR_search']['ci_high'], 0)
        cluster = paired_bootstrap(data, data, repetitions=1000, clusters=['scene', 'scene'])
        self.assertEqual(cluster['Revisit Rate']['ci_high'], 0)

    def test_oscillations_wrap_yaw_and_ignore_stationary_pose(self):
        doc = {'observations':[{'yaw':180,'pitch':0},{'yaw':90,'pitch':0},{'yaw':-180,'pitch':0}]}
        self.assertEqual(oscillations(doc), 1)
        doc['observations'][1]['yaw'] = 180
        self.assertEqual(oscillations(doc), 0)
