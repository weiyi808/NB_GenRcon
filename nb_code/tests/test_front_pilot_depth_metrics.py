import unittest

import numpy as np

from nb_code.evaluate_front_pilot_depth import depth_statistics


class FrontPilotDepthMetricsTests(unittest.TestCase):
    def test_pooled_depth_errors_and_completeness(self):
        scores = depth_statistics(np.array([1., 2., 4., 0.]), np.array([2., 2., 0., 1.]))
        self.assertAlmostEqual(scores['mae_release_units'], .5)
        self.assertAlmostEqual(scores['rmse_release_units'], np.sqrt(.5))
        self.assertAlmostEqual(scores['absrel'], .5)
        self.assertAlmostEqual(scores['completeness'], 2/3)
        self.assertEqual(scores['common_pixels'], 2)

    def test_no_prediction_is_missing_not_perfect(self):
        scores = depth_statistics(np.ones(4), np.zeros(4))
        self.assertIsNone(scores['mae_release_units'])
        self.assertEqual(scores['completeness'], 0.)
        with self.assertRaises(ValueError):
            depth_statistics(np.ones(4), np.ones((1, 4)))
