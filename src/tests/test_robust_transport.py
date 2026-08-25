import unittest

from shift_cp.robust_transport import (
    monotone_score,
    robust_transport_threshold,
    robust_prediction_sets,
)


class RobustTransportTest(unittest.TestCase):
    def test_score_transform_is_monotone_in_score_and_proxy(self):
        self.assertLessEqual(monotone_score(0.2, 0.4, 0.1, 0.5), monotone_score(0.4, 0.4, 0.1, 0.5))
        self.assertLessEqual(monotone_score(0.4, 0.2, 0.1, 0.5), monotone_score(0.4, 0.8, 0.1, 0.5))

    def test_zero_temperature_and_zero_beta_match_unweighted_scores(self):
        result = robust_transport_threshold(
            [0.2, 0.4, 0.8], [0.1, 0.2, 0.3], [0.7, 0.8], 0.1, eta=0.0, beta=0.0
        )
        self.assertEqual(result["threshold"], 0.8)
        self.assertEqual(result["eta"], 0.0)

    def test_prediction_sets_respect_budget_and_return_diagnostics(self):
        calibration = [[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.8, 0.1, 0.1]]
        labels = [0, 1, 0]
        target = [[0.45, 0.4, 0.15], [0.5, 0.3, 0.2]]
        result = robust_prediction_sets(calibration, labels, target, 0.1, 2, eta=0.25, beta=0.1)
        self.assertEqual(len(result["prediction_sets"]), len(target))
        self.assertTrue(all(len(row) <= 2 for row in result["prediction_sets"]))
        self.assertIn("transport_distance", result)

