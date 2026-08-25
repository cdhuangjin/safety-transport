import unittest

from shift_cp.transport_conformal import (
    transport_weighted_threshold,
    unlabeled_score_proxy,
    wasserstein_1d_distance,
)


class TransportConformalTest(unittest.TestCase):
    def test_unlabeled_proxy_is_finite_and_bounded(self):
        scores = unlabeled_score_proxy([[0.8, 0.2], [0.5, 0.5]])
        self.assertEqual(scores, [0.19999999999999996, 0.5])
        self.assertTrue(all(0.0 <= value <= 1.0 for value in scores))

    def test_identical_distributions_have_zero_transport_distance(self):
        self.assertAlmostEqual(wasserstein_1d_distance([0.1, 0.2], [0.1, 0.2]), 0.0)

    def test_weighted_threshold_is_deterministic_and_shift_sensitive(self):
        calibration_scores = [0.1, 0.2, 0.3, 0.4]
        calibration_proxy = [0.1, 0.2, 0.3, 0.4]
        target_proxy = [0.3, 0.4, 0.4, 0.5]
        first = transport_weighted_threshold(
            calibration_scores, calibration_proxy, target_proxy, alpha=0.25, bins=4
        )
        second = transport_weighted_threshold(
            calibration_scores, calibration_proxy, target_proxy, alpha=0.25, bins=4
        )
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["threshold"], 0.3)
        self.assertGreater(first["transport_distance"], 0.0)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            transport_weighted_threshold([], [], [0.1], alpha=0.1)
        with self.assertRaises(ValueError):
            transport_weighted_threshold([0.1], [0.1], [0.2], alpha=0.0)

