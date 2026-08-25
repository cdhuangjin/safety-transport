import unittest

from shift_cp.adaptive_aps import (
    bounded_mondrian_prediction_set,
    calibrate_adaptive_aps,
)


class AdaptiveApsTest(unittest.TestCase):
    def test_class_conditional_thresholds_are_deterministic(self):
        probabilities = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] * 4
        labels = [0, 1, 2] * 4
        first = calibrate_adaptive_aps(probabilities, labels, alpha=0.05, num_classes=3)
        second = calibrate_adaptive_aps(probabilities, labels, alpha=0.05, num_classes=3)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)

    def test_prediction_set_respects_class_threshold_and_k_cap(self):
        thresholds = [0.95, 0.95, 0.95]
        prediction_set = bounded_mondrian_prediction_set([0.5, 0.3, 0.2], thresholds, max_set_size=2)
        self.assertEqual(prediction_set, [0, 1])

    def test_invalid_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            bounded_mondrian_prediction_set([0.5, 0.5], [0.9, 0.9], max_set_size=0)

