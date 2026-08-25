import unittest

from shift_cp.conformal import aps_nonconformity, conformal_quantile, aps_prediction_set


class ConformalTest(unittest.TestCase):
    def test_aps_nonconformity_is_cumulative_probability_to_true_label(self):
        probabilities = [0.6, 0.1, 0.3]

        self.assertAlmostEqual(aps_nonconformity(probabilities, label=2), 0.9)

    def test_conformal_quantile_is_calibration_only_quantile(self):
        self.assertAlmostEqual(conformal_quantile([0.1, 0.2, 0.4, 0.8], alpha=0.25), 0.8)

    def test_aps_prediction_set_contains_highest_probability_classes_first(self):
        prediction_set = aps_prediction_set([0.6, 0.1, 0.3], threshold=0.85)

        self.assertEqual(prediction_set, [1, 0, 1])
