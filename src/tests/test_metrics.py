import unittest

from shift_cp.metrics import coverage_deviation, mean_set_size, risk_coverage_auc, selective_prediction_metrics


class MetricsTest(unittest.TestCase):
    def test_coverage_deviation_uses_empirical_coverage_against_nominal(self):
        prediction_sets = [[1, 0, 1], [1, 1, 0], [1, 0, 1], [1, 0, 1]]
        labels = [0, 0, 2, 1]

        # Three of four labels are covered, nominal coverage is 0.90.
        self.assertAlmostEqual(coverage_deviation(prediction_sets, labels, nominal=0.90), 0.15)

    def test_mean_set_size_counts_selected_labels(self):
        prediction_sets = [[1, 0, 1], [0, 1, 0], [1, 0, 0]]

        self.assertAlmostEqual(mean_set_size(prediction_sets), 4 / 3)

    def test_risk_coverage_auc_rewards_confidence_that_ranks_errors_last(self):
        correctness = [1, 1, 0, 0]
        good_confidence = [0.9, 0.8, 0.2, 0.1]
        bad_confidence = [0.1, 0.2, 0.8, 0.9]

        self.assertLess(
            risk_coverage_auc(correctness, good_confidence),
            risk_coverage_auc(correctness, bad_confidence),
        )

    def test_selective_metrics_count_abstentions_in_total_coverage_only(self):
        result = selective_prediction_metrics([[0], [], [1, 2]], [0, 1, 2], [False, True, False])

        self.assertAlmostEqual(result["total_coverage"], 2 / 3)
        self.assertAlmostEqual(result["service_coverage"], 1.0)
        self.assertAlmostEqual(result["abstention_rate"], 1 / 3)
        self.assertAlmostEqual(result["service_mean_set_size"], 1.5)
        self.assertEqual(result["abstention_count"], 1)


if __name__ == '__main__':
    unittest.main()
