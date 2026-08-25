import unittest

from shift_cp.baselines import (
    bounded_mondrian_set,
    calibrate_transport_weighted_aps,
    evaluate_fixed_prediction_sets,
    fit_mondrian_thresholds,
)
from shift_cp.transport_conformal import transport_weighted_threshold, unlabeled_score_proxy


class BaselineTests(unittest.TestCase):
    def test_mondrian_set_respects_budget(self):
        probs = [0.6, 0.3, 0.1]
        thresholds = [0.7, 0.7, 0.7]
        self.assertEqual(bounded_mondrian_set(probs, thresholds, 1), [0])

    def test_threshold_fit_is_finite_and_aligned(self):
        probs = [[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]]
        thresholds = fit_mondrian_thresholds(probs, [0, 1, 0], 0.05, 2)
        self.assertEqual(len(thresholds), 2)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in thresholds))

    def test_summary(self):
        result = evaluate_fixed_prediction_sets([[0.7], [0.3]], [0, 1], [[0], [0]])
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["mean_set_size"], 1.0)

    def test_transport_weighted_aps_uses_source_scores_and_adaptation_proxies(self):
        probabilities = [[0.8, 0.2], [0.3, 0.7], [0.55, 0.45]]
        labels = [0, 1, 1]
        target_adaptation = [[0.4, 0.6], [0.5, 0.5], [0.35, 0.65]]

        result = calibrate_transport_weighted_aps(
            probabilities, labels, target_adaptation, alpha=0.25, histogram_bins=4
        )
        expected = transport_weighted_threshold(
            [0.8, 0.7, 1.0],
            unlabeled_score_proxy(probabilities),
            unlabeled_score_proxy(target_adaptation),
            alpha=0.25,
            bins=4,
        )

        self.assertEqual(result["threshold"], expected["threshold"])
        self.assertEqual(result["weights"], expected["weights"])
        self.assertEqual(result["transport_distance"], expected["transport_distance"])
        self.assertEqual(result["histogram_bins"], 4)
        self.assertNotIn("bins", result)

    def test_transport_weighted_aps_rejects_invalid_inputs(self):
        valid_probabilities = [[0.8, 0.2]]
        valid_labels = [0]
        valid_target_adaptation = [[0.6, 0.4]]

        invalid_calls = [
            ([], [], valid_target_adaptation, 0.1, 20),
            (valid_probabilities, [], valid_target_adaptation, 0.1, 20),
            (valid_probabilities, valid_labels, [], 0.1, 20),
            (valid_probabilities, valid_labels, valid_target_adaptation, 0.0, 20),
            (valid_probabilities, valid_labels, valid_target_adaptation, 0.1, 1),
            (valid_probabilities, valid_labels, valid_target_adaptation, 0.1, 2.5),
            (valid_probabilities, valid_labels, valid_target_adaptation, 0.1, "20"),
            (valid_probabilities, valid_labels, valid_target_adaptation, 0.1, None),
            (valid_probabilities, valid_labels, valid_target_adaptation, 0.1, True),
        ]
        for probabilities, labels, target_adaptation, alpha, histogram_bins in invalid_calls:
            with self.subTest(
                probabilities=probabilities,
                labels=labels,
                target_adaptation=target_adaptation,
                alpha=alpha,
                histogram_bins=histogram_bins,
            ):
                with self.assertRaises(ValueError):
                    calibrate_transport_weighted_aps(
                        probabilities,
                        labels,
                        target_adaptation,
                        alpha=alpha,
                        histogram_bins=histogram_bins,
                    )


if __name__ == "__main__":
    unittest.main()
