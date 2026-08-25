import unittest

from shift_cp.transport_runtime import transported_prediction_sets


class TransportRuntimeTest(unittest.TestCase):
    def test_target_labels_are_not_required_and_sets_are_budgeted(self):
        calibration_probabilities = [[0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.9, 0.1]]
        calibration_labels = [0, 0, 1, 0]
        target_probabilities = [[0.55, 0.45], [0.6, 0.4]]
        result = transported_prediction_sets(
            calibration_probabilities, calibration_labels, target_probabilities,
            alpha=0.1, max_set_size=1, bins=4,
        )
        self.assertEqual(len(result["prediction_sets"]), 2)
        self.assertTrue(all(len(values) <= 1 for values in result["prediction_sets"]))
        self.assertIn("transport_distance", result)

    def test_alignment_and_alpha_are_validated(self):
        with self.assertRaises(ValueError):
            transported_prediction_sets([[0.8, 0.2]], [], [[0.6, 0.4]], 0.1, 1)
        with self.assertRaises(ValueError):
            transported_prediction_sets([[0.8, 0.2]], [0], [[0.6, 0.4]], 0.0, 1)

