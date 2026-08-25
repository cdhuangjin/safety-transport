import unittest

from shift_cp.target_calibration import (
    calibrate_target_split_aps,
    select_target_calibration,
    select_stratified_target_calibration,
)


class TargetCalibrationTest(unittest.TestCase):
    def test_selection_is_deterministic_prefix_and_aligned(self):
        probabilities = [[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.4, 0.6]]
        labels = [0, 1, 0, 1]
        selected, selected_labels, remainder, remainder_labels = select_target_calibration(
            probabilities, labels, 0.5
        )
        self.assertEqual(selected, probabilities[:2])
        self.assertEqual(selected_labels, labels[:2])
        self.assertEqual(remainder, probabilities[2:])
        self.assertEqual(remainder_labels, labels[2:])

    def test_fraction_and_alignment_are_validated(self):
        with self.assertRaises(ValueError):
            select_target_calibration([[1.0, 0.0]], [0], 0.0)
        with self.assertRaises(ValueError):
            select_target_calibration([[1.0, 0.0]], [0], 1.0)
        with self.assertRaises(ValueError):
            select_target_calibration([[1.0, 0.0]], [], 0.5)

    def test_target_threshold_uses_target_labels(self):
        probabilities = [[0.9, 0.1], [0.6, 0.4], [0.55, 0.45]]
        labels = [0, 1, 1]
        threshold = calibrate_target_split_aps(probabilities, labels, 0.1)
        self.assertGreaterEqual(threshold, 0.9)
        self.assertLessEqual(threshold, 1.0)

    def test_seeded_selection_is_reproducible_but_not_fixed_prefix(self):
        probabilities = [[float(index), 1.0] for index in range(10)]
        labels = list(range(10))
        first = select_target_calibration(probabilities, labels, 0.3, seed=7)
        second = select_target_calibration(probabilities, labels, 0.3, seed=7)
        other = select_target_calibration(probabilities, labels, 0.3, seed=8)
        self.assertEqual(first, second)
        self.assertNotEqual(first[1], labels[:3])
        self.assertNotEqual(first, other)

    def test_stratified_selection_covers_proxy_bins(self):
        probabilities = [[0.95, 0.05], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]] * 5
        labels = [0, 0, 0, 0] * 5
        selected, selected_labels, remainder, remainder_labels = select_stratified_target_calibration(
            probabilities, labels, 0.4, bins=2, seed=3
        )
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(selected_labels), len(selected))
        self.assertEqual(len(remainder) + len(selected), len(probabilities))
        self.assertEqual(len(remainder_labels), len(remainder))

    def test_target_threshold_is_clipped_to_probability_domain(self):
        threshold = calibrate_target_split_aps([[0.6, 0.5]], [1], 0.1)
        self.assertLessEqual(threshold, 1.0)
