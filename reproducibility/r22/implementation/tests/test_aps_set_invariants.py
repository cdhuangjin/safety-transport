import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from shift_cp.conformal import aps_prediction_set, aps_nonconformity
from shift_cp.methods import prediction_set
from shift_cp.transport_runtime import _bounded_set


class APSSetInvariantTests(unittest.TestCase):
    def test_legacy_prefix_rule_reproduces_counterexample(self):
        probabilities = [0.6, 0.3, 0.1]
        global_q = 0.7
        safety_q = 0.8

        cumulative = 0.0
        legacy_global = []
        for class_id, probability in sorted(
            enumerate(probabilities), key=lambda item: (-item[1], item[0])
        ):
            legacy_global.append(class_id)
            cumulative += probability
            if cumulative >= global_q:
                break
        direct_safety = {
            class_id
            for class_id in range(len(probabilities))
            if aps_nonconformity(probabilities, class_id) <= safety_q
        }

        self.assertEqual(legacy_global, [0, 1])
        self.assertEqual(direct_safety, {0})
        self.assertFalse(set(legacy_global).issubset(direct_safety))

    def test_global_and_safety_use_identical_score_threshold_semantics(self):
        probabilities = [0.6, 0.3, 0.1]
        global_q = 0.7
        safety_q = 0.8

        global_set = set(prediction_set(probabilities, global_q))
        safety_set = set(_bounded_set(probabilities, safety_q, max_set_size=3))

        self.assertTrue(global_set.issubset(safety_set))
        self.assertEqual(global_set, {0})
        self.assertEqual(safety_set, {0})
        self.assertEqual(
            global_set,
            {i for i in range(len(probabilities)) if aps_nonconformity(probabilities, i) <= global_q},
        )
        self.assertEqual(
            safety_set,
            {i for i in range(len(probabilities)) if aps_nonconformity(probabilities, i) <= safety_q},
        )

    def test_pointwise_containment_for_ordered_thresholds(self):
        rows = [
            [0.6, 0.3, 0.1],
            [0.51, 0.29, 0.20],
            [0.4, 0.35, 0.25],
            [0.8, 0.15, 0.05],
        ]
        for row in rows:
            for global_q, safety_q in ((0.55, 0.6), (0.7, 0.9), (0.95, 1.0)):
                with self.subTest(row=row, global_q=global_q, safety_q=safety_q):
                    global_set = set(prediction_set(row, global_q))
                    safety_set = set(_bounded_set(row, safety_q, max_set_size=3))
                    self.assertTrue(global_set.issubset(safety_set))

    def test_fixed_bins_preserve_empirical_coverage_order(self):
        probabilities = [
            [0.6, 0.3, 0.1],
            [0.8, 0.15, 0.05],
            [0.5, 0.3, 0.2],
            [0.7, 0.2, 0.1],
        ]
        labels = [1, 0, 2, 1]
        fixed_bins = [0, 0, 1, 1]
        global_q = 0.7
        safety_q_by_bin = [0.9, 1.0]

        for bin_id in sorted(set(fixed_bins)):
            positions = [i for i, assigned in enumerate(fixed_bins) if assigned == bin_id]
            global_hits = sum(
                labels[i] in prediction_set(probabilities[i], global_q)
                for i in positions
            )
            safety_hits = sum(
                labels[i] in _bounded_set(probabilities[i], safety_q_by_bin[bin_id], max_set_size=3)
                for i in positions
            )
            self.assertGreaterEqual(safety_hits / len(positions), global_hits / len(positions))

    def test_scalar_global_builder_matches_candidate_score_definition(self):
        row = [0.52, 0.28, 0.20]
        threshold = 0.8
        expected = [
            i for i in range(len(row)) if aps_nonconformity(row, i) <= threshold
        ]
        actual = [i for i, included in enumerate(aps_prediction_set(row, threshold)) if included]
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
