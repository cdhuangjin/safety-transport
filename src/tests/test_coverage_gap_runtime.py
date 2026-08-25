import unittest

from shift_cp.coverage_gap_runtime import make_condition_records


class CoverageGapRuntimeTest(unittest.TestCase):
    def test_condition_records_are_batch_aligned_and_have_budget_sets(self):
        probabilities = [[0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.9, 0.1]]
        records = make_condition_records(
            probabilities, [0, 1, 0, 1], [[0.9, 0.1], [0.8, 0.2]],
            [[0], [0]], 0.95, [5, 6], batch_size=2, batch_prefix="fog-1",
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["batch_id"], "fog-1-000")
        self.assertEqual(len(records[0]["prediction_sets_by_k"][5]), 2)
        self.assertEqual(len(records[1]["labels"]), 2)

