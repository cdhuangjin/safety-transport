import unittest

from shift_cp.shift_stratified_transport import _merge_sparse_edges


class SparseBinMergeTests(unittest.TestCase):
    def test_sparse_target_bins_are_merged(self):
        source = [0.1, 0.2, 0.3, 0.4]
        target = [0.1, 0.1, 0.4, 0.4]
        edges = _merge_sparse_edges(source, target, [0.1, 0.2, 0.3, 0.4], 2)
        self.assertLessEqual(len(edges) - 1, 2)

    def test_zero_threshold_preserves_edges(self):
        edges = [0.0, 0.5, 1.0]
        self.assertEqual(_merge_sparse_edges([0.1], [0.2], edges, 0), edges)
