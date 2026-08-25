import unittest

from shift_cp.data import make_split_indices


class SplitTest(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_complete(self):
        first = make_split_indices(10, (0.6, 0.1, 0.1, 0.2), seed=17)
        second = make_split_indices(10, (0.6, 0.1, 0.1, 0.2), seed=17)

        self.assertEqual(first, second)
        self.assertEqual(set().union(*first.values()), set(range(10)))
        self.assertEqual(sum(len(values) for values in first.values()), 10)
        self.assertEqual(
            sum(len(set(first[a]).intersection(first[b])) for a in first for b in first if a < b),
            0,
        )

    def test_split_rejects_invalid_proportions(self):
        with self.assertRaises(ValueError):
            make_split_indices(10, (0.5, 0.2, 0.2, 0.2), seed=17)
