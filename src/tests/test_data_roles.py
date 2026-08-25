import unittest

from shift_cp.data_roles import make_development_batch_roles


class DevelopmentBatchRolesTest(unittest.TestCase):
    def test_roles_are_deterministic_disjoint_and_complete(self):
        roles = make_development_batch_roles(list(range(10)), seed=17, calibration_fraction=0.4)
        again = make_development_batch_roles(list(range(10)), seed=17, calibration_fraction=0.4)
        self.assertEqual(roles, again)
        self.assertEqual(set(roles["fit_batches"]) & set(roles["calibration_batches"]), set())
        self.assertEqual(set(roles["fit_batches"]) | set(roles["calibration_batches"]), set(range(10)))

    def test_invalid_fraction_and_small_roles_are_rejected(self):
        with self.assertRaises(ValueError):
            make_development_batch_roles([1, 2, 3], seed=5, calibration_fraction=0.0)
        with self.assertRaises(ValueError):
            make_development_batch_roles([1], seed=5, calibration_fraction=0.5)
