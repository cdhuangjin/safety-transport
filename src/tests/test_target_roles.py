import unittest

from shift_cp.target_calibration import select_target_roles


class TargetRolesTest(unittest.TestCase):
    def test_roles_are_disjoint_complete_and_reproducible(self):
        first = select_target_roles(
            100, target_fraction=0.5,
            role_fractions=(0.2, 0.2, 0.6), seed=5,
        )
        second = select_target_roles(
            100, target_fraction=0.5,
            role_fractions=(0.2, 0.2, 0.6), seed=5,
        )
        self.assertEqual(first, second)
        names = ("temperature", "aps", "policy", "evaluation")
        groups = [set(first[name]) for name in names]
        self.assertEqual(sum(map(len, groups)), 100)
        self.assertEqual(set().union(*groups), set(range(100)))
        for i, group in enumerate(groups):
            for other in groups[i + 1:]:
                self.assertTrue(group.isdisjoint(other))

    def test_role_fractions_must_leave_an_evaluation_split(self):
        with self.assertRaises(ValueError):
            select_target_roles(20, target_fraction=0.5, role_fractions=(0.5, 0.5, 0.5))

