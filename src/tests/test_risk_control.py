import unittest

from shift_cp.risk_control import choose_budget_from_gap, decide_risk_budgeted_set


class RiskControlTest(unittest.TestCase):
    def test_choose_budget_returns_smallest_budget_under_risk_limit(self):
        selected = choose_budget_from_gap({5: 0.12, 6: 0.04, 7: 0.01}, risk_budget=0.05, allowed_budgets=[5, 6, 7])

        self.assertEqual(selected, 6)

    def test_choose_budget_returns_none_when_all_budgets_exceed_risk_limit(self):
        selected = choose_budget_from_gap({5: 0.12, 6: 0.08, 7: 0.06}, risk_budget=0.05, allowed_budgets=[5, 6, 7])

        self.assertIsNone(selected)

    def test_low_risk_returns_base_set_without_abstention(self):
        decision = decide_risk_budgeted_set([0, 2], [0, 1, 2], drift_score=0.01, tau=0.05, max_set_size=2)

        self.assertEqual(decision.prediction_set, [0, 2])
        self.assertFalse(decision.abstained)
        self.assertFalse(decision.triggered)

    def test_triggered_set_over_budget_abstains(self):
        decision = decide_risk_budgeted_set([0, 2], [0, 1, 2], drift_score=0.2, tau=0.05, max_set_size=2)

        self.assertEqual(decision.prediction_set, [])
        self.assertTrue(decision.abstained)
        self.assertTrue(decision.triggered)

    def test_triggered_set_within_budget_returns_expanded_set(self):
        decision = decide_risk_budgeted_set([0], [0, 1], drift_score=0.2, tau=0.05, max_set_size=2)

        self.assertEqual(decision.prediction_set, [0, 1])
        self.assertFalse(decision.abstained)
        self.assertTrue(decision.triggered)
