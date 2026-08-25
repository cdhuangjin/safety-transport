import unittest
from unittest.mock import patch

from shift_cp.risk_adaptive_budget import (
    _candidate_stats,
    evaluate_safe_target_metrics,
    fit_joint_risk_budget,
    fit_risk_adaptive_budget,
    predict_adaptive_sets,
    predict_joint_adaptive_sets,
    predict_safe_target_sets,
)
from shift_cp.mondrian_risk import evaluate_mondrian_risk_policy, fit_mondrian_risk_policy
from shift_cp.shift_stratified_transport import (
    evaluate_shift_stratified_transport_policy,
    fit_shift_stratified_transport_policy,
)
from shift_cp.lp_robust_conformal import (
    evaluate_lp_robust_aps_policy,
    fit_lp_robust_aps_policy,
)


class RiskAdaptiveBudgetTest(unittest.TestCase):
    def test_candidate_stats_matches_top_ranked_set(self):
        hit, size = _candidate_stats([0.6, 0.3, 0.1], 1, 0.95, 2)
        self.assertEqual(hit, 1)
        self.assertEqual(size, 2.0)

    def test_policy_selects_smallest_budget_under_upper_risk(self):
        probabilities = [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.5, 0.4, 0.1]]
        labels = [0, 0, 1, 1]
        policy = fit_risk_adaptive_budget(probabilities, labels, [1, 2, 3], 0.1, 0.05, bins=2)
        self.assertEqual(policy["budgets"], [1, 2, 3])
        self.assertIn("bin_policies", policy)
        self.assertTrue(all(value in [1, 2, 3] for value in policy["bin_policies"]))

    def test_prediction_uses_row_specific_budget_and_respects_cap(self):
        calibration = [[0.8, 0.1, 0.1], [0.6, 0.3, 0.1], [0.5, 0.4, 0.1]]
        labels = [0, 1, 1]
        policy = fit_risk_adaptive_budget(calibration, labels, [1, 2, 3], 0.1, 0.5, bins=2)
        target = [[0.8, 0.1, 0.1], [0.4, 0.35, 0.25]]
        result = predict_adaptive_sets(calibration, labels, target, policy)
        self.assertEqual(len(result["prediction_sets"]), 2)
        self.assertEqual(len(result["selected_budgets"]), 2)
        self.assertTrue(all(len(row) <= 3 for row in result["prediction_sets"]))

    def test_large_target_calibration_can_select_smaller_budget(self):
        probabilities = [[0.9, 0.05, 0.05]] * 1000
        labels = [0] * 1000
        policy = fit_risk_adaptive_budget(probabilities, labels, [1, 2, 3], 0.1, 0.05, bins=2)
        self.assertLess(min(policy["bin_policies"]), 3)

    def test_global_local_borrowing_is_recorded(self):
        probabilities = [[0.9, 0.05, 0.05]] * 40 + [[0.6, 0.3, 0.1]] * 40
        labels = [0] * 80
        policy = fit_risk_adaptive_budget(
            probabilities, labels, [1, 2, 3], 0.1, 0.05,
            bins=2, borrowing=0.5,
        )
        self.assertEqual(policy["borrowing"], 0.5)
        self.assertTrue(all(value in [1, 2, 3] for value in policy["bin_policies"]))

    def test_risk_adaptive_allocation_is_recorded(self):
        probabilities = [[0.9, 0.05, 0.05]] * 40 + [[0.6, 0.3, 0.1]] * 40
        labels = [0] * 80
        policy = fit_risk_adaptive_budget(
            probabilities, labels, [1, 2, 3], 0.1, 0.05,
            bins=2, allocation="risk_adaptive",
        )
        self.assertEqual(policy["allocation"], "risk_adaptive")

    def test_joint_policy_records_threshold_and_budget_per_bin(self):
        probabilities = [[0.9, 0.05, 0.05]] * 80 + [[0.55, 0.4, 0.05]] * 80
        labels = [0] * 160
        policy = fit_joint_risk_budget(
            probabilities, labels, [1, 2, 3], 0.1, 0.05, bins=2,
        )
        self.assertEqual(len(policy["thresholds"]), 3)
        self.assertEqual(len(policy["bin_policies"]), 2)
        self.assertTrue(all("threshold" in item and "budget" in item for item in policy["bin_policies"]))

    def test_joint_policy_supports_global_local_risk_borrowing(self):
        probabilities = [[0.9, 0.05, 0.05]] * 80 + [[0.55, 0.4, 0.05]] * 80
        labels = [0] * 160
        policy = fit_joint_risk_budget(
            probabilities, labels, [1, 2, 3], 0.1, 0.05, bins=2,
            borrowing=0.5,
        )
        self.assertEqual(policy["borrowing"], 0.5)
        self.assertEqual(len(policy["bin_policies"]), 2)
        self.assertTrue(all("upper_error" in item for item in policy["bin_policies"]))

    def test_joint_prediction_uses_pair_per_target_row(self):
        probabilities = [[0.9, 0.05, 0.05]] * 40 + [[0.55, 0.4, 0.05]] * 40
        labels = [0] * 80
        policy = fit_joint_risk_budget(probabilities, labels, [1, 2, 3], 0.1, 0.5, bins=2)
        result = predict_joint_adaptive_sets(probabilities[:5], policy)
        self.assertEqual(len(result["prediction_sets"]), 5)
        self.assertEqual(len(result["selected_thresholds"]), 5)
        self.assertTrue(all(len(row) <= 3 for row in result["prediction_sets"]))

    def test_joint_no_feasible_bin_falls_back_to_conservative_pair(self):
        probabilities = [[0.55, 0.4, 0.05]] * 80
        labels = [2] * 80
        policy = fit_joint_risk_budget(probabilities, labels, [1, 2, 3], 0.1, 0.01, bins=2)
        self.assertTrue(all(item["threshold_index"] == 2 for item in policy["bin_policies"]))
        self.assertTrue(all(item["budget"] == 3 for item in policy["bin_policies"]))

    def test_safe_target_rejects_infeasible_bins(self):
        probabilities = [[0.55, 0.4, 0.05]] * 80
        labels = [2] * 80
        policy = fit_joint_risk_budget(probabilities, labels, [1, 2, 3], 0.1, 0.01, bins=2)
        result = predict_safe_target_sets(probabilities[:5], policy)
        self.assertTrue(all(result["abstained"]))
        self.assertTrue(all(row == [] for row in result["prediction_sets"]))

    def test_safe_target_uses_policy_proxy_mode_for_bin_assignment(self):
        policy = {
            "proxy_mode": "fused",
            "proxy_seed": 5,
            "proxy_low": 0.0,
            "proxy_high": 1.0,
            "bins": 2,
            "budgets": [1, 2],
            "bin_policies": [
                {"feasible": True, "budget": 1, "threshold": 0.9},
                {"feasible": True, "budget": 2, "threshold": 0.9},
            ],
        }
        with patch("shift_cp.risk_adaptive_budget._risk_proxy", return_value=[0.9]), patch(
            "shift_cp.risk_adaptive_budget.unlabeled_score_proxy", return_value=[0.1]
        ):
            result = predict_safe_target_sets([[0.6, 0.4]], policy)
        self.assertEqual(result["selected_budgets"], [2])

    def test_joint_policy_accepts_fine_threshold_grid(self):
        probabilities = [[0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.55, 0.45]]
        labels = [0, 0, 1, 1]
        policy = fit_joint_risk_budget(
            probabilities, labels, [1, 2], 0.1, 0.5, bins=1,
            threshold_multipliers=(1.5, 1.25, 1.0, 0.75, 0.5, 0.25),
        )
        self.assertEqual(len(policy["threshold_multipliers"]), 6)

    def test_quantile_binning_records_edges_and_predicts(self):
        probabilities = [[0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.55, 0.45],
                         [0.5, 0.5], [0.45, 0.55], [0.4, 0.6], [0.3, 0.7]]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        policy = fit_joint_risk_budget(
            probabilities, labels, [1, 2], 0.1, 0.5, bins=2,
            threshold_multipliers=(1.0,), binning="quantile",
        )
        self.assertEqual(policy["binning"], "quantile")
        self.assertEqual(len(policy["proxy_edges"]), 3)
        result = predict_safe_target_sets(probabilities, policy)
        self.assertEqual(len(result["selected_budgets"]), len(probabilities))

    def test_joint_policy_accepts_unlabeled_transport_adaptation_pool(self):
        probabilities = [[0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.55, 0.45],
                         [0.5, 0.5], [0.45, 0.55], [0.4, 0.6], [0.3, 0.7]]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        policy = fit_joint_risk_budget(
            probabilities, labels, [1, 2], 0.1, 0.5, bins=1,
            threshold_multipliers=(1.0,),
            transport_target_probabilities=[[0.51, 0.49], [0.52, 0.48]],
        )
        self.assertEqual(policy["transport_adaptation_n"], 2)
        self.assertEqual(len(policy["transport_diagnostics"]), 1)

    def test_safe_target_metrics_reports_auditable_risk_bins(self):
        probabilities = [[0.9, 0.1]] * 40 + [[0.6, 0.4]] * 40
        labels = [0] * 80
        policy = fit_joint_risk_budget(
            probabilities, labels, [1, 2], 0.1, 0.05, bins=2,
            threshold_multipliers=(1.0,),
        )
        result = evaluate_safe_target_metrics(probabilities, labels, policy)
        self.assertEqual(len(result["risk_bin_metrics"]), 2)
        self.assertEqual(sum(item["count"] for item in result["risk_bin_metrics"]), 80)
        self.assertTrue(all("upper_error" in item for item in result["risk_bin_metrics"]))

    def test_mondrian_risk_hybrid_is_deterministic_and_auditable(self):
        probabilities = [[0.8, 0.15, 0.05]] * 40 + [[0.55, 0.4, 0.05]] * 40
        labels = [0] * 80
        policy = fit_mondrian_risk_policy(
            probabilities, labels, [1, 2, 3], 0.1, 0.5,
            bins=2, proxy_mode="fused", proxy_seed=5,
        )
        result = evaluate_mondrian_risk_policy(probabilities, labels, policy)
        self.assertEqual(len(result["risk_bin_metrics"]), 2)
        self.assertEqual(sum(item["count"] for item in result["risk_bin_metrics"]), 80)
        self.assertEqual(result["budgets"], [item["budget"] for item in policy["bin_policies"]])

    def test_shift_stratified_transport_is_conservative_and_auditable(self):
        probabilities = [[0.8, 0.15, 0.05]] * 30 + [[0.55, 0.4, 0.05]] * 30
        labels = [0] * 30 + [1] * 30
        adaptation = [[0.7, 0.2, 0.1]] * 20 + [[0.5, 0.45, 0.05]] * 20
        policy = fit_shift_stratified_transport_policy(
            probabilities, labels, adaptation, 0.1, bins=2, distance_guard=0.2
        )
        self.assertEqual(policy["transport_adaptation_n"], 40)
        self.assertEqual(len(policy["thresholds"]), 2)
        self.assertTrue(all(value >= policy["class_threshold"] for value in policy["thresholds"]))
        result = evaluate_shift_stratified_transport_policy(probabilities, labels, policy, 3)
        self.assertEqual(sum(item["count"] for item in result["risk_bin_metrics"]), 60)

    def test_shift_stratified_transport_guard_falls_back_globally(self):
        probabilities = [[0.8, 0.15, 0.05]] * 20 + [[0.55, 0.4, 0.05]] * 20
        labels = [0] * 20 + [1] * 20
        adaptation = [[0.01, 0.01, 0.98]] * 20
        policy = fit_shift_stratified_transport_policy(
            probabilities, labels, adaptation, 0.1, bins=2, distance_guard=1e-9
        )
        self.assertTrue(policy["fallback_global"])
        self.assertEqual(policy["thresholds"], [policy["class_threshold"]] * policy["bins"])

    def test_lp_robust_policy_records_unlabeled_shift_terms(self):
        probabilities = [[0.8, 0.15, 0.05]] * 30 + [[0.55, 0.4, 0.05]] * 30
        labels = [0] * 30 + [1] * 30
        adaptation = [[0.7, 0.2, 0.1]] * 20
        policy = fit_lp_robust_aps_policy(probabilities, labels, adaptation, 0.1)
        self.assertEqual(policy["transport_adaptation_n"], 20)
        self.assertGreaterEqual(policy["robust_alpha"], 1.0 / 61.0)
        self.assertGreaterEqual(policy["threshold"], 0.0)
        metrics = evaluate_lp_robust_aps_policy(probabilities, labels, policy, 3)
        self.assertIn("coverage", metrics)
