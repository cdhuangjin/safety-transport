import unittest

from shift_cp.event_risk_control import (
    calibrate_event_threshold,
    calibrate_event_threshold_details,
    choose_event_budget,
    coverage_gap_event,
    fit_feature_scaler,
    prefix_upper_risk,
    risk_score,
)


class EventRiskControlTest(unittest.TestCase):
    def test_event_boundary_and_prefix_risk(self):
        self.assertEqual(coverage_gap_event(0.95, 0.90, 0.05), 0)
        self.assertEqual(coverage_gap_event(0.95, 0.899, 0.05), 1)
        self.assertAlmostEqual(prefix_upper_risk(0, 19), 0.05)
        self.assertGreater(prefix_upper_risk(1, 19), 0.05)

    def test_threshold_selects_largest_safe_prefix_and_smallest_k(self):
        threshold = calibrate_event_threshold([0.1] * 20, [0] * 20, delta=0.05)
        self.assertEqual(threshold, 0.1)
        self.assertEqual(choose_event_budget({5: (0.1, 0.1), 6: (0.2, 0.2)}, delta=0.05), 5)
        self.assertIsNone(choose_event_budget({5: (0.1, 0.06), 6: (0.2, 0.07)}, delta=0.05))

    def test_determinism_and_invalid_inputs(self):
        scores = [0.1, 0.2, 0.3, 0.4]
        events = [0, 0, 1, 1]
        self.assertEqual(
            calibrate_event_threshold(scores, events, delta=0.5),
            calibrate_event_threshold(scores, events, delta=0.5),
        )
        with self.assertRaises(ValueError):
            calibrate_event_threshold([], [], delta=0.05)
        with self.assertRaises(ValueError):
            calibrate_event_threshold([0.1], [0, 1], delta=0.05)
        with self.assertRaises(ValueError):
            calibrate_event_threshold([0.1], [0], delta=0.0)
        with self.assertRaises(ValueError):
            choose_event_budget({5: (0.1, 0.05)}, delta=-0.1)

    def test_fixed_feature_scaler_and_k_penalty(self):
        rows = [[float(index) for index in range(11)], [float(index) + 1 for index in range(11)]]
        scaler = fit_feature_scaler(rows)
        self.assertEqual(scaler["feature_version"], "event-risk-v1")
        self.assertEqual(len(scaler["means"]), 11)
        low_k = risk_score(rows[0], scaler, k=5, base_set_size_mean=7.0)
        high_k = risk_score(rows[0], scaler, k=7, base_set_size_mean=7.0)
        self.assertGreater(low_k, high_k)
        self.assertEqual(risk_score(rows[0], scaler, k=5, base_set_size_mean=7.0), low_k)

    def test_threshold_details_record_calibrated_risk(self):
        details = calibrate_event_threshold_details([0.1] * 20, [0] * 20, delta=0.05)
        self.assertEqual(details["threshold"], 0.1)
        self.assertLessEqual(details["upper_risk"], 0.05)
        self.assertEqual(details["prefix_size"], 20)
