import unittest

from shift_cp.coverage_gap_pipeline import (
    build_gap_examples,
    fit_coverage_gap_models,
    predict_budget,
    split_gap_examples,
)


class CoverageGapPipelineTest(unittest.TestCase):
    def test_gap_labels_and_roles_are_respected(self):
        records = [
            {
                "batch_id": "a",
                "probabilities": [[0.8, 0.2], [0.7, 0.3]],
                "calibration_probabilities": [[0.9, 0.1], [0.8, 0.2]],
                "base_sets": [[0], [0]],
                "calibration_sets": [[0], [0]],
                "labels": [0, 1],
                "prediction_sets_by_k": {5: [[0], [0, 1]]},
            },
            {
                "batch_id": "b",
                "probabilities": [[0.8, 0.2], [0.7, 0.3]],
                "calibration_probabilities": [[0.9, 0.1], [0.8, 0.2]],
                "base_sets": [[0], [0]],
                "calibration_sets": [[0], [0]],
                "labels": [0, 0],
                "prediction_sets_by_k": {5: [[0], [0]]},
            },
        ]
        examples = build_gap_examples(records, k=5, nominal_coverage=0.95)
        self.assertEqual(len(examples), 2)
        self.assertAlmostEqual(examples[0]["coverage_gap"], -0.05)
        fit, calibration = split_gap_examples(examples, {"fit_batches": ["a"], "calibration_batches": ["b"]})
        self.assertEqual([row["batch_id"] for row in fit], ["a"])
        self.assertEqual([row["batch_id"] for row in calibration], ["b"])

    def test_gap_label_preserves_signed_coverage_excess(self):
        record = {
            "batch_id": "excess",
            "probabilities": [[0.8, 0.2], [0.7, 0.3]],
            "calibration_probabilities": [[0.9, 0.1], [0.8, 0.2]],
            "base_sets": [[0], [0]], "calibration_sets": [[0], [0]],
            "labels": [0, 0],
            "prediction_sets_by_k": {5: [[0], [0]]},
        }
        examples = build_gap_examples([record], k=5, nominal_coverage=0.95)
        self.assertAlmostEqual(examples[0]["coverage_gap"], -0.05)

    def test_fit_and_select_uses_smallest_budget_under_upper_risk(self):
        records = []
        for batch_id in range(6):
            records.append({
                "batch_id": batch_id,
                "probabilities": [[0.8, 0.2], [0.7, 0.3]],
                "calibration_probabilities": [[0.9, 0.1], [0.8, 0.2]],
                "base_sets": [[0], [0]], "calibration_sets": [[0], [0]],
                "labels": [0, 0],
                "prediction_sets_by_k": {5: [[0], [0]], 6: [[0, 1], [0, 1]]},
            })
        roles = {"fit_batches": [0, 1, 2], "calibration_batches": [3, 4, 5]}
        models = fit_coverage_gap_models(records, roles, [5, 6], 0.95, alpha=0.1, seed=5)
        selected, upper = predict_budget(models, records[0], risk_budget=0.05)
        self.assertIn(selected, (5, 6, None))
        self.assertEqual(set(upper), {5, 6})
