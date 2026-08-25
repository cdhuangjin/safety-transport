import unittest

from shift_cp.evaluation import evaluate_prediction_sets, summarize_records


class EvaluationTest(unittest.TestCase):
    def test_evaluate_prediction_sets_returns_primary_metrics(self):
        result = evaluate_prediction_sets(
            prediction_sets=[[0], [0, 1], [1]],
            labels=[0, 1, 0],
            confidences=[0.9, 0.6, 0.2],
            nominal_coverage=2 / 3,
        )
        self.assertAlmostEqual(result["coverage"], 2 / 3)
        self.assertAlmostEqual(result["mean_set_size"], 4 / 3)
        self.assertAlmostEqual(result["coverage_deviation"], 0.0)
        self.assertIn("risk_coverage_auc", result)

    def test_summarize_records_groups_by_method_and_condition(self):
        rows = [
            {"method": "a", "condition": "clean", "coverage": 0.8},
            {"method": "a", "condition": "clean", "coverage": 0.9},
            {"method": "b", "condition": "clean", "coverage": 0.7},
        ]
        result = summarize_records(rows, group_keys=("method", "condition"))
        self.assertEqual(result[0]["n"], 2)
        self.assertAlmostEqual(result[0]["coverage_mean"], 0.85)
        self.assertEqual(result[1]["n"], 1)


if __name__ == "__main__":
    unittest.main()
