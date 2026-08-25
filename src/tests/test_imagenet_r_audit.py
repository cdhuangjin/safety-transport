import unittest

from evaluate_safe_target_imagenet_r import build_per_sample_records


class ImageNetRAuditTest(unittest.TestCase):
    def test_records_are_aligned_and_include_service_fields(self):
        probabilities = [[0.8, 0.2], [0.4, 0.6]]
        labels = [0, 1]
        prediction = {
            "prediction_sets": [[0], []],
            "abstained": [False, True],
            "selected_budgets": [1, 2],
            "service_states": ["serve", "abstain"],
        }
        records = build_per_sample_records(probabilities, labels, prediction)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["covered"], True)
        self.assertEqual(records[0]["service_state"], "serve")
        self.assertEqual(records[1]["abstained"], True)
        self.assertEqual(records[1]["set_size"], 0)

