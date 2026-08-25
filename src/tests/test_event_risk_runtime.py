import unittest

from shift_cp.event_risk_runtime import (
    fit_event_policy,
    make_condition_records,
    predict_event_policy,
)


def _records(include_labels=True):
    records = []
    for index in range(4):
        records.extend(make_condition_records(
            [[0.8, 0.2], [0.7, 0.3]], [0, 0] if include_labels else None,
            [[0.9, 0.1], [0.8, 0.2]], [[0], [0]],
            [[0], [0]], {5: [[0], [0]], 6: [[0, 1], [0, 1]]},
            batch_size=2, batch_prefix=f"b{index}", include_labels=include_labels,
        ))
    return records


class EventRiskRuntimeTest(unittest.TestCase):
    def test_target_records_do_not_contain_labels(self):
        target = _records(include_labels=False)[0]
        self.assertNotIn("labels", target)
        with self.assertRaises(ValueError):
            fit_event_policy(_records(include_labels=False), ["b0-000"], ["b1-000"], [5, 6], .95, .05, .05)

    def test_fit_and_predict_are_label_isolated(self):
        records = _records(include_labels=True)
        policy = fit_event_policy(
            records, ["b0-000", "b1-000"], ["b2-000", "b3-000"], [5, 6], .95, .05, .05
        )
        target = _records(include_labels=False)[0]
        decision = predict_event_policy(policy, target)
        self.assertIn("selected_budget", decision)
        self.assertIn("scores", decision)
        self.assertEqual(set(decision["scores"]), {5, 6})
        self.assertIn("feature_version", policy)
