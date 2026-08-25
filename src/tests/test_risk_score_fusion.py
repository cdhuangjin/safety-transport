import unittest

from shift_cp.risk_score_fusion import consistency_risk_scores, fused_risk_scores, risk_bins


class ConsistencyRiskTests(unittest.TestCase):
    def test_identical_views_have_no_instability(self):
        probabilities = [[0.9, 0.1], [0.5, 0.5]]
        scores = consistency_risk_scores(probabilities, probabilities)
        base = fused_risk_scores(probabilities)
        self.assertEqual(scores, [0.65 * value for value in base])

    def test_disagreement_increases_risk(self):
        probabilities = [[0.95, 0.05]]
        stable = consistency_risk_scores(probabilities, [[0.95, 0.05]])[0]
        unstable = consistency_risk_scores(probabilities, [[0.05, 0.95]])[0]
        self.assertGreater(unstable, stable)


def test_fused_scores_are_bounded_and_deterministic():
    probabilities = [[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]]
    first = fused_risk_scores(probabilities, [1, 2, 3])
    assert first == fused_risk_scores(probabilities, [1, 2, 3])
    assert len(first) == 3
    assert all(0.0 <= value <= 1.0 for value in first)


def test_risk_bins_return_ids_and_boundaries():
    ids, boundaries = risk_bins([0.1, 0.2, 0.3, 0.4], bins=2)
    assert len(ids) == 4
    assert len(boundaries) == 1
    assert set(ids) <= {0, 1}
