import inspect

import pytest

from shift_cp.ot_reweighted_conformal import (
    candidate_nonconformity_scores,
    fit_ot_reweighted_conformal,
    probability_threshold_prediction_set,
    target_min_max_scores,
)


def test_candidate_nonconformity_scores_are_one_minus_probabilities():
    assert candidate_nonconformity_scores([[0.7, 0.2, 0.1]])[0] == pytest.approx([0.3, 0.8, 0.9])


def test_target_min_max_scores_accepts_probabilities_only():
    lower, upper = target_min_max_scores([[0.7, 0.2, 0.1], [0.4, 0.4, 0.2]])
    assert lower == pytest.approx([0.3, 0.6])
    assert upper == pytest.approx([0.9, 0.8])


def test_fitter_is_label_free_for_target_adaptation_data():
    assert "target_labels" not in inspect.signature(fit_ot_reweighted_conformal).parameters


def test_fit_returns_simplex_weights_and_a_probability_threshold():
    result = fit_ot_reweighted_conformal(
        source_probabilities=[[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]],
        source_labels=[0, 0, 1, 1],
        target_probabilities=[[0.55, 0.45], [0.52, 0.48]],
        alpha=0.1,
        steps=10,
        learning_rate=0.05,
    )
    assert sum(result["weights"]) == pytest.approx(1.0)
    assert min(result["weights"]) >= 0.0
    assert 0.0 <= result["score_threshold"] <= 1.0
    assert result["probability_threshold"] == pytest.approx(1.0 - result["score_threshold"])
    assert result["auxiliary_mode"] == "min_max"
    assert result["score"] == "one_minus_probability"


def test_fit_is_deterministic_for_fixed_inputs():
    kwargs = {
        "source_probabilities": [[0.9, 0.1], [0.1, 0.9]],
        "source_labels": [0, 1],
        "target_probabilities": [[0.6, 0.4]],
        "alpha": 0.1,
        "steps": 5,
    }
    assert fit_ot_reweighted_conformal(**kwargs) == fit_ot_reweighted_conformal(**kwargs)


def test_probability_threshold_prediction_set_keeps_all_tied_classes():
    assert probability_threshold_prediction_set([0.4, 0.3, 0.3], 0.3) == [0, 1, 2]
