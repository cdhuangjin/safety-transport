import pytest

from coverage_gap_summary import summarize_gaps


def test_summarize_gaps_uses_marginal_minus_worst_bin():
    rows = [
        {"dataset": "D", "corruption": "a", "method": "safety", "coverage": 0.95, "worst_risk_bin_coverage": 0.85, "mean_set_size": 3.0},
        {"dataset": "D", "corruption": "b", "method": "safety", "coverage": 0.90, "worst_risk_bin_coverage": 0.80, "mean_set_size": 5.0},
    ]
    summary = summarize_gaps(rows)
    value = summary["D"]["safety"]
    assert value["count"] == 2
    assert value["mean_coverage_gap"] == pytest.approx(0.10)
    assert value["mean_set_size"] == pytest.approx(4.0)


def test_summarize_gaps_deduplicates_identical_condition_rows():
    row = {"dataset": "D", "corruption": "fog", "severity": 1, "seed": 5, "method": "safety", "coverage": 0.95, "worst_risk_bin_coverage": 0.85, "mean_set_size": 3.0}
    value = summarize_gaps([row, dict(row)])["D"]["safety"]
    assert value["count"] == 1
