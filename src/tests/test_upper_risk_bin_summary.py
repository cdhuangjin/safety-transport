import pytest

from upper_risk_bin_summary import summarize_upper_risk_bins


def test_summarize_upper_risk_bins_uses_largest_recorded_bin_id():
    rows = [
        {
            "dataset": "D", "corruption": "a", "severity": 1, "seed": 5,
            "method": "safety",
            "risk_bin_metrics": [
                {"bin": 0, "count": 5, "coverage": 0.80, "mean_set_size": 2.0},
                {"bin": 2, "count": 4, "coverage": 0.95, "mean_set_size": 5.0},
            ],
        },
        {
            "dataset": "D", "corruption": "b", "severity": 1, "seed": 5,
            "method": "safety",
            "risk_bin_metrics": [
                {"bin": 0, "count": 5, "coverage": 0.70, "mean_set_size": 1.0},
                {"bin": 2, "count": 6, "coverage": 0.85, "mean_set_size": 3.0},
            ],
        },
    ]
    value = summarize_upper_risk_bins(rows)["D"]["safety"]
    assert value["count"] == 2
    assert value["mean_upper_bin_id"] == pytest.approx(2.0)
    assert value["mean_upper_bin_coverage"] == pytest.approx(0.90)
    assert value["mean_upper_bin_set_size"] == pytest.approx(4.0)


def test_summarize_upper_risk_bins_rejects_conflicting_duplicates():
    row = {
        "dataset": "D", "corruption": "a", "severity": 1, "seed": 5,
        "method": "safety",
        "risk_bin_metrics": [{"bin": 0, "count": 5, "coverage": 0.8, "mean_set_size": 2.0}],
    }
    changed = {**row, "risk_bin_metrics": [{"bin": 0, "count": 5, "coverage": 0.7, "mean_set_size": 2.0}]}
    with pytest.raises(ValueError, match="conflicting duplicate"):
        summarize_upper_risk_bins([row, changed])
