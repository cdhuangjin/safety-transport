import pytest

from analyze_submission_evidence import cluster_summary, matched_contrasts


def test_matched_contrasts_reject_missing_method():
    rows = [{
        "dataset": "D", "corruption": "c", "severity": 1, "seed": 1,
        "method": "safety", "worst_risk_bin_coverage": 0.9, "mean_set_size": 3.0,
    }]
    with pytest.raises(ValueError, match="missing required methods"):
        matched_contrasts(rows)


def test_cluster_summary_uses_cluster_means():
    summary = cluster_summary([0.1, 0.3, -0.2], ["a", "a", "b"])
    assert summary["cluster_count"] == 2
    assert summary["mean"] == pytest.approx(0.0)
    assert summary["median"] == pytest.approx(0.0)
    assert summary["minimum"] == pytest.approx(-0.2)


def test_matched_contrasts_reports_global_decision_counts():
    rows = []
    for method, worst, size in (
        ("safety", 0.95, 6.0), ("mondrian", 0.80, 5.0), ("global_aps", 0.90, 5.5),
    ):
        rows.append({
            "dataset": "D", "corruption": "c", "severity": 1, "seed": 1,
            "method": method, "worst_risk_bin_coverage": worst, "mean_set_size": size,
        })
    result = matched_contrasts(rows)
    assert result[0]["safety_minus_global_worst_bin"] == pytest.approx(0.05)
    assert result[0]["safety_minus_global_set_size"] == pytest.approx(0.5)
    assert result[0]["safety_dominates_global"] is False
