import pytest

from summarize_uci_har_protocol import summarize


def test_summarize_reports_method_means_and_paired_differences():
    rows = [
        {"seed": 1, "method": "safety", "coverage": .95, "worst_risk_bin_coverage": .90, "mean_set_size": 2.0},
        {"seed": 1, "method": "mondrian", "coverage": .90, "worst_risk_bin_coverage": .80, "mean_set_size": 1.5},
        {"seed": 1, "method": "global_aps", "coverage": .92, "worst_risk_bin_coverage": .70, "mean_set_size": 1.7},
    ]
    result = summarize(rows)
    assert result["methods"]["safety"]["mean_worst_bin_coverage"] == pytest.approx(.90)
    assert result["safety_minus"]["mondrian"]["mean_worst_bin_difference"] == pytest.approx(.10)
    assert result["safety_minus"]["global_aps"]["mean_set_size_difference"] == pytest.approx(.30)
