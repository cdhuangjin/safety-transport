from summarize_021_ablation import summarize_paired_safety


def test_summarize_paired_safety_keeps_matched_conditions_separate():
    baseline = [{
        "corruption": "fog", "severity": 5, "seed": 5, "method": "safety",
        "coverage": 0.95, "worst_risk_bin_coverage": 0.98, "mean_set_size": 8.0,
    }]
    variant = [{
        "corruption": "fog", "severity": 5, "seed": 5, "method": "safety",
        "coverage": 0.92, "worst_risk_bin_coverage": 0.86, "mean_set_size": 7.0,
    }]

    result = summarize_paired_safety(baseline, variant)

    assert result["n_pairs"] == 1
    assert result["baseline"]["worst_risk_bin_coverage_mean"] == 0.98
    assert result["variant"]["worst_risk_bin_coverage_mean"] == 0.86
    assert round(result["paired_deltas"]["worst_risk_bin_coverage"]["delta_mean"], 4) == 0.12
