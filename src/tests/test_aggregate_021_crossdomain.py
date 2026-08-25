import json

from aggregate_021_crossdomain import load_seed_rows, summarize_dataset


def test_statistics_do_not_mix_datasets():
    rows = [
        {"dataset": "CIFAR-10-C", "method": "safety", "coverage": 0.95, "worst_risk_bin_coverage": 0.93, "mean_set_size": 7},
        {"dataset": "CIFAR-100-C", "method": "safety", "coverage": 0.91, "worst_risk_bin_coverage": 0.90, "mean_set_size": 9},
    ]

    assert set(summarize_dataset(rows)) == {"CIFAR-10-C", "CIFAR-100-C"}


def test_load_seed_rows_rejects_a_mismatched_result_schema(tmp_path):
    (tmp_path / "seed5.json").write_text(json.dumps({"schema": "wrong", "rows": []}), encoding="utf-8")

    try:
        load_seed_rows(tmp_path, "021_imagenet_r_v1")
    except ValueError as exc:
        assert "unexpected result schema" in str(exc)
    else:
        raise AssertionError("expected schema validation failure")


def test_summary_adds_the_direct_exploratory_safety_vs_ot_comparison():
    rows = [
        {"dataset": "CIFAR-100-C", "corruption": "fog", "severity": 1, "seed": 5, "method": method,
         "coverage": coverage, "worst_risk_bin_coverage": worst, "mean_set_size": 2.0}
        for method, coverage, worst in (("safety", 0.95, 0.90), ("ot_reweighted", 0.70, 0.50), ("mondrian", 0.90, 0.80))
    ]
    comparison = summarize_dataset(rows)["CIFAR-100-C"]["safety_vs_ot_reweighted"]
    assert comparison["n"] == 1
    assert comparison["delta_mean"] == 0.40
    assert comparison["analysis"] == "exploratory_direct_baseline"
