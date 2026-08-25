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
