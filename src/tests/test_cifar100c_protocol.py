from run_021_cifar100c_protocol import METHOD_NAMES, normalize_method_rows


def _metrics():
    return {
        source_name: {
            "coverage": 0.9,
            "mean_set_size": 2.0,
            "risk_bin_metrics": [{"coverage": 0.8}],
        }
        for source_name in METHOD_NAMES
    }


def test_cifar_schema_includes_ot_reweighted_row():
    assert METHOD_NAMES["ot_reweighted"] == "ot_reweighted"
    rows = normalize_method_rows("CIFAR-100-C", "fog", 1, 5, _metrics())
    assert {row["method"] for row in rows} == {"global_aps", "mondrian", "ot_reweighted", "safety"}
