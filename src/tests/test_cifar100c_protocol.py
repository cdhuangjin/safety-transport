from run_021_cifar100c_protocol import effective_distance_guard, filter_target_label_shift, normalize_method_rows, policy_diagnostics, protocol_distance_guard


def test_normalized_rows_include_all_methods_and_auditable_dimensions():
    rows = normalize_method_rows("CIFAR-100-C", "fog", 3, 5, {
        "global_aps": {"coverage": 0.90, "mean_set_size": 8.0, "risk_bin_metrics": []},
        "mondrian_aps": {"coverage": 0.91, "mean_set_size": 8.2, "risk_bin_metrics": []},
        "safety_transport": {"coverage": 0.92, "mean_set_size": 8.5, "risk_bin_metrics": []},
    })

    assert [row["method"] for row in rows] == ["global_aps", "mondrian", "safety"]
    assert all(row["dataset"] == "CIFAR-100-C" and row["seed"] == 5 for row in rows)


def test_policy_diagnostics_expose_realized_sparse_bin_structure():
    result = policy_diagnostics("fog", 5, {
        "bins": 2,
        "transport_adaptation_n": 100,
        "target_bin_counts": [54, 46],
        "minimum_target_bin_count": 50,
    })

    assert result == {
        "corruption": "fog",
        "severity": 5,
        "realized_bins": 2,
        "adaptation_n": 100,
        "target_bin_counts": [54, 46],
        "minimum_target_bin_count": 50,
        "bin_edge_source": "source_target",
        "proxy_mode": "fused",
    }


def test_policy_diagnostics_record_bin_edge_source():
    result = policy_diagnostics("fog", 5, {
        "bins": 2,
        "transport_adaptation_n": 100,
        "target_bin_counts": [54, 46],
        "minimum_target_bin_count": 50,
        "bin_edge_source": "source",
    })
    assert result["bin_edge_source"] == "source"


def test_policy_diagnostics_record_proxy_mode():
    result = policy_diagnostics("fog", 5, {
        "bins": 2,
        "transport_adaptation_n": 100,
        "target_bin_counts": [54, 46],
        "minimum_target_bin_count": 50,
        "proxy_mode": "model",
    })
    assert result["proxy_mode"] == "model"


def test_label_shift_filter_selects_prespecified_label_remainder():
    probabilities = [[0.7, 0.3], [0.6, 0.4], [0.4, 0.6], [0.3, 0.7]]
    selected_p, selected_y = filter_target_label_shift(probabilities, [0, 1, 5, 6], 5, 0)
    assert selected_p == [probabilities[0], probabilities[2]]
    assert selected_y == [0, 5]


def test_effective_distance_guard_prefers_explicit_config_value():
    assert effective_distance_guard(None) == float("inf")
    assert effective_distance_guard(0.05) == 0.05


def test_protocol_distance_guard_uses_config_or_default():
    assert protocol_distance_guard({}) == 0.10
    assert protocol_distance_guard({"distance_guard": 0.20}) == 0.20
