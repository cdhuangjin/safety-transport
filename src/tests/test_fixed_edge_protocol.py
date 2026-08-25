import pytest

from shift_cp.shift_stratified_transport import _quantile_edges, fit_shift_stratified_transport_policy


SOURCE = [[0.90, 0.10], [0.80, 0.20], [0.70, 0.30], [0.60, 0.40]]
LABELS = [0, 0, 0, 0]
TARGET = [[0.55, 0.45], [0.52, 0.48], [0.51, 0.49], [0.50, 0.50]]


def test_source_edge_mode_uses_only_source_proxy():
    policy = fit_shift_stratified_transport_policy(
        SOURCE, LABELS, TARGET, alpha=0.1, bins=2, distance_guard=1.0,
        minimum_target_bin_count=0, bin_edge_source="source",
    )
    assert policy["bin_edge_source"] == "source"
    assert policy["proxy_edges"] == pytest.approx(_quantile_edges([0.10, 0.20, 0.30, 0.40], 2))


def test_invalid_bin_edge_source_is_rejected():
    with pytest.raises(ValueError, match="bin_edge_source"):
        fit_shift_stratified_transport_policy(
            SOURCE, LABELS, TARGET, alpha=0.1, bins=2, distance_guard=1.0,
            bin_edge_source="evaluation",
        )


def test_smooth_fallback_interpolates_local_threshold_toward_global():
    policy = fit_shift_stratified_transport_policy(
        SOURCE, LABELS, TARGET, alpha=0.1, bins=2, distance_guard=0.01,
        fallback_mode="smooth",
    )
    assert policy["fallback_global"] is True
    assert policy["fallback_mode"] == "smooth"
    assert all(policy["class_threshold"] <= value <= 1.0 for value in policy["thresholds"])
    for distance, threshold in zip(policy["transport_distance"], policy["thresholds"]):
        if distance >= policy["distance_guard"]:
            assert threshold == pytest.approx(policy["class_threshold"])
