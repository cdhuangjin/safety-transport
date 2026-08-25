from shift_cp.target_calibration import select_target_indices


def test_sampling_preserves_count_and_is_deterministic():
    labels = list(range(20))
    scores = [index / 20 for index in range(20)]
    for strategy in ("uniform", "risk-stratified", "uncertainty-focused"):
        first = select_target_indices(labels, scores, .25, strategy=strategy, bins=4, seed=5)
        assert first == select_target_indices(labels, scores, .25, strategy=strategy, bins=4, seed=5)
        assert len(first) == 5
        assert len(set(first)) == 5


def test_risk_stratified_covers_multiple_bins():
    labels = list(range(20))
    scores = [index / 20 for index in range(20)]
    selected = select_target_indices(labels, scores, .25, strategy="risk-stratified", bins=4, seed=5)
    assert len({min(3, index * 4 // 20) for index in selected}) == 4
