from pathlib import Path

import pytest
import yaml

from shift_cp.baselines import calibrate_transport_weighted_aps


SOURCE_PROBABILITIES = [
    [0.80, 0.15, 0.05], [0.70, 0.20, 0.10], [0.15, 0.75, 0.10],
    [0.20, 0.20, 0.60], [0.55, 0.35, 0.10], [0.10, 0.25, 0.65],
]
SOURCE_LABELS = [0, 0, 1, 2, 1, 2]
TARGET_PROBABILITIES = [
    [0.60, 0.30, 0.10], [0.20, 0.65, 0.15], [0.15, 0.20, 0.65],
    [0.45, 0.40, 0.15], [0.20, 0.30, 0.50], [0.55, 0.25, 0.20],
    [0.10, 0.70, 0.20], [0.25, 0.20, 0.55],
]
TARGET_LABELS = [0, 1, 2, 1, 2, 0, 1, 2]


def test_twaps_config_declares_its_emitted_output_schema():
    config_path = Path(__file__).resolve().parents[2] / "configs" / "021_validation_extension.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["twaps_output_schema"] == "021_twaps_extension_v1"


def _result(seed=17):
    from run_021_twaps_extension import evaluate_cached_protocol

    return evaluate_cached_protocol(
        source_probabilities=SOURCE_PROBABILITIES,
        source_labels=SOURCE_LABELS,
        target_probabilities=TARGET_PROBABILITIES,
        target_labels=TARGET_LABELS,
        seed=seed,
        adaptation_fraction=0.25,
        nominal_coverage=0.90,
        risk_bins=2,
        histogram_bins=20,
        minimum_target_bin_count=1,
        distance_guard=0.10,
        safety_distance_fraction=0.0,
        safety_target_fraction=0.0,
        cache_id="test-cache-v1",
    )


def test_extension_rejects_canonical_and_frozen_output_paths():
    from run_021_twaps_extension import validate_output_path

    forbidden = [
        Path("extension/canonical_main_table_expanded.json"),
        Path("extension/canonical/results.json"),
        Path("extension/frozen/extension.json"),
        Path("extension/results_frozen_copy.json"),
        Path("extension/crossdomain_submission_5seed.json"),
        Path("extension/submission_5seed/results.json"),
    ]
    for path in forbidden:
        with pytest.raises(ValueError, match="frozen"):
            validate_output_path(path)


def test_cached_protocol_emits_four_methods_with_aligned_comparison_keys():
    result = _result()

    assert result["schema"] == "021_twaps_extension_v1"
    assert [row["method"] for row in result["rows"]] == [
        "global_aps", "mondrian_aps", "twaps", "safety_transport",
    ]
    assert len(result["evaluation_risk_bin_edges"]) == 3
    keys = {
        (row["dataset"], row["condition"], row["severity"], row["seed"], row["split_id"])
        for row in result["rows"]
    }
    assert len(keys) == 1
    assert all(
        row["evaluation_risk_bin_edges"] == result["evaluation_risk_bin_edges"]
        for row in result["rows"]
    )
    assert all("risk_bin_edges" not in row for row in result["rows"])
    safety_row = next(row for row in result["rows"] if row["method"] == "safety_transport")
    assert safety_row["calibration_proxy_edges"] == result["method_diagnostics"]["safety_transport"]["calibration_proxy_edges"]
    assert all(
        "calibration_proxy_edges" not in row
        for row in result["rows"] if row["method"] != "safety_transport"
    )
    assert result["independent_unit"] == "target_example"


def test_protocol_hash_is_deterministic_for_identical_inputs():
    assert _result()["protocol_hash"] == _result()["protocol_hash"]
    assert _result()["protocol_hash"] != _result(seed=29)["protocol_hash"]


def test_twaps_threshold_is_independent_of_safety_transport_policy(monkeypatch):
    import run_021_twaps_extension as runner

    def safety_policy_must_not_be_used(*args, **kwargs):
        raise AssertionError("TW-APS threshold must not use Safety Transport internals")

    monkeypatch.setattr(runner, "fit_shift_stratified_transport_policy", safety_policy_must_not_be_used)
    adaptation = TARGET_PROBABILITIES[:2]
    expected = calibrate_transport_weighted_aps(
        SOURCE_PROBABILITIES, SOURCE_LABELS, adaptation, alpha=0.10, histogram_bins=20,
    )

    assert runner.calibrate_twaps_threshold(
        SOURCE_PROBABILITIES, SOURCE_LABELS, adaptation, alpha=0.10, histogram_bins=20,
    ) == expected


def test_global_and_twaps_aps_sets_include_threshold_crossing_class():
    from run_021_twaps_extension import aps_prediction_set_indices

    assert aps_prediction_set_indices([0.60, 0.25, 0.15], threshold=0.75) == [0, 1]
    assert aps_prediction_set_indices([0.60, 0.25, 0.15], threshold=0.10) == [0]


def test_safety_policy_set_includes_threshold_crossing_class():
    from run_021_twaps_extension import safety_prediction_set_indices

    assert safety_prediction_set_indices([0.60, 0.25, 0.15], threshold=0.75) == [0, 1]
    assert safety_prediction_set_indices([0.60, 0.25, 0.15], threshold=0.10) == [0]


def test_cached_protocol_passes_minimum_bin_count_to_safety_policy(monkeypatch):
    import run_021_twaps_extension as runner

    observed = {}
    original = runner.fit_shift_stratified_transport_policy

    def spy(*args, **kwargs):
        observed["minimum_target_bin_count"] = kwargs["minimum_target_bin_count"]
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "fit_shift_stratified_transport_policy", spy)
    _result()

    assert observed["minimum_target_bin_count"] == 1


def test_output_path_stays_under_extension_root_and_requires_overwrite(tmp_path):
    from run_021_twaps_extension import validate_output_path

    output_root = tmp_path / "05_运行记录" / "021_validation_extension_twaps"
    allowed = output_root / "seed17.json"
    allowed.parent.mkdir(parents=True)
    assert validate_output_path(allowed, output_root=output_root) == allowed.resolve()
    with pytest.raises(ValueError, match="dedicated"):
        validate_output_path(tmp_path / "outside.json", output_root=output_root)
    allowed.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        validate_output_path(allowed, output_root=output_root)
    assert validate_output_path(allowed, output_root=output_root, overwrite=True) == allowed.resolve()


def test_output_path_rejects_windows_style_escape():
    from run_021_twaps_extension import validate_output_path

    root = Path(r"C:\project\05_运行记录\021_validation_extension_twaps")
    assert validate_output_path(root / "seed17.json", output_root=root) == (root / "seed17.json").resolve()
    with pytest.raises(ValueError, match="dedicated"):
        validate_output_path(Path(r"C:\project\05_运行记录\seed17.json"), output_root=root)


def test_protocol_hash_includes_schema_safety_settings_and_cache_identity():
    baseline = _result()
    changed_guard = _result()
    changed_guard = __import__("run_021_twaps_extension").evaluate_cached_protocol(
        SOURCE_PROBABILITIES, SOURCE_LABELS, TARGET_PROBABILITIES, TARGET_LABELS, 17,
        0.25, 0.90, 2, 20, minimum_target_bin_count=1, distance_guard=0.20,
        safety_distance_fraction=0.0, safety_target_fraction=0.0, cache_id="test-cache-v1",
    )
    changed_cache = __import__("run_021_twaps_extension").evaluate_cached_protocol(
        SOURCE_PROBABILITIES, SOURCE_LABELS, TARGET_PROBABILITIES, TARGET_LABELS, 17,
        0.25, 0.90, 2, 20, minimum_target_bin_count=1, distance_guard=0.10,
        safety_distance_fraction=0.0, safety_target_fraction=0.0, cache_id="test-cache-v2",
    )
    assert baseline["schema"] == "021_twaps_extension_v1"
    assert baseline["protocol_hash"] != changed_guard["protocol_hash"]
    assert baseline["protocol_hash"] != changed_cache["protocol_hash"]
