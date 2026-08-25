from pathlib import Path
from types import SimpleNamespace

import yaml

from run_021_cifar100c_protocol import effective_distance_guard, parse_args as parse_cifar_args
from run_021_imagenet_r_protocol import parse_args as parse_imagenet_args
from run_021_validation_extension import build_run_spec
from shift_cp.shift_stratified_transport import fit_shift_stratified_transport_policy


def test_validation_extension_config_has_required_values():
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "021_validation_extension.yaml"

    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    assert config["schema"] == "021_validation_extension_v1"
    assert config["seeds"] == [5, 17, 29, 41, 53]
    assert config["risk_bins"] == [2, 4, 8]
    assert config["distance_guards"] == {
        "off": None,
        "low": 0.05,
        "default": 0.10,
        "high": 0.20,
    }
    assert config["adaptation_fractions"] == [0.01, 0.05, 0.25]
    assert config["second_model"]["torchvision_factory"] == "resnet50"
    assert config["second_model"]["weights"] == "ResNet50_Weights.IMAGENET1K_V2"
    assert config["analysis"]["bootstrap_resamples"] == 10000


def test_build_run_spec_for_risk_bin_extension_keeps_other_defaults():
    spec = build_run_spec("A1-B8")

    assert spec["factor"] == "risk_bins"
    assert spec["changed"] == {"risk_bins": 8}
    assert spec["fixed"] == {"distance_guard": 0.10, "adaptation_fraction": 0.25}


def test_protocol_parsers_accept_extension_controls_and_guard_off(monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "runner", "--config", "config.yaml", "--checkpoint", "model.pt", "--data-root", "data",
        "--cifarc-root", "cifarc", "--output", "out.json", "--seed", "5",
        "--bins", "8", "--distance-guard", "off", "--adaptation-fraction", "0.05", "--run-id", "A1-B8",
    ])
    cifar_args = parse_cifar_args()

    monkeypatch.setattr("sys.argv", [
        "runner", "--config", "config.yaml", "--imagenet-val-root", "val", "--imagenet-val-labels", "labels",
        "--imagenet-devkit-meta", "meta", "--imagenet-r-root", "r", "--class-index", "index",
        "--source-cache", "source.npz", "--target-cache", "target.npz", "--output", "out.json", "--seed", "5",
        "--bins", "8", "--distance-guard", "off", "--adaptation-fraction", "0.05", "--run-id", "A1-B8",
    ])
    imagenet_args = parse_imagenet_args()

    for args in (cifar_args, imagenet_args):
        assert args.bins == 8
        assert args.distance_guard is None
        assert args.adaptation_fraction == 0.05
        assert args.run_id == "A1-B8"


def test_guard_off_uses_numeric_noop_guard_and_preserves_null_metadata():
    from run_021_cifar100c_protocol import _extension_settings

    _, distance_guard, _, metadata = _extension_settings(
        SimpleNamespace(run_id="A2-Goff", bins=None, distance_guard=None, adaptation_fraction=None),
        {"adaptation_fraction": 0.25},
    )

    assert distance_guard is None
    assert effective_distance_guard(distance_guard) == float("inf")
    assert metadata["changed"] == {"distance_guard": None}


def test_guard_off_disables_shift_policy_fallback_and_preserves_metadata():
    source = [[0.8, 0.15, 0.05]] * 4 + [[0.55, 0.4, 0.05]] * 4
    labels = [0] * 4 + [1] * 4
    adaptation = [[0.01, 0.01, 0.98]] * 4

    finite_guard_policy = fit_shift_stratified_transport_policy(
        source, labels, adaptation, 0.1, bins=2, distance_guard=1e-9,
    )
    guard_off_policy = fit_shift_stratified_transport_policy(
        source, labels, adaptation, 0.1, bins=2,
        distance_guard=effective_distance_guard(None),
    )

    assert finite_guard_policy["fallback_global"] is True
    assert guard_off_policy["fallback_global"] is False
    assert build_run_spec("A2-Goff")["changed"] == {"distance_guard": None}
