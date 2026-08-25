from pathlib import Path

import yaml


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _load(name: str):
    with (CONFIG_DIR / name).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_cifar100c_ablation_configs_change_only_the_targeted_module():
    full = _load("021_cifar100c_crossdomain.yaml")
    no_merge = _load("021_cifar100c_no_sparse_merge.yaml")
    no_guard = _load("021_cifar100c_no_distance_guard.yaml")

    assert no_merge == {**full, "minimum_target_bin_count": 0}
    assert no_guard == {
        **full,
        "safety_distance_fraction": 0.0,
        "safety_target_fraction": 0.0,
    }
