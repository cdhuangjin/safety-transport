from pathlib import Path

import numpy as np

from shift_cp.cifarc_manifest import validate_cifarc_root


def test_manifest_accepts_100_class_cifar_c_layout(tmp_path: Path):
    np.save(tmp_path / "labels.npy", np.arange(10_000) % 100)
    np.save(tmp_path / "fog.npy", np.zeros((50_000, 32, 32, 3), dtype=np.uint8))

    manifest = validate_cifarc_root(tmp_path, ["fog"], expected_classes=100)

    assert manifest["class_count"] == 100
    assert manifest["conditions"]["fog"]["severity_chunk_size"] == 10_000

