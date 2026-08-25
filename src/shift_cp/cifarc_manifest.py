"""Validation helpers for auditable CIFAR-C dataset roots."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def validate_cifarc_root(root, corruptions, expected_classes):
    root = Path(root)
    labels_path = root / "labels.npy"
    if not labels_path.is_file():
        raise FileNotFoundError(f"missing labels file: {labels_path}")
    labels = np.load(labels_path, mmap_mode="r")
    class_count = int(np.unique(labels).size)
    if class_count != expected_classes:
        raise ValueError(f"expected {expected_classes} classes, found {class_count}")
    conditions = {}
    for corruption in corruptions:
        path = root / f"{corruption}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"missing corruption file: {path}")
        data = np.load(path, mmap_mode="r")
        if len(data) < 5 or len(data) % 5:
            raise ValueError(f"{path} must contain five equal severity chunks")
        chunk_size = len(data) // 5
        if len(labels) not in (chunk_size, len(data)):
            raise ValueError(f"labels length {len(labels)} is incompatible with {path}")
        conditions[corruption] = {
            "samples": int(len(data)),
            "severity_chunk_size": int(chunk_size),
            "shape": list(data.shape[1:]),
        }
    return {
        "root": str(root),
        "class_count": class_count,
        "labels_count": int(len(labels)),
        "conditions": conditions,
    }
