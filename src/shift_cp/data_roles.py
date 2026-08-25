"""Deterministic, leakage-safe roles for development batches."""

import random


def make_development_batch_roles(batch_ids, seed, calibration_fraction=0.5):
    """Split development batch IDs into disjoint fit and calibration roles."""
    ids = list(batch_ids)
    if len(ids) < 2:
        raise ValueError("at least two development batches are required")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be between 0 and 1")
    if len(set(ids)) != len(ids):
        raise ValueError("batch_ids must be unique")
    shuffled = ids[:]
    random.Random(seed).shuffle(shuffled)
    calibration_count = min(len(ids) - 1, max(1, round(len(ids) * calibration_fraction)))
    return {
        "fit_batches": sorted(shuffled[calibration_count:]),
        "calibration_batches": sorted(shuffled[:calibration_count]),
    }
