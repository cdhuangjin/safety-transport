"""Deterministic data protocol helpers for project 021."""

import random


SPLIT_NAMES = ("train", "validation", "calibration", "test")


def make_split_indices(n_items, proportions, seed):
    """Return a deterministic, disjoint partition of ``range(n_items)``."""
    if n_items <= 0:
        raise ValueError("n_items must be positive")
    if len(proportions) != len(SPLIT_NAMES):
        raise ValueError(f"proportions must have {len(SPLIT_NAMES)} values")
    if any(value <= 0 for value in proportions):
        raise ValueError("all proportions must be positive")
    if abs(sum(proportions) - 1.0) > 1e-9:
        raise ValueError("proportions must sum to 1")

    indices = list(range(n_items))
    random.Random(seed).shuffle(indices)
    raw_sizes = [n_items * value for value in proportions]
    sizes = [int(size) for size in raw_sizes]
    remainder = n_items - sum(sizes)
    fractions = sorted(
        range(len(raw_sizes)),
        key=lambda index: raw_sizes[index] - sizes[index],
        reverse=True,
    )
    for index in fractions[:remainder]:
        sizes[index] += 1

    result = {}
    start = 0
    for name, size in zip(SPLIT_NAMES, sizes):
        result[name] = indices[start : start + size]
        start += size
    return result
