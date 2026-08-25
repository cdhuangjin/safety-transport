"""Small, explicit target-labeled calibration primitives."""

import random

from .transport_conformal import unlabeled_score_proxy

from .methods import calibrate_split_aps


def select_target_roles(n, target_fraction, role_fractions=(0.2, 0.2, 0.6), seed=5):
    """Split data into temperature, APS, policy, and untouched evaluation roles."""
    if int(n) < 4:
        raise ValueError("n must be at least 4")
    if not 0.0 < target_fraction < 1.0:
        raise ValueError("target_fraction must be between 0 and 1")
    if len(role_fractions) != 3 or any(float(value) <= 0.0 for value in role_fractions):
        raise ValueError("role_fractions must contain three positive values")
    if abs(sum(role_fractions) - 1.0) > 1e-9:
        raise ValueError("role_fractions must sum to 1")
    target_count = max(3, int(int(n) * float(target_fraction)))
    if target_count >= int(n):
        raise ValueError("target_fraction must leave evaluation samples")
    rng = random.Random(seed)
    indices = list(range(int(n)))
    rng.shuffle(indices)
    temperature_count = max(1, int(target_count * role_fractions[0]))
    aps_count = max(1, int(target_count * role_fractions[1]))
    policy_count = target_count - temperature_count - aps_count
    if policy_count < 1:
        raise ValueError("target pool is too small for three calibration roles")
    target = indices[:target_count]
    return {
        "temperature": target[:temperature_count],
        "aps": target[temperature_count:temperature_count + aps_count],
        "policy": target[temperature_count + aps_count:],
        "evaluation": indices[target_count:],
    }


def select_target_indices(labels, scores, fraction, strategy="uniform", bins=4, seed=None, min_per_bin=1):
    """Select calibration indices using scores only; labels are used for alignment, never ranking."""
    if not labels or len(labels) != len(scores):
        raise ValueError("labels and scores must be aligned and non-empty")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1")
    if strategy not in {"uniform", "risk-stratified", "uncertainty-focused"}:
        raise ValueError("unknown target sampling strategy")
    count = max(1, int(len(labels) * fraction))
    if count >= len(labels):
        raise ValueError("fraction leaves no evaluation samples")
    rng = random.Random(seed)
    indices = list(range(len(labels)))
    if strategy == "uniform":
        rng.shuffle(indices)
        return indices[:count]
    if bins < 1 or min_per_bin < 0:
        raise ValueError("bins must be positive and min_per_bin non-negative")
    order = sorted(indices, key=lambda index: float(scores[index]))
    groups = [[] for _ in range(bins)]
    for position, index in enumerate(order):
        groups[min(bins - 1, position * bins // len(order))].append(index)
    for group in groups:
        rng.shuffle(group)
    selected = []
    if strategy == "risk-stratified":
        for group in groups:
            if group and len(selected) < count:
                selected.append(group.pop())
        for group in groups:
            while group and len(selected) < count:
                selected.append(group.pop())
    else:
        ranked = [index for group in reversed(groups) for index in group]
        selected = ranked[:count]
    return selected[:count]


def select_target_calibration(probabilities, labels, fraction, seed=None):
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be aligned and non-empty")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1")
    count = max(1, int(len(probabilities) * fraction))
    if count >= len(probabilities):
        raise ValueError("fraction leaves no evaluation samples")
    indices = list(range(len(probabilities)))
    if seed is not None:
        random.Random(seed).shuffle(indices)
    selected_indices = set(indices[:count])
    selected = [index for index in indices[:count]]
    remainder = [index for index in range(len(probabilities)) if index not in selected_indices]
    return (
        [probabilities[index] for index in selected],
        [labels[index] for index in selected],
        [probabilities[index] for index in remainder],
        [labels[index] for index in remainder],
    )


def select_stratified_target_calibration(probabilities, labels, fraction, bins=4, seed=None):
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be aligned and non-empty")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1")
    if bins < 1:
        raise ValueError("bins must be positive")
    count = max(1, int(len(probabilities) * fraction))
    if count >= len(probabilities):
        raise ValueError("fraction leaves no evaluation samples")
    proxies = unlabeled_score_proxy(probabilities)
    low, high = min(proxies), max(proxies)
    groups = [[] for _ in range(bins)]
    for index, proxy in enumerate(proxies):
        bucket = 0 if high <= low else min(bins - 1, int((proxy - low) / (high - low) * bins))
        groups[bucket].append(index)
    rng = random.Random(seed)
    for group in groups:
        rng.shuffle(group)
    selected = []
    while len(selected) < count and any(groups):
        for group in groups:
            if group and len(selected) < count:
                selected.append(group.pop())
    selected_set = set(selected)
    remainder = [index for index in range(len(probabilities)) if index not in selected_set]
    return (
        [probabilities[index] for index in selected],
        [labels[index] for index in selected],
        [probabilities[index] for index in remainder],
        [labels[index] for index in remainder],
    )


def calibrate_target_split_aps(probabilities, labels, alpha):
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be aligned and non-empty")
    return min(1.0, calibrate_split_aps(probabilities, labels, alpha))
