"""Small, deterministic risk-score components for target-domain calibration."""

import math


def _validate(probabilities):
    if not probabilities or not probabilities[0]:
        raise ValueError("probabilities must be a non-empty 2D sequence")
    width = len(probabilities[0])
    if any(len(row) != width for row in probabilities):
        raise ValueError("probabilities must be rectangular")
    if any(value < 0 or not math.isfinite(value) for row in probabilities for value in row):
        raise ValueError("probabilities must be finite and non-negative")


def fused_risk_scores(probabilities, prediction_set_sizes=None, weights=(0.5, 0.3, 0.2)):
    """Return bounded scores with scales stable across calibration/evaluation calls."""
    _validate(probabilities)
    if len(weights) != 3 or any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise ValueError("weights must be three non-negative values with positive sum")
    if prediction_set_sizes is not None and len(prediction_set_sizes) != len(probabilities):
        raise ValueError("prediction_set_sizes must match probabilities")
    weight_sum = sum(weights)
    confidence_risk, entropy_risk = [], []
    for row in probabilities:
        total = sum(row)
        if total <= 0:
            raise ValueError("each probability row must have positive mass")
        normalized = [value / total for value in row]
        confidence_risk.append(1.0 - max(normalized))
        entropy = -sum(value * math.log(max(value, 1e-12)) for value in normalized)
        entropy_risk.append(entropy / math.log(len(normalized)) if len(normalized) > 1 else 0.0)
    class_count = len(probabilities[0])
    set_risk = [min(1.0, max(0.0, float(value) / class_count)) for value in prediction_set_sizes] if prediction_set_sizes is not None else [0.0] * len(probabilities)
    return [
        (weights[0] * c + weights[1] * e + weights[2] * s) / weight_sum
        for c, e, s in zip(confidence_risk, entropy_risk, set_risk)
    ]


def consistency_risk_scores(probabilities, augmented_probabilities, consistency_weight=0.35):
    """Fuse ordinary uncertainty with deterministic-view prediction instability."""
    _validate(probabilities)
    _validate(augmented_probabilities)
    if len(probabilities) != len(augmented_probabilities):
        raise ValueError("probability views must have the same number of rows")
    if not 0.0 <= consistency_weight <= 1.0:
        raise ValueError("consistency_weight must be between 0 and 1")
    base = fused_risk_scores(probabilities)
    instability = []
    for first, second in zip(probabilities, augmented_probabilities):
        first_total = sum(first)
        second_total = sum(second)
        if first_total <= 0.0 or second_total <= 0.0:
            raise ValueError("each probability row must have positive mass")
        p = [value / first_total for value in first]
        q = [value / second_total for value in second]
        midpoint = [(a + b) / 2.0 for a, b in zip(p, q)]
        js = 0.5 * sum(a * math.log(max(a, 1e-12) / max(m, 1e-12)) for a, m in zip(p, midpoint))
        js += 0.5 * sum(b * math.log(max(b, 1e-12) / max(m, 1e-12)) for b, m in zip(q, midpoint))
        instability.append(min(1.0, max(0.0, js / math.log(2.0))))
    return [
        (1.0 - consistency_weight) * ordinary + consistency_weight * unstable
        for ordinary, unstable in zip(base, instability)
    ]


def risk_bins(scores, bins=4):
    if not scores or bins < 1:
        raise ValueError("scores must be non-empty and bins must be positive")
    ordered = sorted(float(score) for score in scores)
    boundaries = [ordered[min(len(ordered) - 1, math.ceil(len(ordered) * i / bins) - 1)] for i in range(1, bins)]
    ids = []
    for score in scores:
        bucket = 0
        while bucket < len(boundaries) and score > boundaries[bucket]:
            bucket += 1
        ids.append(bucket)
    return ids, boundaries
