"""Dependency-free APS conformal prediction primitives."""

from math import ceil


def _validate_probabilities(probabilities):
    values = list(probabilities)
    if not values:
        raise ValueError("probabilities must not be empty")
    if any(value < 0 or value > 1 for value in values):
        raise ValueError("probabilities must be in [0, 1]")
    total = sum(values)
    if total <= 0:
        raise ValueError("probabilities must have positive sum")
    return [value / total for value in values]


def aps_nonconformity(probabilities, label):
    """Return the APS score of one labelled example."""
    values = _validate_probabilities(probabilities)
    if not isinstance(label, int) or label < 0 or label >= len(values):
        raise ValueError("label is out of range")

    ranked = sorted(enumerate(values), key=lambda item: (-item[1], item[0]))
    cumulative = 0.0
    for index, probability in ranked:
        cumulative += probability
        if index == label:
            return min(1.0, cumulative)
    raise RuntimeError("label was not found in ranked probabilities")


def conformal_quantile(scores, alpha):
    """Finite-sample split-conformal quantile with the conservative rank."""
    values = sorted(float(score) for score in scores)
    if not values:
        raise ValueError("scores must not be empty")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    rank = ceil((len(values) + 1) * (1 - alpha))
    rank = max(1, min(rank, len(values)))
    return values[rank - 1]


def aps_prediction_set(probabilities, threshold):
    """Return classes whose APS candidate score is at most ``threshold``.

    The candidate score is the cumulative probability through that class in
    stable descending-probability order. Defining sets as the inverse of
    ``aps_nonconformity`` keeps all scalar-threshold APS methods consistent.
    """
    values = _validate_probabilities(probabilities)
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")

    mask = [0] * len(values)
    cumulative = 0.0
    for index, probability in sorted(
        enumerate(values), key=lambda item: (-item[1], item[0])
    ):
        cumulative += probability
        cumulative = min(1.0, cumulative)
        if cumulative <= threshold:
            mask[index] = 1
    return mask
