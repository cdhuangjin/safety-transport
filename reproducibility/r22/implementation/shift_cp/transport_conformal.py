"""Unlabeled score-transport calibration for distribution-shift experiments."""

import math


def unlabeled_score_proxy(probabilities):
    if not probabilities:
        raise ValueError("probabilities must not be empty")
    values = []
    for row in probabilities:
        if not row or any(value < 0 or not math.isfinite(float(value)) for value in row):
            raise ValueError("probabilities contain an invalid row")
        total = sum(row)
        if total <= 0:
            raise ValueError("probability rows must have positive sums")
        values.append(1.0 - max(row) / total)
    return values


def wasserstein_1d_distance(left, right):
    if not left or not right:
        raise ValueError("distributions must not be empty")
    left = sorted(float(value) for value in left)
    right = sorted(float(value) for value in right)
    points = sorted(set(left + right))
    distance = 0.0
    for start, stop in zip(points, points[1:]):
        left_cdf = sum(value <= start for value in left) / len(left)
        right_cdf = sum(value <= start for value in right) / len(right)
        distance += (stop - start) * abs(left_cdf - right_cdf)
    return distance


def _histogram_weights(calibration_proxy, target_proxy, bins):
    if bins < 2:
        raise ValueError("bins must be at least 2")
    low = min(calibration_proxy + target_proxy)
    high = max(calibration_proxy + target_proxy)
    if high == low:
        return [1.0] * len(calibration_proxy)
    width = (high - low) / bins

    def bucket(value):
        return min(bins - 1, max(0, int((value - low) / width)))

    calibration_counts = [0] * bins
    target_counts = [0] * bins
    for value in calibration_proxy:
        calibration_counts[bucket(value)] += 1
    for value in target_proxy:
        target_counts[bucket(value)] += 1
    weights = []
    for value in calibration_proxy:
        index = bucket(value)
        weights.append((target_counts[index] + 1.0) / (calibration_counts[index] + 1.0))
    mean_weight = sum(weights) / len(weights)
    return [weight / mean_weight for weight in weights]


def transport_weighted_threshold(calibration_scores, calibration_proxy, target_proxy, alpha, bins=20):
    if not calibration_scores or len(calibration_scores) != len(calibration_proxy) or not target_proxy:
        raise ValueError("calibration scores/proxies and target proxies must be aligned and non-empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    weights = _histogram_weights(list(calibration_proxy), list(target_proxy), bins)
    ordered = sorted(zip(calibration_scores, weights), key=lambda pair: pair[0])
    total_weight = sum(weight for _, weight in ordered)
    cumulative = 0.0
    threshold = ordered[-1][0]
    target_mass = (1.0 - alpha) * total_weight
    for score, weight in ordered:
        cumulative += weight
        if cumulative >= target_mass:
            threshold = score
            break
    return {
        "threshold": float(threshold),
        "transport_distance": wasserstein_1d_distance(calibration_proxy, target_proxy),
        "weights": weights,
        "bins": bins,
        "alpha": alpha,
    }
