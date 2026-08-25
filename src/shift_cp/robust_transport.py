"""Robust, monotone score transport for severe unlabeled shifts."""

import math

from .conformal import aps_nonconformity
from .transport_conformal import _histogram_weights, unlabeled_score_proxy, wasserstein_1d_distance


def monotone_score(score, proxy, beta, proxy_baseline):
    if not all(math.isfinite(float(value)) for value in (score, proxy, beta, proxy_baseline)):
        raise ValueError("score inputs must be finite")
    if beta < 0:
        raise ValueError("beta must be non-negative")
    return float(score) + float(beta) * max(0.0, float(proxy) - float(proxy_baseline))


def robust_transport_threshold(
    calibration_scores, calibration_proxy, target_proxy, alpha, eta=0.25, beta=0.1, bins=20
):
    if not calibration_scores or len(calibration_scores) != len(calibration_proxy) or not target_proxy:
        raise ValueError("calibration scores/proxies and target proxies must be aligned and non-empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be between 0 and 1")
    baseline = sorted(float(value) for value in calibration_proxy)[len(calibration_proxy) // 2]
    raw_weights = _histogram_weights(list(calibration_proxy), list(target_proxy), bins)
    weights = [weight ** eta for weight in raw_weights]
    mean_weight = sum(weights) / len(weights)
    weights = [weight / mean_weight for weight in weights]
    transformed = [
        monotone_score(score, proxy, beta, baseline)
        for score, proxy in zip(calibration_scores, calibration_proxy)
    ]
    ordered = sorted(zip(transformed, weights), key=lambda pair: pair[0])
    target_mass = (1.0 - alpha) * sum(weight for _, weight in ordered)
    cumulative = 0.0
    threshold = ordered[-1][0]
    for score, weight in ordered:
        cumulative += weight
        if cumulative >= target_mass:
            threshold = score
            break
    return {
        "threshold": float(threshold),
        "transport_distance": wasserstein_1d_distance(calibration_proxy, target_proxy),
        "weights": weights,
        "eta": float(eta),
        "beta": float(beta),
        "proxy_baseline": float(baseline),
        "bins": int(bins),
        "alpha": float(alpha),
    }


def _transformed_prediction_set(probabilities, threshold, proxy, beta, proxy_baseline, max_set_size):
    selected = []
    cumulative = 0.0
    for index, probability in sorted(enumerate(probabilities), key=lambda item: (-item[1], item[0])):
        cumulative += probability
        selected.append(index)
        if monotone_score(cumulative, proxy, beta, proxy_baseline) >= threshold:
            break
    if len(selected) > max_set_size:
        selected = selected[:max_set_size]
    return sorted(selected)


def robust_prediction_sets(
    calibration_probabilities, calibration_labels, target_probabilities,
    alpha, max_set_size, eta=0.25, beta=0.1, bins=20,
):
    if not calibration_probabilities or len(calibration_probabilities) != len(calibration_labels):
        raise ValueError("calibration probabilities and labels must be aligned and non-empty")
    if not target_probabilities or max_set_size < 1:
        raise ValueError("target probabilities must be non-empty and max_set_size positive")
    calibration_proxy = unlabeled_score_proxy(calibration_probabilities)
    target_proxy = unlabeled_score_proxy(target_probabilities)
    result = robust_transport_threshold(
        [aps_nonconformity(probabilities, label) for probabilities, label in zip(calibration_probabilities, calibration_labels)],
        calibration_proxy, target_proxy, alpha, eta=eta, beta=beta, bins=bins,
    )
    return {
        **result,
        "prediction_sets": [
            _transformed_prediction_set(
                probabilities, result["threshold"], proxy, beta,
                result["proxy_baseline"], max_set_size,
            )
            for probabilities, proxy in zip(target_probabilities, target_proxy)
        ],
    }
