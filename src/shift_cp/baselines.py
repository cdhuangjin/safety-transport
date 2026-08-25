"""Leakage-safe fixed-budget baselines for ImageNet-R comparisons."""

from .conformal import aps_nonconformity
from .methods import calibrate_mondrian_aps
from .transport_conformal import transport_weighted_threshold, unlabeled_score_proxy


def bounded_mondrian_set(probabilities, class_thresholds, max_set_size):
    if max_set_size < 1:
        raise ValueError("max_set_size must be positive")
    if len(probabilities) != len(class_thresholds):
        raise ValueError("probabilities and class_thresholds must be aligned")
    ranked = sorted(enumerate(probabilities), key=lambda item: (-item[1], item[0]))
    cumulative = 0.0
    selected = []
    for index, probability in ranked:
        cumulative += probability
        if cumulative <= class_thresholds[index]:
            selected.append(index)
    if len(selected) <= max_set_size:
        return selected
    return sorted(selected, key=lambda index: (-probabilities[index], index))[:max_set_size]


def fit_mondrian_thresholds(probabilities, labels, alpha, num_classes):
    return calibrate_mondrian_aps(probabilities, labels, alpha, num_classes)


def calibrate_transport_weighted_aps(
    probabilities, labels, target_adaptation, alpha, histogram_bins=20,
):
    """Calibrate an APS threshold using unlabeled adaptation-set transport weights."""
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be aligned and non-empty")
    if not target_adaptation:
        raise ValueError("target_adaptation must not be empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if isinstance(histogram_bins, bool) or not isinstance(histogram_bins, int) or histogram_bins < 2:
        raise ValueError("histogram_bins must be at least 2")

    result = transport_weighted_threshold(
        [aps_nonconformity(row, label) for row, label in zip(probabilities, labels)],
        unlabeled_score_proxy(probabilities),
        unlabeled_score_proxy(target_adaptation),
        alpha,
        bins=histogram_bins,
    )
    return {
        "threshold": result["threshold"],
        "weights": result["weights"],
        "transport_distance": result["transport_distance"],
        "histogram_bins": histogram_bins,
    }


def evaluate_fixed_prediction_sets(probabilities, labels, prediction_sets):
    if len(probabilities) != len(labels) or len(labels) != len(prediction_sets):
        raise ValueError("evaluation arrays must be aligned")
    hits = [int(label) in prediction for label, prediction in zip(labels, prediction_sets)]
    return {
        "coverage": sum(hits) / len(hits),
        "mean_set_size": sum(len(prediction) for prediction in prediction_sets) / len(prediction_sets),
    }
