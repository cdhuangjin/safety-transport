"""Runtime bridge from score transport to APS prediction sets."""

from .conformal import aps_nonconformity, aps_prediction_set
from .transport_conformal import transport_weighted_threshold, unlabeled_score_proxy


def _bounded_set(probabilities, threshold, max_set_size):
    ranked = sorted(enumerate(probabilities), key=lambda item: (-item[1], item[0]))
    cumulative = 0.0
    selected = []
    for index, probability in ranked:
        cumulative += probability
        if cumulative <= threshold:
            selected.append(index)
        else:
            break
    if len(selected) <= max_set_size:
        return selected
    return selected[:max_set_size]


def transported_prediction_sets(
    calibration_probabilities, calibration_labels, target_probabilities,
    alpha, max_set_size, bins=20,
):
    if not calibration_probabilities or len(calibration_probabilities) != len(calibration_labels):
        raise ValueError("calibration probabilities and labels must be aligned and non-empty")
    if not target_probabilities:
        raise ValueError("target_probabilities must not be empty")
    if max_set_size < 1:
        raise ValueError("max_set_size must be positive")
    calibration_scores = [
        aps_nonconformity(probabilities, label)
        for probabilities, label in zip(calibration_probabilities, calibration_labels)
    ]
    result = transport_weighted_threshold(
        calibration_scores,
        unlabeled_score_proxy(calibration_probabilities),
        unlabeled_score_proxy(target_probabilities),
        alpha,
        bins=bins,
    )
    return {
        **result,
        "prediction_sets": [
            _bounded_set(probabilities, result["threshold"], max_set_size)
            for probabilities in target_probabilities
        ],
    }
