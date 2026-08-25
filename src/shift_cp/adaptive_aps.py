"""Class-conditional APS thresholds with an explicit maximum set-size budget."""

from .methods import calibrate_mondrian_aps, candidate_score


def calibrate_adaptive_aps(probabilities, labels, alpha, num_classes):
    """Calibrate one APS threshold per class using only labeled calibration data."""
    return calibrate_mondrian_aps(probabilities, labels, alpha, num_classes)


def bounded_mondrian_prediction_set(probabilities, class_thresholds, max_set_size):
    if max_set_size < 1:
        raise ValueError("max_set_size must be positive")
    if len(probabilities) != len(class_thresholds) or not probabilities:
        raise ValueError("probabilities and class_thresholds must be aligned and non-empty")
    selected = [
        index for index, threshold in enumerate(class_thresholds)
        if candidate_score(probabilities, index) <= threshold
    ]
    if len(selected) <= max_set_size:
        return selected
    return sorted(selected, key=lambda index: (-probabilities[index], index))[:max_set_size]
