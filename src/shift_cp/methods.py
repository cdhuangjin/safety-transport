"""Comparable APS calibration rules for the 021 preflight."""

import math

from .conformal import aps_nonconformity, aps_prediction_set, conformal_quantile


def candidate_score(probabilities, candidate):
    ranked = sorted(enumerate(probabilities), key=lambda item: (-item[1], item[0]))
    cumulative = 0.0
    for index, probability in ranked:
        cumulative += probability
        if index == candidate:
            return cumulative
    raise ValueError("candidate is out of range")


def calibrate_split_aps(probabilities, labels, alpha):
    scores = [aps_nonconformity(probs, label) for probs, label in zip(probabilities, labels)]
    return conformal_quantile(scores, alpha)


def calibrate_mondrian_aps(probabilities, labels, alpha, num_classes):
    global_threshold = calibrate_split_aps(probabilities, labels, alpha)
    thresholds = []
    for class_id in range(num_classes):
        scores = [aps_nonconformity(probs, label) for probs, label in zip(probabilities, labels) if label == class_id]
        thresholds.append(conformal_quantile(scores, alpha) if scores else global_threshold)
    return thresholds


def prediction_set(probabilities, threshold):
    if isinstance(threshold, list):
        return [index for index in range(len(probabilities)) if candidate_score(probabilities, index) <= threshold[index]]
    return [index for index, selected in enumerate(aps_prediction_set(probabilities, threshold)) if selected]


def normalized_entropy(probabilities):
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probabilities)
    return entropy / math.log(len(probabilities))


def shifted_threshold(base_threshold, calibration_probabilities, test_probabilities, gain=0.25):
    calibration_entropy = sum(normalized_entropy(p) for p in calibration_probabilities) / len(calibration_probabilities)
    test_entropy = sum(normalized_entropy(p) for p in test_probabilities) / len(test_probabilities)
    drift_score = max(0.0, min(1.0, test_entropy - calibration_entropy))
    return min(1.0, base_threshold + gain * drift_score), drift_score
