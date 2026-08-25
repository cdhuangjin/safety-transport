"""Small dependency-free metrics used by the first smoke test."""

from math import isfinite


def _check_non_empty(values, name):
    if not values:
        raise ValueError(f"{name} must not be empty")


def coverage_deviation(prediction_sets, labels, nominal=0.90):
    """Return absolute empirical coverage deviation from ``nominal``."""
    _check_non_empty(prediction_sets, "prediction_sets")
    if len(prediction_sets) != len(labels):
        raise ValueError("prediction_sets and labels must have the same length")
    if not 0.0 < nominal < 1.0:
        raise ValueError("nominal must be between 0 and 1")

    covered = 0
    for prediction_set, label in zip(prediction_sets, labels):
        if label < 0 or label >= len(prediction_set):
            raise ValueError("label is outside the prediction-set width")
        covered += bool(prediction_set[label])
    empirical_coverage = covered / len(labels)
    return abs(empirical_coverage - nominal)


def mean_set_size(prediction_sets):
    """Return the mean number of selected labels per prediction set."""
    _check_non_empty(prediction_sets, "prediction_sets")
    return sum(sum(bool(value) for value in row) for row in prediction_sets) / len(prediction_sets)


def selective_prediction_metrics(prediction_sets, labels, abstained):
    """Report total and served-only metrics while counting abstentions as uncovered."""
    if not (len(prediction_sets) == len(labels) == len(abstained)):
        raise ValueError("prediction_sets, labels, and abstained must have equal lengths")
    if not labels:
        raise ValueError("labels must not be empty")

    served_indices = [index for index, flag in enumerate(abstained) if not flag]
    total_hits = sum(
        (not abstained[index]) and labels[index] in prediction_sets[index]
        for index in range(len(labels))
    )
    served_hits = sum(labels[index] in prediction_sets[index] for index in served_indices)
    abstention_count = sum(bool(flag) for flag in abstained)
    return {
        "total_coverage": total_hits / len(labels),
        "service_coverage": served_hits / len(served_indices) if served_indices else 0.0,
        "abstention_rate": abstention_count / len(labels),
        "service_mean_set_size": (
            sum(len(prediction_sets[index]) for index in served_indices) / len(served_indices)
            if served_indices else 0.0
        ),
        "abstention_count": abstention_count,
    }


def risk_coverage_auc(correctness, confidence):
    """Approximate risk-coverage AUC after ranking by confidence."""
    _check_non_empty(correctness, "correctness")
    if len(correctness) != len(confidence):
        raise ValueError("correctness and confidence must have the same length")
    if any(value not in (0, 1, True, False) for value in correctness):
        raise ValueError("correctness values must be binary")
    if any(not isfinite(float(value)) for value in confidence):
        raise ValueError("confidence values must be finite")

    ranked = sorted(zip(confidence, correctness), key=lambda pair: pair[0], reverse=True)
    cumulative_errors = 0
    total = len(ranked)
    auc = 0.0
    previous_risk = 0.0
    previous_coverage = 0.0
    for index, (_, is_correct) in enumerate(ranked, start=1):
        cumulative_errors += int(not bool(is_correct))
        coverage = index / total
        risk = cumulative_errors / index
        auc += (coverage - previous_coverage) * (risk + previous_risk) / 2.0
        previous_coverage = coverage
        previous_risk = risk
    return auc
