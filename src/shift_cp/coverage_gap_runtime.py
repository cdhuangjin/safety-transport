"""Runtime batching helpers for the optional coverage-gap method."""

from .coverage_gap_model import build_batch_features
from .methods import prediction_set


def _top_k_prediction_set(probabilities, threshold, k):
    values = prediction_set(probabilities, threshold)
    if len(values) <= k:
        return values
    return sorted(values, key=lambda index: (-probabilities[index], index))[:k]


def make_condition_records(
    probabilities, labels, calibration_probabilities, calibration_sets,
    split_threshold, allowed_budgets, batch_size=256, batch_prefix="condition",
):
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("probabilities and labels must be non-empty and aligned")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    budgets = sorted(set(allowed_budgets))
    if not budgets or any(k < 1 for k in budgets):
        raise ValueError("allowed_budgets must contain positive values")
    records = []
    for start in range(0, len(probabilities), batch_size):
        stop = min(start + batch_size, len(probabilities))
        batch_probabilities = probabilities[start:stop]
        batch_labels = labels[start:stop]
        base_sets = [prediction_set(row, split_threshold) for row in batch_probabilities]
        records.append({
            "batch_id": f"{batch_prefix}-{start // batch_size:03d}",
            "probabilities": batch_probabilities,
            "calibration_probabilities": calibration_probabilities,
            "base_sets": base_sets,
            "calibration_sets": calibration_sets,
            "labels": batch_labels,
            "prediction_sets_by_k": {
                k: [_top_k_prediction_set(row, split_threshold, k) for row in batch_probabilities]
                for k in budgets
            },
        })
    return records
