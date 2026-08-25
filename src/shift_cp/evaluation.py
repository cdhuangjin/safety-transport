"""Small, dependency-free evaluation helpers for the first-round protocol."""

from collections import defaultdict

from .metrics import risk_coverage_auc


def evaluate_prediction_sets(
    prediction_sets, labels, confidences, nominal_coverage
):
    sets = [list(values) for values in prediction_sets]
    labels = list(labels)
    confidences = list(confidences)
    if not (len(sets) == len(labels) == len(confidences)):
        raise ValueError("prediction_sets, labels, and confidences must align")
    if not sets:
        raise ValueError("at least one prediction set is required")

    covered = [int(label in values) for values, label in zip(sets, labels)]
    sizes = [len(values) for values in sets]
    return {
        "coverage": sum(covered) / len(covered),
        "mean_set_size": sum(sizes) / len(sizes),
        "coverage_deviation": abs(sum(covered) / len(covered) - nominal_coverage),
        "risk_coverage_auc": risk_coverage_auc(covered, confidences),
    }


def summarize_records(records, group_keys=("method", "condition")):
    groups = defaultdict(list)
    for record in records:
        key = tuple(record[key_name] for key_name in group_keys)
        groups[key].append(record)

    summaries = []
    for key in sorted(groups):
        values = groups[key]
        summary = {key_name: key_value for key_name, key_value in zip(group_keys, key)}
        summary["n"] = len(values)
        for metric in ("coverage", "mean_set_size", "coverage_deviation", "risk_coverage_auc"):
            metric_values = [row[metric] for row in values if metric in row]
            if metric_values:
                summary[f"{metric}_mean"] = sum(metric_values) / len(metric_values)
        summaries.append(summary)
    return summaries
