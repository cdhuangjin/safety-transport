#!/usr/bin/env python3
"""Run a tiny dependency-free pipeline preflight before renting a GPU."""

import json

from shift_cp.conformal import aps_nonconformity, aps_prediction_set, conformal_quantile
from shift_cp.evaluation import evaluate_prediction_sets


def main():
    probabilities = [
        ([0.80, 0.15, 0.05], 0),
        ([0.55, 0.35, 0.10], 1),
        ([0.10, 0.20, 0.70], 2),
        ([0.45, 0.40, 0.15], 0),
        ([0.20, 0.65, 0.15], 1),
        ([0.30, 0.25, 0.45], 2),
        ([0.70, 0.20, 0.10], 0),
        ([0.25, 0.60, 0.15], 1),
        ([0.40, 0.20, 0.40], 2),
        ([0.50, 0.30, 0.20], 1),
        ([0.15, 0.25, 0.60], 2),
        ([0.65, 0.25, 0.10], 0),
    ]
    calibration = probabilities[:6]
    evaluation = probabilities[6:]
    alpha = 0.10

    calibration_scores = [aps_nonconformity(probs, label) for probs, label in calibration]
    threshold = conformal_quantile(calibration_scores, alpha)
    sets = [
        [index for index, selected in enumerate(aps_prediction_set(probs, threshold)) if selected]
        for probs, _ in evaluation
    ]
    labels = [label for _, label in evaluation]
    confidences = [max(probs) for probs, _ in evaluation]
    metrics = evaluate_prediction_sets(sets, labels, confidences, 1 - alpha)
    result = {
        "status": "ok",
        "calibration_examples": len(calibration),
        "evaluation_examples": len(evaluation),
        "aps_threshold": threshold,
        "metrics": metrics,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
