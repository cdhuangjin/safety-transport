"""Batch records and frozen runtime policy for direct event-risk control."""

from .coverage_gap_model import build_batch_features
from .event_risk_control import (
    calibrate_event_threshold_details,
    choose_event_budget,
    coverage_gap_event,
    fit_feature_scaler,
    risk_score,
)


def make_condition_records(
    probabilities, labels, calibration_probabilities, calibration_sets,
    base_sets, prediction_sets_by_k, batch_size=64, batch_prefix="condition",
    include_labels=True,
):
    if not probabilities or len(probabilities) != (len(labels) if labels is not None else len(probabilities)):
        raise ValueError("probabilities and labels must be aligned and non-empty")
    if include_labels and labels is None:
        raise ValueError("development records require labels")
    if not include_labels and labels is not None:
        raise ValueError("target records must not receive labels")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    budgets = sorted(prediction_sets_by_k)
    if not budgets or any(k < 1 for k in budgets):
        raise ValueError("prediction_sets_by_k must contain positive K values")
    if len(base_sets) != len(probabilities):
        raise ValueError("base_sets must align with probabilities")
    records = []
    for start in range(0, len(probabilities), batch_size):
        stop = min(start + batch_size, len(probabilities))
        batch_probabilities = probabilities[start:stop]
        batch_base_sets = base_sets[start:stop]
        batch_prediction_sets = {
            k: prediction_sets_by_k[k][start:stop] for k in budgets
        }
        record = {
            "batch_id": f"{batch_prefix}-{start // batch_size:03d}",
            "features": build_batch_features(
                batch_probabilities, calibration_probabilities,
                batch_base_sets, calibration_sets,
            ),
            "base_set_size_mean": sum(map(len, batch_base_sets)) / len(batch_base_sets),
            "prediction_sets_by_k": batch_prediction_sets,
        }
        if include_labels:
            record["labels"] = labels[start:stop]
        records.append(record)
    return records


def _get_roles(records, fit_ids, calibration_ids):
    fit_ids, calibration_ids = set(fit_ids), set(calibration_ids)
    if not fit_ids or not calibration_ids or fit_ids & calibration_ids:
        raise ValueError("fit and calibration batch IDs must be non-empty and disjoint")
    by_id = {record["batch_id"]: record for record in records}
    if not fit_ids <= by_id.keys() or not calibration_ids <= by_id.keys():
        raise ValueError("roles reference missing batch IDs")
    return [by_id[batch_id] for batch_id in sorted(fit_ids)], [by_id[batch_id] for batch_id in sorted(calibration_ids)]


def fit_event_policy(records, fit_ids, calibration_ids, allowed_budgets, nominal_coverage, risk_budget, delta):
    fit_records, calibration_records = _get_roles(records, fit_ids, calibration_ids)
    if any("labels" not in record for record in calibration_records):
        raise ValueError("calibration records must contain labels")
    scaler = fit_feature_scaler([record["features"] for record in fit_records])
    thresholds = {}
    threshold_risks = {}
    for k in sorted(set(allowed_budgets)):
        scores, events = [], []
        for record in calibration_records:
            score = risk_score(record["features"], scaler, k, record["base_set_size_mean"])
            labels = record["labels"]
            sets = record["prediction_sets_by_k"][k]
            coverage = sum(label in values for values, label in zip(sets, labels)) / len(labels)
            scores.append(score)
            events.append(coverage_gap_event(nominal_coverage, coverage, risk_budget))
        details = calibrate_event_threshold_details(scores, events, delta)
        thresholds[k] = details["threshold"]
        threshold_risks[k] = details["upper_risk"]
    return {
        "feature_version": scaler["feature_version"],
        "scaler": scaler,
        "thresholds": thresholds,
        "threshold_risks": threshold_risks,
        "risk_budget": risk_budget,
        "delta": delta,
        "allowed_budgets": sorted(set(allowed_budgets)),
    }


def predict_event_policy(policy, record):
    if "labels" in record:
        raise ValueError("target prediction must not receive labels")
    score_threshold_by_k = {}
    scores = {}
    for k in policy["allowed_budgets"]:
        score = risk_score(record["features"], policy["scaler"], k, record["base_set_size_mean"])
        scores[k] = score
        score_threshold_by_k[k] = (score, policy["thresholds"][k])
    selected = choose_event_budget(score_threshold_by_k, policy["delta"])
    return {
        "selected_budget": selected,
        "scores": scores,
        "thresholds": dict(policy["thresholds"]),
        "threshold_risks": dict(policy["threshold_risks"]),
    }
