"""Build labeled development examples for coverage-gap regressors."""

from .coverage_gap_model import build_batch_features
from .coverage_gap_model import CoverageGapModel
from .risk_control import choose_budget_from_gap


def build_gap_examples(records, k, nominal_coverage):
    if not 0.0 < nominal_coverage <= 1.0:
        raise ValueError("nominal_coverage must be in (0, 1]")
    examples = []
    for record in records:
        required = ("batch_id", "probabilities", "calibration_probabilities", "base_sets",
                    "calibration_sets", "labels", "prediction_sets_by_k")
        if any(key not in record for key in required):
            raise ValueError("each record is missing a required field")
        prediction_sets = record["prediction_sets_by_k"].get(k)
        if prediction_sets is None:
            raise ValueError(f"record {record['batch_id']} is missing prediction sets for K={k}")
        labels = list(record["labels"])
        if len(prediction_sets) != len(labels) or not labels:
            raise ValueError("prediction sets and labels must be non-empty and aligned")
        covered = sum(label in prediction_set for prediction_set, label in zip(prediction_sets, labels))
        coverage = covered / len(labels)
        examples.append({
            "batch_id": record["batch_id"],
            "features": build_batch_features(
                record["probabilities"], record["calibration_probabilities"],
                record["base_sets"], record["calibration_sets"],
            ),
            "coverage": coverage,
            "coverage_gap": nominal_coverage - coverage,
        })
    if not examples:
        raise ValueError("records must not be empty")
    return examples


def split_gap_examples(examples, roles):
    fit_ids = set(roles["fit_batches"])
    calibration_ids = set(roles["calibration_batches"])
    if fit_ids & calibration_ids:
        raise ValueError("fit and calibration batches must be disjoint")
    fit = [example for example in examples if example["batch_id"] in fit_ids]
    calibration = [example for example in examples if example["batch_id"] in calibration_ids]
    if len(fit) != len(fit_ids) or len(calibration) != len(calibration_ids):
        raise ValueError("roles reference missing examples")
    if not fit or not calibration:
        raise ValueError("fit and calibration examples must both be non-empty")
    return fit, calibration


def fit_coverage_gap_models(records, roles, allowed_budgets, nominal_coverage, alpha=0.1, seed=5):
    models = {}
    for k in sorted(set(allowed_budgets)):
        examples = build_gap_examples(records, k, nominal_coverage)
        fit, calibration = split_gap_examples(examples, roles)
        models[k] = CoverageGapModel(k=k, alpha=alpha, seed=seed).fit(
            [row["features"] for row in fit], [row["coverage_gap"] for row in fit],
            [row["features"] for row in calibration], [row["coverage_gap"] for row in calibration],
        )
    return models


def predict_budget(models, record, risk_budget):
    upper_gap_by_k = {}
    features = build_batch_features(
        record["probabilities"], record["calibration_probabilities"],
        record["base_sets"], record["calibration_sets"],
    )
    for k, model in models.items():
        upper_gap_by_k[k] = model.predict_upper([features])[0]
    selected = choose_budget_from_gap(upper_gap_by_k, risk_budget, sorted(models))
    return selected, upper_gap_by_k
