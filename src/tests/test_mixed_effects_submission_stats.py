import pytest

import math
import json
from pathlib import Path

from mixed_effects_submission_stats import extract_safety_mondrian_deltas, fit_random_intercept


def test_extract_safety_mondrian_deltas_requires_matched_methods():
    with pytest.raises(ValueError, match="missing safety or mondrian"):
        extract_safety_mondrian_deltas([{
            "dataset": "CIFAR-10-C", "corruption": "fog", "severity": 1, "seed": 5,
            "method": "safety", "worst_risk_bin_coverage": 0.9,
        }])


def test_extract_safety_mondrian_deltas_preserves_corruption_cluster():
    rows = []
    for method, value in (("safety", 0.92), ("mondrian", 0.80)):
        rows.append({
            "dataset": "CIFAR-10-C", "corruption": "fog", "severity": 1, "seed": 5,
            "method": method, "worst_risk_bin_coverage": value,
        })
    delta = extract_safety_mondrian_deltas(rows)
    assert delta == [{"corruption": "fog", "severity": 1, "seed": 5, "delta": pytest.approx(0.12)}]


def test_mixed_model_rejects_nonfinite_boundary_solution():
    deltas = [
        {"corruption": "a", "severity": severity, "seed": 5, "delta": value}
        for severity, value in enumerate((0.10, 0.11, 0.12), start=1)
    ] + [
        {"corruption": "b", "severity": severity, "seed": 5, "delta": value}
        for severity, value in enumerate((0.20, 0.21, 0.22), start=1)
    ]
    summary = fit_random_intercept(deltas)
    assert summary["converged"] is True
    assert math.isfinite(summary["standard_error"])
    assert summary["intercept"] == pytest.approx(0.16, abs=0.03)


def test_frozen_cifar10c_model_has_finite_inference():
    root = Path(__file__).resolve().parents[2]
    rows = json.loads((root / "results" / "crossdomain_canonical_main_table_submission_5seed.json").read_text(encoding="utf-8"))["rows"]
    summary = fit_random_intercept(extract_safety_mondrian_deltas(rows))
    assert summary["intercept"] == pytest.approx(0.1332, abs=0.005)
    assert math.isfinite(summary["standard_error"])
    assert all(math.isfinite(value) for value in summary["ci95"])
