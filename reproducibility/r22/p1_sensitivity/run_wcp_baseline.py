"""Estimated density-ratio weighted APS baseline on the C100-C holdout."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_sensitivity import (
    ALPHA, OUT, candidate_scores, evaluate, fit_policy, materials_root, normalized,
    proxy_values, sha256, sorted_cumulative,
)


BASE_CONFIG = {"guard": 0.125, "bins": 4, "min_count": 50, "adapt_fraction": 0.25,
               "proxy": "combined", "distance": "wasserstein"}


def domain_features(probabilities: np.ndarray) -> np.ndarray:
    return np.log(np.clip(normalized(probabilities), 1e-8, 1.0))


def posterior_ratio(model, probabilities: np.ndarray, n_source: int, n_target: int) -> np.ndarray:
    p_target = model.predict_proba(domain_features(probabilities))[:, 1]
    p_target = np.clip(p_target, 1e-6, 1.0 - 1e-6)
    return (p_target / (1.0 - p_target)) * (n_source / n_target)


def weighted_thresholds(cal_scores: np.ndarray, cal_weights: np.ndarray,
                        test_weights: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    order = np.argsort(cal_scores, kind="stable")
    scores = cal_scores[order]
    cumulative_weights = np.cumsum(cal_weights[order], dtype=np.float64)
    total_calibration_weight = cumulative_weights[-1]
    target_mass = (1.0 - alpha) * (total_calibration_weight + test_weights)
    ranks = np.searchsorted(cumulative_weights, target_mass, side="left")
    result = np.full(len(test_weights), np.inf, dtype=np.float64)
    valid = ranks < len(scores)
    result[valid] = scores[ranks[valid]]
    return result


def metrics_from_arrays(probabilities, hits, sizes, bins):
    bin_rows = []
    for group in np.unique(bins):
        selected = bins == group
        bin_rows.append({"bin": int(group), "n": int(selected.sum()),
                         "coverage": float(hits[selected].mean()),
                         "mean_set_size": float(sizes[selected].mean())})
    return {"coverage": float(hits.mean()),
            "worst_bin_coverage": min(row["coverage"] for row in bin_rows),
            "mean_set_size": float(sizes.mean()),
            "full_set_rate": float(np.mean(sizes == probabilities.shape[1])),
            "evaluable_bins": len(bin_rows), "risk_bin_metrics": bin_rows}


def evaluate_weighted(probabilities, labels, cumulative, scores, bins, thresholds):
    hits = scores <= thresholds
    sizes = np.sum(cumulative <= thresholds[:, None], axis=1).astype(np.int16)
    full = np.isinf(thresholds) | (thresholds >= 1.0)
    hits[full] = True
    sizes[full] = probabilities.shape[1]
    return metrics_from_arrays(probabilities, hits, sizes, bins), hits.astype(np.uint8), sizes


def cluster_bootstrap(records, metric, field):
    families = sorted({row["family"] for row in records})
    diffs = []
    for family in families:
        cells = [row for row in records if row["family"] == family]
        diffs.append(float(np.mean([row["metrics"]["safety"][metric] - row["metrics"][field][metric] for row in cells])))
    values = np.asarray(diffs)
    rng = np.random.default_rng(20260926)
    draw_indices = rng.integers(0, len(families), size=(50000, len(families)))
    bootstrap = values[draw_indices].mean(axis=1)
    return {"families": families, "family_equal_difference": float(values.mean()),
            "95pct_family_cluster_bootstrap_ci": [float(v) for v in np.quantile(bootstrap, [0.025, 0.975])],
            "unit": "corruption family; severities averaged within family"}


def main():
    root = materials_root() / "20260923_cifar100c_heldout_families" / "cache"
    with np.load(root / "source_seed5.npz") as archive:
        source_prob = np.asarray(archive["probabilities"])
        source_labels = np.asarray(archive["labels"], dtype=np.int64)
    source_domain_prob = source_prob[:2500]
    calibration_prob = source_prob[2500:]
    calibration_labels = source_labels[2500:]
    source_cal_scores = candidate_scores(calibration_prob, calibration_labels)
    source_proxy = proxy_values(calibration_prob, "combined")
    output_records = []
    traces = {}

    for target_path in sorted(root.glob("*.npz")):
        if target_path.name == "source_seed5.npz":
            continue
        condition = target_path.stem
        family, severity_text = condition.rsplit("_s", 1)
        with np.load(target_path) as archive:
            target_prob = np.asarray(archive["probabilities"])
            target_labels = np.asarray(archive["labels"], dtype=np.int64)
        adapt_prob = target_prob[:2500]
        eval_prob = target_prob[5000:]
        eval_labels = target_labels[5000:]

        x_domain = np.concatenate((domain_features(source_domain_prob), domain_features(adapt_prob)), axis=0)
        domain_labels = np.concatenate((np.zeros(len(source_domain_prob), dtype=np.int8),
                                        np.ones(len(adapt_prob), dtype=np.int8)))
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"))
        model.fit(x_domain, domain_labels)
        cal_weights = posterior_ratio(model, calibration_prob, len(source_domain_prob), len(adapt_prob))
        eval_weights = posterior_ratio(model, eval_prob, len(source_domain_prob), len(adapt_prob))
        wcp_q = weighted_thresholds(source_cal_scores, cal_weights, eval_weights)

        target_proxy_adapt = proxy_values(adapt_prob, "combined")
        policy = fit_policy(source_cal_scores, source_proxy, target_proxy_adapt, BASE_CONFIG)
        eval_proxy = proxy_values(eval_prob, "combined")
        bins = np.searchsorted(np.asarray(policy["edges"]), eval_proxy, side="right") - 1
        bins = np.clip(bins, 0, policy["retained_bins"] - 1).astype(np.int16)
        q_global = policy["global_q"]
        cumulative = sorted_cumulative(eval_prob)
        eval_scores = candidate_scores(eval_prob, eval_labels)
        global_metrics, global_hit, global_size = evaluate(
            eval_prob, eval_labels, cumulative, eval_scores, bins,
            [q_global] * policy["retained_bins"])
        safety_metrics, safety_hit, safety_size = evaluate(
            eval_prob, eval_labels, cumulative, eval_scores, bins, policy["thresholds"])
        wcp_metrics, wcp_hit, wcp_size = evaluate_weighted(
            eval_prob, eval_labels, cumulative, eval_scores, bins, wcp_q)

        row = {
            "condition": condition, "family": family, "severity": int(severity_text),
            "policy": policy,
            "metrics": {"global_aps": global_metrics, "safety": safety_metrics, "weighted_aps": wcp_metrics},
            "density_ratio_diagnostics": {
                "calibration_weight_ess": float(cal_weights.sum() ** 2 / np.square(cal_weights).sum()),
                "evaluation_weight_median": float(np.median(eval_weights)),
                "evaluation_weight_q95": float(np.quantile(eval_weights, 0.95)),
                "evaluation_weight_q99": float(np.quantile(eval_weights, 0.99)),
                "evaluation_weight_max": float(eval_weights.max()),
                "infinite_threshold_rate": float(np.mean(np.isinf(wcp_q))),
            },
            "domain_classifier": "StandardScaler + LogisticRegression(C=1, max_iter=1000)",
            "input_sha256": sha256(target_path),
        }
        output_records.append(row)
        trace = f"{condition}"
        traces[f"{trace}__bins"] = bins
        traces[f"{trace}__global_hit"] = global_hit
        traces[f"{trace}__global_size"] = global_size
        traces[f"{trace}__safety_hit"] = safety_hit
        traces[f"{trace}__safety_size"] = safety_size
        traces[f"{trace}__weighted_aps_hit"] = wcp_hit
        traces[f"{trace}__weighted_aps_size"] = wcp_size

    output = OUT / "weighted_aps_baseline"
    output.mkdir(parents=True, exist_ok=True)
    (output / "weighted_aps_records.json").write_text(json.dumps(output_records, indent=2), encoding="utf-8")
    np.savez_compressed(output / "weighted_aps_per_example_traces.npz", **traces)
    summary = {
        "conditions": len(output_records),
        "coverage_difference_safety_minus_global": cluster_bootstrap(output_records, "worst_bin_coverage", "global_aps"),
        "coverage_difference_weighted_aps_minus_global": {
            **cluster_bootstrap(
                [{**row, "metrics": {**row["metrics"], "safety": row["metrics"]["weighted_aps"]}}
                 for row in output_records], "worst_bin_coverage", "global_aps"),
            "comparison": "weighted_aps_minus_global",
        },
        "set_size_difference_safety_minus_global": cluster_bootstrap(output_records, "mean_set_size", "global_aps"),
        "set_size_difference_weighted_aps_minus_global": {
            **cluster_bootstrap(
                [{**row, "metrics": {**row["metrics"], "safety": row["metrics"]["weighted_aps"]}}
                 for row in output_records], "mean_set_size", "global_aps"),
            "comparison": "weighted_aps_minus_global",
        },
        "mean": {
            method: {metric: float(np.mean([row["metrics"][method][metric] for row in output_records]))
                     for metric in ("coverage", "worst_bin_coverage", "mean_set_size", "full_set_rate")}
            for method in ("global_aps", "safety", "weighted_aps")
        },
        "mean_calibration_weight_ess": float(np.mean([row["density_ratio_diagnostics"]["calibration_weight_ess"] for row in output_records])),
        "mean_infinite_threshold_rate": float(np.mean([row["density_ratio_diagnostics"]["infinite_threshold_rate"] for row in output_records])),
    }
    (output / "weighted_aps_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {
        "protocol_sha256": sha256(Path(__file__).with_name("p1_sensitivity_protocol.md")),
        "code_sha256": sha256(Path(__file__)),
        "records_sha256": sha256(output / "weighted_aps_records.json"),
        "traces_sha256": sha256(output / "weighted_aps_per_example_traces.npz"),
        "source_cache_sha256": sha256(root / "source_seed5.npz"),
        "conditions": len(output_records),
        "calibration_labels": len(calibration_labels),
        "domain_source_examples": len(source_domain_prob),
        "target_adaptation_examples": 2500,
        "evaluation_examples_per_condition": 5000,
    }
    (output / "weighted_aps_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
