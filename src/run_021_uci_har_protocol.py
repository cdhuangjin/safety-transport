#!/usr/bin/env python3
"""Run a locked cross-subject non-image UCI-HAR protocol for project 021."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from shift_cp.baselines import bounded_mondrian_set, fit_mondrian_thresholds
from shift_cp.methods import calibrate_split_aps
from shift_cp.ot_reweighted_conformal import fit_ot_reweighted_conformal, probability_threshold_prediction_set
from shift_cp.shift_stratified_transport import _bucket, _proxy, evaluate_shift_stratified_transport_policy, fit_shift_stratified_transport_policy
from shift_cp.transport_runtime import _bounded_set


def subject_group_masks(subjects, source_subjects, target_subjects):
    source_set, target_set = set(source_subjects), set(target_subjects)
    if source_set & target_set:
        raise ValueError("source and target subjects overlap")
    return [int(subject) in source_set for subject in subjects], [int(subject) in target_set for subject in subjects]


def _load_split(root: Path, split: str):
    import numpy as np
    features = np.loadtxt(root / split / f"X_{split}.txt")
    labels = np.loadtxt(root / split / f"y_{split}.txt", dtype=int) - 1
    subjects = np.loadtxt(root / split / f"subject_{split}.txt", dtype=int)
    return features, labels, subjects


def load_har(root: Path):
    import numpy as np
    train, test = _load_split(root, "train"), _load_split(root, "test")
    return tuple(np.concatenate([train[index], test[index]]) for index in range(3))


def fixed_metrics(probabilities, labels, prediction_sets, proxies, edges):
    hits = [int(label) in prediction for label, prediction in zip(labels, prediction_sets)]
    bins = [[] for _ in range(len(edges) - 1)]
    for hit, prediction, proxy in zip(hits, prediction_sets, proxies):
        bins[_bucket(proxy, edges)].append((hit, len(prediction)))
    return {"coverage": sum(hits) / len(hits), "mean_set_size": sum(map(len, prediction_sets)) / len(prediction_sets), "risk_bin_metrics": [
        {"bin": index, "count": len(items), "coverage": sum(item[0] for item in items) / len(items), "mean_set_size": sum(item[1] for item in items) / len(items)}
        for index, items in enumerate(bins) if items]}


def row_with_primary_endpoint(metrics):
    metrics = dict(metrics)
    metrics["worst_risk_bin_coverage"] = min(item["coverage"] for item in metrics["risk_bin_metrics"])
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    features, labels, subjects = load_har(args.data_root / "UCI HAR Dataset")
    source_mask, _ = subject_group_masks(subjects, config["source_subjects"], [])
    source_x, source_y = features[source_mask], labels[source_mask]
    train_x, calibration_x, train_y, calibration_y = train_test_split(source_x, source_y, test_size=float(config["source_calibration_fraction"]), stratify=source_y, random_state=int(config["random_seed"]))
    model = RandomForestClassifier(n_estimators=int(config["classifier"]["n_estimators"]), max_features=config["classifier"]["max_features"], n_jobs=-1, random_state=int(config["random_seed"]))
    model.fit(train_x, train_y)
    source_probabilities = model.predict_proba(calibration_x).tolist()
    alpha, classes = 1.0 - float(config["nominal_coverage"]), 6
    global_threshold = calibrate_split_aps(source_probabilities, calibration_y.tolist(), alpha)
    mondrian_thresholds = fit_mondrian_thresholds(source_probabilities, calibration_y.tolist(), alpha, classes)
    ot_config = config.get("ot_baseline", {})
    ot_source_n = int(ot_config.get("max_source_calibration", 300))
    ot_target_n = int(ot_config.get("max_target_adaptation", 300))
    ot_steps = int(ot_config.get("optimization_steps", 1000))
    ot_learning_rate = float(ot_config.get("learning_rate", 0.01))
    ot_grid_size = int(ot_config.get("grid_size", 256))
    rows, diagnostics = [], []
    for group_index, group in enumerate(config["target_subject_groups"], start=1):
        _, target_mask = subject_group_masks(subjects, config["source_subjects"], group)
        target_x, target_y = features[target_mask], labels[target_mask]
        adaptation_x, evaluation_x, adaptation_y, evaluation_y = train_test_split(target_x, target_y, test_size=1.0-float(config["adaptation_fraction"]), stratify=target_y, random_state=int(config["random_seed"])+group_index)
        adaptation, evaluation = model.predict_proba(adaptation_x).tolist(), model.predict_proba(evaluation_x).tolist()
        ot = fit_ot_reweighted_conformal(
            source_probabilities[:ot_source_n], calibration_y.tolist()[:ot_source_n], adaptation[:ot_target_n], alpha,
            steps=ot_steps, learning_rate=ot_learning_rate, grid_size=ot_grid_size,
        )
        policy = fit_shift_stratified_transport_policy(source_probabilities, calibration_y.tolist(), adaptation, alpha, bins=int(config["risk_bins"]), distance_guard=float(config["distance_guard"]), transport_bins=10, proxy_mode="fused", minimum_target_bin_count=int(config["minimum_target_bin_count"]), safety_distance_fraction=float(config["safety_distance_fraction"]), safety_target_fraction=float(config["safety_target_fraction"]), bin_edge_source="source_target", fallback_mode=config.get("fallback_mode", "hard"))
        proxies, edges = _proxy(evaluation, "fused"), policy["proxy_edges"]
        metrics = {"global_aps": fixed_metrics(evaluation, evaluation_y.tolist(), [_bounded_set(row, global_threshold, classes) for row in evaluation], proxies, edges), "mondrian": fixed_metrics(evaluation, evaluation_y.tolist(), [bounded_mondrian_set(row, mondrian_thresholds, classes) for row in evaluation], proxies, edges), "ot_reweighted": fixed_metrics(evaluation, evaluation_y.tolist(), [probability_threshold_prediction_set(row, ot["probability_threshold"]) for row in evaluation], proxies, edges), "safety": evaluate_shift_stratified_transport_policy(evaluation, evaluation_y.tolist(), policy, classes)}
        condition = f"subjects-{'-'.join(map(str, group))}"
        for method, value in metrics.items():
            rows.append({"dataset": "UCI-HAR", "corruption": condition, "severity": 1, "seed": group_index, "method": method, **row_with_primary_endpoint(value)})
        diagnostics.append({"target_subjects": group, "target_adaptation_n": len(adaptation), "target_evaluation_n": len(evaluation), "policy": policy, "ot": {key: value for key, value in ot.items() if key != "weights"}, "ot_source_calibration_n": min(len(source_probabilities), ot_source_n), "ot_target_adaptation_n": min(len(adaptation), ot_target_n)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"status": "evaluated", "schema": "021_uci_har_cross_subject_ot_v2", "config": config, "rows": rows, "policy_diagnostics": diagnostics}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
