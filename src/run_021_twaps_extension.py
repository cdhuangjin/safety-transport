#!/usr/bin/env python3
"""Evaluate the isolated four-method transport-weighted APS extension."""

from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import yaml

from shift_cp.baselines import (
    bounded_mondrian_set,
    calibrate_transport_weighted_aps,
    fit_mondrian_thresholds,
)
from shift_cp.imagenet_crossdomain import deterministic_target_split
from shift_cp.methods import calibrate_split_aps, prediction_set
from shift_cp.shift_stratified_transport import fit_shift_stratified_transport_policy
from shift_cp.transport_conformal import unlabeled_score_proxy


SCHEMA = "021_twaps_extension_v1"
METHODS = ("global_aps", "mondrian_aps", "twaps", "safety_transport")
EXTENSION_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "05_运行记录" / "021_validation_extension_twaps"


def validate_output_path(path, output_root=EXTENSION_OUTPUT_ROOT, overwrite=False):
    """Allow new extension JSON only beneath its dedicated output directory."""
    output = Path(path).resolve()
    root = Path(output_root).resolve()
    components = [part.lower() for part in output.parts]
    if any(marker in component for component in components for marker in ("canonical", "frozen", "submission_5seed")):
        raise ValueError("frozen or canonical output paths are not permitted for this extension")
    try:
        output.relative_to(root)
    except ValueError as error:
        raise ValueError("output path must stay under the dedicated extension output root") from error
    if output.exists() and not overwrite:
        raise FileExistsError("output already exists; pass --overwrite to replace it")
    return output


def calibrate_twaps_threshold(source_probabilities, source_labels, adaptation_probabilities, alpha, histogram_bins):
    """Calibrate TW-APS solely through the independent baseline primitive."""
    return calibrate_transport_weighted_aps(
        source_probabilities, source_labels, adaptation_probabilities, alpha, histogram_bins,
    )


def aps_prediction_set_indices(probabilities, threshold):
    """Use the project APS primitive, including the class that crosses the threshold."""
    return prediction_set(probabilities, threshold)


def safety_prediction_set_indices(probabilities, threshold):
    """Apply a Safety-selected threshold with the project APS inclusion semantics."""
    return aps_prediction_set_indices(probabilities, threshold)


def _fixed_risk_bin_edges(source_probabilities, adaptation_probabilities, bins):
    """Build common evaluation-only risk bins; never use them to fit a method."""
    if bins < 1:
        raise ValueError("risk_bins must be positive")
    values = sorted(unlabeled_score_proxy(source_probabilities) + unlabeled_score_proxy(adaptation_probabilities))
    edges = [values[0]]
    for index in range(1, bins):
        edges.append(values[min(len(values) - 1, index * len(values) // bins)])
    edges.append(values[-1])
    return [float(value) for value in edges]


def _bucket(value, edges):
    return min(len(edges) - 2, max(0, bisect_right(edges, float(value)) - 1))


def _metrics(probabilities, labels, prediction_sets, risk_bin_edges):
    proxies = unlabeled_score_proxy(probabilities)
    buckets = [[] for _ in range(len(risk_bin_edges) - 1)]
    hits = []
    for label, prediction, proxy in zip(labels, prediction_sets, proxies):
        hit = int(int(label) in prediction)
        hits.append(hit)
        buckets[_bucket(proxy, risk_bin_edges)].append((hit, len(prediction)))
    return {
        "coverage": sum(hits) / len(hits),
        "mean_set_size": sum(map(len, prediction_sets)) / len(prediction_sets),
        "risk_bin_metrics": [
            {
                "bin": index,
                "count": len(items),
                "coverage": sum(hit for hit, _ in items) / len(items),
                "mean_set_size": sum(size for _, size in items) / len(items),
            }
            for index, items in enumerate(buckets) if items
        ],
    }


def _protocol_hash(
    output_schema, seed, adaptation_fraction, nominal_coverage, risk_bins,
    risk_bin_edges, histogram_bins, minimum_target_bin_count, distance_guard,
    safety_distance_fraction, safety_target_fraction, target_size, cache_id,
):
    protocol = {
        "schema": output_schema,
        "seed": int(seed),
        "adaptation_fraction": float(adaptation_fraction),
        "nominal_coverage": float(nominal_coverage),
        "risk_bins": int(risk_bins),
        "risk_bin_edges": risk_bin_edges,
        "twaps_histogram_bins": int(histogram_bins),
        "minimum_target_bin_count": int(minimum_target_bin_count),
        "safety_distance_guard": float(distance_guard),
        "safety_distance_fraction": float(safety_distance_fraction),
        "safety_target_fraction": float(safety_target_fraction),
        "target_size": int(target_size),
        "cache_id": cache_id,
        "methods": METHODS,
    }
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def evaluate_cached_protocol(
    source_probabilities, source_labels, target_probabilities, target_labels, seed,
    adaptation_fraction, nominal_coverage, risk_bins, histogram_bins=20,
    dataset="validation_extension", condition="cached_target", severity=1,
    minimum_target_bin_count=0, distance_guard=float("inf"),
    safety_distance_fraction=0.0, safety_target_fraction=0.0, cache_id=None,
    output_schema=SCHEMA,
):
    """Evaluate four methods with common evaluation bins and independent calibration policies.

    ``evaluation_risk_bin_edges`` are used only for comparable worst-bin metrics.
    Safety Transport retains its own ``calibration_proxy_edges`` for threshold fitting.
    """
    source_probabilities, source_labels = list(source_probabilities), list(source_labels)
    target_probabilities, target_labels = list(target_probabilities), list(target_labels)
    if not source_probabilities or len(source_probabilities) != len(source_labels):
        raise ValueError("source probabilities and labels must be aligned and non-empty")
    if len(target_probabilities) != len(target_labels):
        raise ValueError("target probabilities and labels must be aligned")
    if not 0.0 < nominal_coverage < 1.0:
        raise ValueError("nominal_coverage must be between zero and one")
    if cache_id is None:
        cache_id = hashlib.sha256(json.dumps({
            "source_probabilities": source_probabilities, "source_labels": source_labels,
            "target_probabilities": target_probabilities, "target_labels": target_labels,
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    adaptation_indices, evaluation_indices = deterministic_target_split(
        len(target_probabilities), adaptation_fraction, seed,
    )
    adaptation = [target_probabilities[index] for index in adaptation_indices]
    evaluation = [target_probabilities[index] for index in evaluation_indices]
    evaluation_labels = [target_labels[index] for index in evaluation_indices]
    alpha = 1.0 - nominal_coverage
    class_count = len(source_probabilities[0])
    evaluation_risk_bin_edges = _fixed_risk_bin_edges(source_probabilities, adaptation, risk_bins)

    global_threshold = calibrate_split_aps(source_probabilities, source_labels, alpha)
    mondrian_thresholds = fit_mondrian_thresholds(source_probabilities, source_labels, alpha, class_count)
    twaps = calibrate_twaps_threshold(source_probabilities, source_labels, adaptation, alpha, histogram_bins)
    safety_policy = fit_shift_stratified_transport_policy(
        source_probabilities, source_labels, adaptation, alpha, bins=risk_bins,
        distance_guard=distance_guard, transport_bins=10, proxy_mode="model",
        minimum_target_bin_count=minimum_target_bin_count,
        safety_distance_fraction=safety_distance_fraction,
        safety_target_fraction=safety_target_fraction,
    )
    safety_proxies = unlabeled_score_proxy(evaluation)
    safety_sets = [
        safety_prediction_set_indices(
            row, safety_policy["thresholds"][_bucket(proxy, safety_policy["proxy_edges"])],
        )
        for row, proxy in zip(evaluation, safety_proxies)
    ]
    method_metrics = {
        "global_aps": _metrics(evaluation, evaluation_labels, [aps_prediction_set_indices(row, global_threshold) for row in evaluation], evaluation_risk_bin_edges),
        "mondrian_aps": _metrics(evaluation, evaluation_labels, [bounded_mondrian_set(row, mondrian_thresholds, class_count) for row in evaluation], evaluation_risk_bin_edges),
        "twaps": _metrics(evaluation, evaluation_labels, [aps_prediction_set_indices(row, twaps["threshold"]) for row in evaluation], evaluation_risk_bin_edges),
        "safety_transport": _metrics(evaluation, evaluation_labels, safety_sets, evaluation_risk_bin_edges),
    }
    split_id = hashlib.sha256(json.dumps({"seed": seed, "adaptation_indices": adaptation_indices}, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    protocol_hash = _protocol_hash(
        output_schema, seed, adaptation_fraction, nominal_coverage, risk_bins,
        evaluation_risk_bin_edges, histogram_bins, minimum_target_bin_count,
        distance_guard, safety_distance_fraction, safety_target_fraction,
        len(target_probabilities), cache_id,
    )
    rows = [
        {
            "schema": output_schema, "dataset": dataset, "condition": condition, "severity": severity,
            "seed": seed, "split_id": split_id, "method": method, "protocol_hash": protocol_hash,
            "evaluation_risk_bin_edges": evaluation_risk_bin_edges, **method_metrics[method],
            **({"calibration_proxy_edges": safety_policy["proxy_edges"]} if method == "safety_transport" else {}),
        }
        for method in METHODS
    ]
    return {
        "schema": output_schema, "protocol_hash": protocol_hash, "seed": seed, "split_id": split_id,
        "evaluation_risk_bin_edges": evaluation_risk_bin_edges,
        "independent_unit": "target_example",
        "cache_id": cache_id,
        "safety_settings": {
            "distance_guard": distance_guard,
            "minimum_target_bin_count": minimum_target_bin_count,
            "safety_distance_fraction": safety_distance_fraction,
            "safety_target_fraction": safety_target_fraction,
        },
        "role_sizes": {"source": len(source_labels), "adaptation": len(adaptation), "evaluation": len(evaluation_labels)},
        "method_diagnostics": {
            "twaps": twaps,
            "safety_transport": {"calibration_proxy_edges": safety_policy["proxy_edges"]},
        },
        "rows": rows,
    }


def _load_cache(path):
    values = np.load(path)
    return values["probabilities"].tolist(), values["labels"].astype(int).tolist()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--target-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    source_probabilities, source_labels = _load_cache(args.source_cache)
    target_probabilities, target_labels = _load_cache(args.target_cache)
    result = evaluate_cached_protocol(
        source_probabilities, source_labels, target_probabilities, target_labels, args.seed,
        config["adaptation_fractions"][-1], config["nominal_coverage"], config["risk_bins"][1],
        config["transport_weighted_aps"]["histogram_bins"],
        minimum_target_bin_count=config["minimum_target_bin_count"],
        distance_guard=config["safety_transport"]["distance_guard"],
        safety_distance_fraction=config["safety_transport"]["safety_distance_fraction"],
        safety_target_fraction=config["safety_transport"]["safety_target_fraction"],
        cache_id={"source": _file_sha256(args.source_cache), "target": _file_sha256(args.target_cache)},
        output_schema=config["twaps_output_schema"],
    )
    output = validate_output_path(args.output, overwrite=args.overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
