#!/usr/bin/env python3
"""Run the locked three-method CIFAR-100-C protocol for project 021."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from run_021_validation_extension import build_run_spec
from shift_cp.cifarc_manifest import validate_cifarc_root

METHOD_NAMES = {"global_aps": "global_aps", "mondrian_aps": "mondrian", "ot_reweighted": "ot_reweighted", "safety_transport": "safety"}


def filter_target_label_shift(probabilities, labels, modulo, remainder):
    """Select a predeclared target label subset for a synthetic label-shift stress test."""
    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be aligned")
    if modulo is None:
        return list(probabilities), list(labels)
    if modulo < 2 or not 0 <= remainder < modulo:
        raise ValueError("label-shift modulo and remainder are invalid")
    selected = [(row, label) for row, label in zip(probabilities, labels) if int(label) % modulo == remainder]
    if not selected:
        raise ValueError("label-shift selection produced no target examples")
    return [row for row, _ in selected], [int(label) for _, label in selected]


def _parse_distance_guard(value):
    if value.lower() in {"off", "none"}:
        return None
    return float(value)


def effective_distance_guard(distance_guard):
    """Convert extension guard-off metadata to a numeric no-op policy guard."""
    return float("inf") if distance_guard is None else distance_guard


def protocol_distance_guard(config):
    value = config.get("distance_guard", 0.10)
    if value is None or float(value) <= 0.0:
        raise ValueError("distance_guard must be positive")
    return float(value)


def _extension_settings(args, config):
    requested = any(value is not None for value in (
        args.run_id, args.bins, args.distance_guard, args.adaptation_fraction,
    ))
    if not requested:
        return 4, protocol_distance_guard(config), config["adaptation_fraction"], None
    if args.run_id is None:
        raise ValueError("--run-id is required with validation-extension controls")
    spec = build_run_spec(args.run_id)
    settings = {**spec["fixed"], **spec["changed"]}
    provided = {
        "risk_bins": args.bins,
        "distance_guard": args.distance_guard,
        "adaptation_fraction": args.adaptation_fraction,
    }
    for name, value in provided.items():
        if value is not None and value != settings[name]:
            raise ValueError(f"{name} does not match validation run {args.run_id}")
    return settings["risk_bins"], settings["distance_guard"], settings["adaptation_fraction"], spec


def normalize_method_rows(dataset, corruption, severity, seed, metrics):
    rows = []
    for source_name, method in METHOD_NAMES.items():
        value = metrics[source_name]
        risk_bins = value.get("risk_bin_metrics", [])
        rows.append({
            "dataset": dataset, "corruption": corruption, "severity": severity, "seed": seed,
            "method": method, "coverage": value["coverage"], "mean_set_size": value["mean_set_size"],
            "worst_risk_bin_coverage": min((item["coverage"] for item in risk_bins), default=value["coverage"]),
            "risk_bin_metrics": risk_bins,
        })
    return rows


def policy_diagnostics(corruption, severity, policy):
    """Expose the realized bins so sparse-bin ablations are auditable."""
    return {
        "corruption": corruption,
        "severity": severity,
        "realized_bins": policy["bins"],
        "adaptation_n": policy["transport_adaptation_n"],
        "target_bin_counts": policy["target_bin_counts"],
        "minimum_target_bin_count": policy["minimum_target_bin_count"],
        "bin_edge_source": policy.get("bin_edge_source", "source_target"),
        "proxy_mode": policy.get("proxy_mode", "fused"),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cifarc-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--bins", type=int)
    parser.add_argument("--distance-guard", type=_parse_distance_guard)
    parser.add_argument("--adaptation-fraction", type=float)
    parser.add_argument("--run-id")
    return parser.parse_args()


def main():
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bins, distance_guard, adaptation_fraction, extension = _extension_settings(args, config)
    corruptions, severities = config["corruptions"], config["severities"]
    minimum_bin_count = config["minimum_target_bin_count"]
    bin_edge_source = config.get("bin_edge_source", "source_target")
    proxy_mode = config.get("proxy_mode", "fused")
    label_shift = config.get("target_label_shift")
    if proxy_mode not in {"model", "fused"}:
        raise ValueError("proxy_mode must be model or fused")
    manifest = validate_cifarc_root(args.cifarc_root, corruptions, expected_classes=100)

    import torch
    from torch.utils.data import DataLoader
    from shift_cp.baselines import bounded_mondrian_set, fit_mondrian_thresholds
    from shift_cp.cifarc import CIFARCDataset
    from shift_cp.datasets import cifar_loaders
    from shift_cp.methods import calibrate_split_aps
    from shift_cp.model import build_resnet18
    from shift_cp.ot_reweighted_conformal import fit_ot_reweighted_conformal, probability_threshold_prediction_set
    from shift_cp.runtime import seed_everything, select_device
    from shift_cp.shift_stratified_transport import _bucket, _proxy, evaluate_shift_stratified_transport_policy, fit_shift_stratified_transport_policy
    from shift_cp.transport_runtime import _bounded_set
    from evaluate_transport_cifar10c import collect

    seed_everything(args.seed, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=100, pretrained=False, freeze_backbone=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False)["model"])
    calibration_loader = cifar_loaders(args.data_root, args.seed, "CIFAR100", args.batch_size, args.num_workers, None)["calibration"]
    source_probabilities, source_labels = collect(model, calibration_loader, device)
    alpha = 1.0 - config["nominal_coverage"]
    global_threshold = calibrate_split_aps(source_probabilities, source_labels, alpha)
    mondrian_thresholds = fit_mondrian_thresholds(source_probabilities, source_labels, alpha, 100)
    ot_config = config.get("ot_baseline", {})
    ot_source_n = int(ot_config.get("max_source_calibration", 300))
    ot_target_n = int(ot_config.get("max_target_adaptation", 300))
    ot_steps = int(ot_config.get("optimization_steps", 1000))
    ot_learning_rate = float(ot_config.get("learning_rate", 0.01))
    ot_grid_size = int(ot_config.get("grid_size", 256))
    rows, diagnostics, ot_diagnostics = [], [], []
    for corruption in corruptions:
        for severity in severities:
            loader = DataLoader(CIFARCDataset(args.cifarc_root, corruption, severity), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            probabilities, labels = collect(model, loader, device)
            split = max(1, min(len(probabilities) - 1, int(len(probabilities) * adaptation_fraction)))
            adaptation, adaptation_labels = probabilities[:split], labels[:split]
            evaluation, evaluation_labels = probabilities[split:], labels[split:]
            if label_shift is not None:
                modulo, remainder = int(label_shift["modulo"]), int(label_shift["remainder"])
                adaptation, adaptation_labels = filter_target_label_shift(adaptation, adaptation_labels, modulo, remainder)
                evaluation, evaluation_labels = filter_target_label_shift(evaluation, evaluation_labels, modulo, remainder)
            ot = fit_ot_reweighted_conformal(
                source_probabilities[:ot_source_n], source_labels[:ot_source_n], adaptation[:ot_target_n], alpha,
                steps=ot_steps, learning_rate=ot_learning_rate, grid_size=ot_grid_size,
            )
            safety_policy = fit_shift_stratified_transport_policy(
                source_probabilities, source_labels, adaptation, alpha, bins=bins,
                distance_guard=effective_distance_guard(distance_guard),
                transport_bins=10, proxy_mode=proxy_mode, minimum_target_bin_count=minimum_bin_count,
                safety_distance_fraction=config["safety_distance_fraction"], safety_target_fraction=config["safety_target_fraction"],
                bin_edge_source=bin_edge_source,
            )
            diagnostic = policy_diagnostics(corruption, severity, safety_policy)
            if label_shift is not None:
                diagnostic["target_label_shift"] = {"modulo": modulo, "remainder": remainder}
            diagnostics.append(diagnostic)
            safety = evaluate_shift_stratified_transport_policy(evaluation, evaluation_labels, safety_policy, 100)
            edges, proxies = safety_policy["proxy_edges"], _proxy(evaluation, proxy_mode)

            def fixed_metrics(prediction_sets):
                hits = [int(label) in prediction for label, prediction in zip(evaluation_labels, prediction_sets)]
                bins = [[] for _ in range(len(edges) - 1)]
                for hit, prediction, proxy in zip(hits, prediction_sets, proxies):
                    bins[_bucket(proxy, edges)].append((hit, len(prediction)))
                return {"coverage": sum(hits) / len(hits), "mean_set_size": sum(map(len, prediction_sets)) / len(prediction_sets), "risk_bin_metrics": [
                    {"bin": index, "count": len(items), "coverage": sum(item[0] for item in items) / len(items), "mean_set_size": sum(item[1] for item in items) / len(items)}
                    for index, items in enumerate(bins) if items
                ]}

            metrics = {
                "global_aps": fixed_metrics([_bounded_set(row, global_threshold, 100) for row in evaluation]),
                "mondrian_aps": fixed_metrics([bounded_mondrian_set(row, mondrian_thresholds, 100) for row in evaluation]),
                "ot_reweighted": fixed_metrics([probability_threshold_prediction_set(row, ot["probability_threshold"]) for row in evaluation]),
                "safety_transport": safety,
            }
            ot_diagnostics.append({
                "corruption": corruption, "severity": severity, "source_calibration_n": min(len(source_probabilities), ot_source_n),
                "target_adaptation_n": min(len(adaptation), ot_target_n), **{key: value for key, value in ot.items() if key != "weights"},
            })
            normalized = normalize_method_rows("CIFAR-100-C", corruption, severity, args.seed, metrics)
            for row in normalized:
                if row["coverage"] <= 0 or not row["risk_bin_metrics"]:
                    raise RuntimeError(f"invalid metrics for {corruption} severity {severity} {row['method']}")
                if min(item["count"] for item in row["risk_bin_metrics"]) < minimum_bin_count:
                    raise RuntimeError(f"undersized risk bin for {corruption} severity {severity} {row['method']}")
            rows.extend(normalized)
            print(json.dumps(normalized, ensure_ascii=False))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "evaluated", "schema": "021_crossdomain_ot_v2", "seed": args.seed, "manifest": manifest, "policy_diagnostics": diagnostics, "ot_diagnostics": ot_diagnostics, "rows": rows}
    if extension is not None:
        result.update(extension)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
