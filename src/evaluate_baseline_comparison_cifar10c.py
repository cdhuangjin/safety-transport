#!/usr/bin/env python3
"""Same-protocol CIFAR-100-C comparison: global APS, Mondrian APS, transport, safety."""

import argparse
import json
from pathlib import Path

import yaml

from shift_cp.baselines import bounded_mondrian_set, fit_mondrian_thresholds
from shift_cp.methods import calibrate_split_aps, prediction_set
from shift_cp.shift_stratified_transport import (
    evaluate_shift_stratified_transport_policy,
    fit_shift_stratified_transport_policy,
    _proxy,
    _bucket,
)
from shift_cp.transport_runtime import _bounded_set


def _metrics(sets, labels, proxies=None, edges=None):
    hits = [int(label) in prediction for label, prediction in zip(labels, sets)]
    result = {"coverage": sum(hits) / len(hits), "mean_set_size": sum(map(len, sets)) / len(sets)}
    if proxies is not None and edges is not None:
        buckets = [[] for _ in range(len(edges) - 1)]
        for hit, size, proxy in zip(hits, map(len, sets), proxies):
            buckets[_bucket(proxy, edges)].append((hit, size))
        result["risk_bin_metrics"] = [
            {"bin": i, "count": len(values),
             "coverage": sum(v[0] for v in values) / max(1, len(values)),
             "mean_set_size": sum(v[1] for v in values) / max(1, len(values))}
            for i, values in enumerate(buckets)
        ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cifar10c-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--adaptation-fraction", type=float, default=0.25)
    parser.add_argument("--minimum-target-bin-count", type=int, default=50)
    parser.add_argument("--safety-distance-fraction", type=float, default=0.75)
    parser.add_argument("--safety-target-fraction", type=float, default=0.10)
    parser.add_argument("--dev-corruptions", nargs="+", default=["gaussian_noise", "fog"])
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from shift_cp.cifarc import CIFARCDataset
    from shift_cp.datasets import cifar_loaders
    from shift_cp.model import build_resnet18
    from shift_cp.runtime import seed_everything, select_device
    from evaluate_transport_cifar10c import collect

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed_everything(args.seed, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=100, pretrained=False, freeze_backbone=True).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False)["model"])
    calibration_loader = cifar_loaders(args.data_root, args.seed, "CIFAR100", args.batch_size, args.num_workers, None)["calibration"]
    source_probabilities, source_labels = collect(model, calibration_loader, device)
    alpha = 1.0 - config["nominal_coverage"]
    global_threshold = calibrate_split_aps(source_probabilities, source_labels, alpha)
    mondrian_thresholds = fit_mondrian_thresholds(source_probabilities, source_labels, alpha, 100)
    rows = []
    for corruption in args.dev_corruptions:
        for severity in args.severities:
            dataset = CIFARCDataset(args.cifar10c_root, corruption, severity)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
            probabilities, labels = collect(model, loader, device)
            split = max(1, min(len(probabilities) - 1, int(len(probabilities) * args.adaptation_fraction)))
            adaptation, evaluation = probabilities[:split], probabilities[split:]
            evaluation_labels = labels[split:]
            safety_policy = fit_shift_stratified_transport_policy(
                source_probabilities, source_labels, adaptation, alpha, bins=4,
                distance_guard=0.10, transport_bins=10, proxy_mode="fused",
                minimum_target_bin_count=args.minimum_target_bin_count,
                safety_distance_fraction=args.safety_distance_fraction,
                safety_target_fraction=args.safety_target_fraction,
            )
            safety_metrics = evaluate_shift_stratified_transport_policy(
                evaluation, evaluation_labels, safety_policy, 100
            )
            edges = safety_policy["proxy_edges"]
            eval_proxies = _proxy(evaluation, "fused")
            global_sets = [_bounded_set(row, global_threshold, 100) for row in evaluation]
            mondrian_sets = [bounded_mondrian_set(row, mondrian_thresholds, 100) for row in evaluation]
            transport_policy = fit_shift_stratified_transport_policy(
                source_probabilities, source_labels, adaptation, alpha, bins=4,
                distance_guard=0.10, transport_bins=10, proxy_mode="fused",
            )
            transport_metrics = evaluate_shift_stratified_transport_policy(
                evaluation, evaluation_labels, transport_policy, 100
            )
            rows.append({
                "corruption": corruption, "severity": severity, "adaptation_n": split,
                "evaluation_n": len(evaluation_labels),
                "global_aps": _metrics(global_sets, evaluation_labels, eval_proxies, edges),
                "mondrian_aps": _metrics(mondrian_sets, evaluation_labels, eval_proxies, edges),
                "original_transport": transport_metrics,
                "safety_transport": safety_metrics,
            })
            print(json.dumps(rows[-1], ensure_ascii=False))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"status": "evaluated", "seed": args.seed, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
