#!/usr/bin/env python3
"""GPU inference plus independent evaluation for shift-stratified transport."""

import argparse
import json
from pathlib import Path

import yaml

from shift_cp.shift_stratified_transport import (
    evaluate_shift_stratified_transport_policy,
    fit_shift_stratified_transport_policy,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cifar10c-root", required=True)
    parser.add_argument("--dataset", choices=("CIFAR10", "CIFAR100"), default="CIFAR100")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--adaptation-fraction", type=float, default=0.25)
    parser.add_argument("--bins", type=int, default=4)
    parser.add_argument("--distance-guard", type=float, default=0.10)
    parser.add_argument("--transport-bins", type=int, default=10)
    parser.add_argument("--proxy-mode", choices=("model", "fused", "consistency"), default="fused")
    parser.add_argument("--minimum-target-bin-count", type=int, default=0)
    parser.add_argument("--safety-distance-fraction", type=float, default=0.0)
    parser.add_argument("--safety-target-fraction", type=float, default=0.0)
    parser.add_argument("--dev-corruptions", nargs="+", default=["gaussian_noise", "fog"])
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from shift_cp.cifarc import CIFARCDataset
    from shift_cp.datasets import cifar_loaders
    from shift_cp.model import build_resnet18
    from shift_cp.runtime import seed_everything, select_device
    from evaluate_transport_cifar10c import collect, collect_views

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed_everything(args.seed, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=100 if args.dataset == "CIFAR100" else 10, pretrained=False, freeze_backbone=True).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False)["model"])
    calibration_loader = cifar_loaders(args.data_root, args.seed, args.dataset, args.batch_size, args.num_workers, None)["calibration"]
    if args.proxy_mode == "consistency":
        source_probabilities, source_augmented, source_labels = collect_views(model, calibration_loader, device)
    else:
        source_probabilities, source_labels = collect(model, calibration_loader, device)
    rows = []
    for corruption in args.dev_corruptions:
        for severity in args.severities:
            dataset = CIFARCDataset(args.cifar10c_root, corruption, severity)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                                pin_memory=True, persistent_workers=args.num_workers > 0,
                                prefetch_factor=2 if args.num_workers > 0 else None)
            if args.proxy_mode == "consistency":
                probabilities, augmented, labels = collect_views(model, loader, device)
            else:
                probabilities, labels = collect(model, loader, device)
            split = max(1, min(len(probabilities) - 1, int(len(probabilities) * args.adaptation_fraction)))
            adaptation = probabilities[:split]
            evaluation = probabilities[split:]
            evaluation_labels = labels[split:]
            policy = fit_shift_stratified_transport_policy(
                source_probabilities, source_labels, adaptation,
                1.0 - config["nominal_coverage"], bins=args.bins,
                distance_guard=args.distance_guard, transport_bins=args.transport_bins,
                proxy_mode=args.proxy_mode,
                source_augmented_probabilities=source_augmented if args.proxy_mode == "consistency" else None,
                target_adaptation_augmented_probabilities=augmented[:split] if args.proxy_mode == "consistency" else None,
                minimum_target_bin_count=args.minimum_target_bin_count,
                safety_distance_fraction=args.safety_distance_fraction,
                safety_target_fraction=args.safety_target_fraction,
            )
            metrics = evaluate_shift_stratified_transport_policy(
                evaluation, evaluation_labels, policy, 100,
                augmented_probabilities=augmented[split:] if args.proxy_mode == "consistency" else None,
            )
            row = {"corruption": corruption, "severity": severity, "adaptation_n": split,
                   "evaluation_n": len(evaluation_labels), "metrics": metrics, "policy": policy}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
    result = {"status": "evaluated", "method": "shift_stratified_transport_conservative",
              "seed": args.seed, "rows": rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
