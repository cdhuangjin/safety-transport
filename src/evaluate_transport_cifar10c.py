#!/usr/bin/env python3
"""Development-only evaluation of unlabeled score-transport conformal sets."""

import argparse
import json
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="C:/Users/PC/Documents/Codex/实验/06_主线项目/021_保序预测与分布偏移风险控制/04_数据与划分")
    parser.add_argument("--cifar10c-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--calibration-samples", type=int, default=5000)
    parser.add_argument("--limit-per-condition", type=int)
    parser.add_argument("--dev-corruptions", nargs="+", default=["gaussian_noise", "fog"])
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--gap-batch-size", type=int, default=64)
    parser.add_argument("--transport-bins", type=int, default=20)
    parser.add_argument("--robust-eta", type=float, default=0.25)
    parser.add_argument("--robust-beta", type=float, default=0.1)
    parser.add_argument("--target-calibration-fractions", nargs="+", type=float, default=[0.01, 0.05, 0.10])
    parser.add_argument("--budgets", nargs="+", type=int)
    return parser


def collect(model, loader, device):
    import torch
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            probabilities.extend(torch.softmax(model(images.to(device, non_blocking=True)), 1).cpu().tolist())
            labels.extend(batch_labels.tolist())
    return probabilities, labels


def collect_views(model, loader, device):
    """Collect original and deterministic horizontal-flip prediction views."""
    import torch
    model.eval()
    probabilities, augmented, labels = [], [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            images = images.to(device, non_blocking=True)
            flipped = torch.flip(images, dims=[3])
            outputs = model(torch.cat([images, flipped], dim=0))
            batch_size = images.shape[0]
            probabilities.extend(torch.softmax(outputs[:batch_size], 1).cpu().tolist())
            augmented.extend(torch.softmax(outputs[batch_size:], 1).cpu().tolist())
            labels.extend(batch_labels.tolist())
    return probabilities, augmented, labels


def make_loader(root, corruption, severity, batch_size, limit):
    from torch.utils.data import DataLoader
    from shift_cp.cifar10c import CIFAR10CDataset
    return DataLoader(
        CIFAR10CDataset(root, corruption, severity, limit=limit),
        batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )


def evaluate_condition(calibration_probabilities, calibration_labels, target_probabilities, target_labels, alpha, budgets, batch_size, bins, robust_eta=0.25, robust_beta=0.1, target_calibration_fractions=(0.01, 0.05, 0.10)):
    from shift_cp.methods import calibrate_split_aps, prediction_set
    from shift_cp.metrics import selective_prediction_metrics
    from shift_cp.transport_runtime import transported_prediction_sets
    from shift_cp.transport_runtime import _bounded_set
    from shift_cp.robust_transport import robust_prediction_sets
    from shift_cp.target_calibration import select_target_calibration, calibrate_target_split_aps

    baseline_threshold = calibrate_split_aps(calibration_probabilities, calibration_labels, alpha)
    rows = []
    for k in sorted(budgets):
        transported_sets, robust_sets, baseline_sets, labels, distances, thresholds = [], [], [], [], [], []
        for start in range(0, len(target_probabilities), batch_size):
            stop = min(start + batch_size, len(target_probabilities))
            target_batch = target_probabilities[start:stop]
            calibration = transported_prediction_sets(
                calibration_probabilities,
                calibration_labels,
                target_batch,
                alpha,
                max_set_size=k,
                bins=bins,
            )
            transported_sets.extend(calibration["prediction_sets"])
            robust = robust_prediction_sets(
                calibration_probabilities, calibration_labels, target_batch,
                alpha, max_set_size=k, eta=robust_eta, beta=robust_beta, bins=bins,
            )
            robust_sets.extend(robust["prediction_sets"])
            baseline_sets.extend([_bounded_set(row, baseline_threshold, k) for row in target_batch])
            labels.extend(target_labels[start:stop])
            distances.append(calibration["transport_distance"])
            thresholds.append(calibration["threshold"])
        metrics = selective_prediction_metrics(transported_sets, labels, [False] * len(labels))
        robust_metrics = selective_prediction_metrics(robust_sets, labels, [False] * len(labels))
        baseline_metrics = selective_prediction_metrics(baseline_sets, labels, [False] * len(labels))
        target_calibration_metrics = {}
        for fraction in target_calibration_fractions:
            target_cal, target_cal_labels, eval_probabilities, eval_labels = select_target_calibration(
                target_probabilities, target_labels, fraction
            )
            target_threshold = calibrate_target_split_aps(target_cal, target_cal_labels, alpha)
            target_sets = [_bounded_set(row, target_threshold, k) for row in eval_probabilities]
            target_calibration_metrics[str(fraction)] = {
                **selective_prediction_metrics(target_sets, eval_labels, [False] * len(eval_labels)),
                "calibration_n": len(target_cal_labels),
                "evaluation_n": len(eval_labels),
            }
        rows.append({
            "method": f"transport_aps_k{k}", "n": len(labels), "K": k,
            "mean_transport_distance": sum(distances) / len(distances),
            "mean_transport_threshold": sum(thresholds) / len(thresholds),
            "transport_aps": metrics, "robust_transport_aps": robust_metrics,
            "split_aps": baseline_metrics, "target_calibration": target_calibration_metrics,
        })
    return rows


def main():
    import torch
    import yaml
    from shift_cp.datasets import cifar10_loaders
    from shift_cp.model import build_resnet18
    from shift_cp.runtime import seed_everything, select_device

    options = build_parser().parse_args()
    config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    budgets = options.budgets or config["allowed_budgets"]
    seed_everything(options.seed, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=10, pretrained=False, freeze_backbone=True).to(device)
    model.load_state_dict(torch.load(options.checkpoint, map_location=device, weights_only=False)["model"])
    calibration_loader = cifar10_loaders(options.data_root, options.seed, options.batch_size, 2, None)["calibration"]
    calibration_probabilities, calibration_labels = collect(model, calibration_loader, device)
    if len(calibration_labels) != options.calibration_samples:
        raise ValueError(f"expected {options.calibration_samples} calibration samples, got {len(calibration_labels)}")
    rows = []
    for corruption in options.dev_corruptions:
        for severity in options.severities:
            probabilities, labels = collect(
                model, make_loader(options.cifar10c_root, corruption, severity, options.batch_size, options.limit_per_condition), device
            )
            condition_rows = evaluate_condition(
                calibration_probabilities, calibration_labels, probabilities, labels,
                1.0 - config["nominal_coverage"], budgets, options.gap_batch_size,
                options.transport_bins, options.robust_eta, options.robust_beta,
                options.target_calibration_fractions,
            )
            for row in condition_rows:
                row.update({"corruption": corruption, "severity": severity})
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False))
    result = {"status": "transport_development_evaluated", "seed": options.seed, "calibration_n": len(calibration_labels), "rows": rows}
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

