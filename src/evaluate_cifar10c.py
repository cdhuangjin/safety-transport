#!/usr/bin/env python3
"""Evaluate APS methods on official CIFAR-10-C corruption arrays."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from shift_cp.cifar10c import CIFAR10CDataset
from shift_cp.datasets import cifar10_loaders
from shift_cp.evaluation import evaluate_prediction_sets
from shift_cp.methods import calibrate_mondrian_aps, calibrate_split_aps, prediction_set, shifted_threshold
from shift_cp.metrics import selective_prediction_metrics
from shift_cp.model import build_resnet18
from shift_cp.risk_control import decide_risk_budgeted_set
from shift_cp.runtime import seed_everything, select_device


def collect(model, loader, device):
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            probabilities.extend(torch.softmax(model(images.to(device, non_blocking=True)), 1).cpu().tolist())
            labels.extend(batch_labels.tolist())
    return probabilities, labels


def main():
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
    parser.add_argument("--corruptions", nargs="+", default=["gaussian_noise", "motion_blur", "fog", "brightness"])
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--shift-gain", type=float, default=0.25)
    parser.add_argument("--risk-tau", type=float, default=0.05)
    parser.add_argument("--max-set-size", type=int, default=6)
    options = parser.parse_args()

    config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    seed_everything(options.seed, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=10, pretrained=False, freeze_backbone=True).to(device)
    model.load_state_dict(torch.load(options.checkpoint, map_location=device, weights_only=False)["model"])

    calibration_loader = cifar10_loaders(options.data_root, options.seed, options.batch_size, 2, None)["calibration"]
    calibration_probabilities, calibration_labels = collect(model, calibration_loader, device)
    if len(calibration_labels) != options.calibration_samples:
        raise ValueError(
            f"expected {options.calibration_samples} calibration samples from the fixed split, "
            f"got {len(calibration_labels)}"
        )
    alpha = 1.0 - config["data"]["nominal_coverage"]
    split_threshold = calibrate_split_aps(calibration_probabilities, calibration_labels, alpha)
    mondrian_thresholds = calibrate_mondrian_aps(calibration_probabilities, calibration_labels, alpha, 10)

    rows = []
    for corruption in options.corruptions:
        for severity in options.severities:
            loader = DataLoader(
                CIFAR10CDataset(options.cifar10c_root, corruption, severity, limit=options.limit_per_condition),
                batch_size=options.batch_size, shuffle=False, num_workers=0, pin_memory=True,
            )
            probabilities, labels = collect(model, loader, device)
            shift_threshold, drift_score = shifted_threshold(
                split_threshold, calibration_probabilities, probabilities, gain=options.shift_gain
            )
            for method, threshold in {
                "split_cp_aps": split_threshold,
                "mondrian_cp": mondrian_thresholds,
                "shift_cp": shift_threshold,
            }.items():
                prediction_sets = [prediction_set(probs, threshold) for probs in probabilities]
                metrics = evaluate_prediction_sets(
                    prediction_sets, labels, [max(probs) for probs in probabilities], 1 - alpha
                )
                rows.append({
                    "method": method, "corruption": corruption, "severity": severity,
                    "drift_score": drift_score, "n": len(labels), **metrics,
                })
                print(json.dumps(rows[-1], ensure_ascii=False))

            base_sets = [prediction_set(probs, split_threshold) for probs in probabilities]
            expanded_sets = [prediction_set(probs, shift_threshold) for probs in probabilities]
            decisions = [
                decide_risk_budgeted_set(base_set, expanded_set, drift_score, options.risk_tau, options.max_set_size)
                for base_set, expanded_set in zip(base_sets, expanded_sets)
            ]
            selective_metrics = selective_prediction_metrics(
                [decision.prediction_set for decision in decisions],
                labels,
                [decision.abstained for decision in decisions],
            )
            risk_row = {
                "method": "risk_budgeted_abstention",
                "corruption": corruption,
                "severity": severity,
                "drift_score": drift_score,
                "risk_tau": options.risk_tau,
                "shift_gain": options.shift_gain,
                "max_set_size": options.max_set_size,
                "triggered_count": sum(decision.triggered for decision in decisions),
                "n": len(labels),
                **selective_metrics,
            }
            rows.append(risk_row)
            print(json.dumps(risk_row, ensure_ascii=False))

    result = {
        "status": "cifar10c_evaluated", "seed": options.seed,
        "calibration_n": len(calibration_labels), "split_threshold": split_threshold,
        "shift_gain": options.shift_gain, "risk_tau": options.risk_tau,
        "max_set_size": options.max_set_size,
        "rows": rows,
    }
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


