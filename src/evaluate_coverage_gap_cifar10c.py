#!/usr/bin/env python3
"""Evaluate the development-trained coverage-gap tree method on CIFAR-10-C."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from shift_cp.cifar10c import CIFAR10CDataset
from shift_cp.coverage_gap_pipeline import fit_coverage_gap_models, predict_budget
from shift_cp.coverage_gap_runtime import make_condition_records
from shift_cp.datasets import cifar10_loaders
from shift_cp.evaluation import evaluate_prediction_sets
from shift_cp.methods import calibrate_split_aps, prediction_set
from shift_cp.model import build_resnet18
from shift_cp.data_roles import make_development_batch_roles
from shift_cp.metrics import selective_prediction_metrics
from shift_cp.runtime import seed_everything, select_device


def collect(model, loader, device):
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            probabilities.extend(torch.softmax(model(images.to(device, non_blocking=True)), 1).cpu().tolist())
            labels.extend(batch_labels.tolist())
    return probabilities, labels


def make_loader(root, corruption, severity, batch_size, limit):
    return DataLoader(
        CIFAR10CDataset(root, corruption, severity, limit=limit),
        batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )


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
    parser.add_argument("--dev-corruptions", nargs="+", default=["gaussian_noise", "fog"])
    parser.add_argument("--test-corruptions", nargs="+", default=["motion_blur", "brightness"])
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--gap-batch-size", type=int, default=256)
    options = parser.parse_args()
    config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    seed_everything(options.seed, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=10, pretrained=False, freeze_backbone=True).to(device)
    model.load_state_dict(torch.load(options.checkpoint, map_location=device, weights_only=False)["model"])

    calibration_loader = cifar10_loaders(options.data_root, options.seed, options.batch_size, 2, None)["calibration"]
    calibration_probabilities, calibration_labels = collect(model, calibration_loader, device)
    if len(calibration_labels) != options.calibration_samples:
        raise ValueError(f"expected {options.calibration_samples} calibration samples, got {len(calibration_labels)}")
    alpha = 1.0 - config["nominal_coverage"]
    split_threshold = calibrate_split_aps(calibration_probabilities, calibration_labels, alpha)
    calibration_sets = [prediction_set(row, split_threshold) for row in calibration_probabilities]
    budgets = config["allowed_budgets"]

    development_records = []
    for corruption in options.dev_corruptions:
        for severity in options.severities:
            probabilities, labels = collect(
                model, make_loader(options.cifar10c_root, corruption, severity, options.batch_size, options.limit_per_condition), device
            )
            development_records.extend(make_condition_records(
                probabilities, labels, calibration_probabilities, calibration_sets,
                split_threshold, budgets, options.gap_batch_size, f"{corruption}-{severity}",
            ))
    roles = make_development_batch_roles(
        [record["batch_id"] for record in development_records], options.seed,
        config["development"]["calibration_fraction"],
    )
    models = fit_coverage_gap_models(
        development_records, roles, budgets, config["nominal_coverage"],
        alpha=config["model_alpha"], seed=options.seed,
    )

    rows = []
    for corruption in options.test_corruptions:
        for severity in options.severities:
            probabilities, labels = collect(
                model, make_loader(options.cifar10c_root, corruption, severity, options.batch_size, options.limit_per_condition), device
            )
            records = make_condition_records(
                probabilities, labels, calibration_probabilities, calibration_sets,
                split_threshold, budgets, options.gap_batch_size, f"{corruption}-{severity}",
            )
            selected_sets, abstentions, selected_budgets = [], [], []
            empirical_coverage_by_k = {k: [] for k in budgets}
            upper_gaps = []
            for record in records:
                selected, upper = predict_budget(models, record, config["risk_budget"])
                upper_gaps.append(upper)
                for k in budgets:
                    candidate_sets = record["prediction_sets_by_k"][k]
                    empirical_coverage_by_k[k].append(
                        sum(label in values for values, label in zip(candidate_sets, record["labels"]))
                        / len(record["labels"])
                    )
                for index, prediction_set_by_budget in enumerate(record["prediction_sets_by_k"][selected] if selected else [[]] * len(record["labels"])):
                    selected_sets.append(prediction_set_by_budget)
                    abstentions.append(selected is None)
                    selected_budgets.append(selected)
            metrics = selective_prediction_metrics(selected_sets, labels, abstentions)
            row = {
                "method": "coverage_gap_tree",
                "corruption": corruption, "severity": severity, "n": len(labels),
                "risk_budget": config["risk_budget"], "allowed_budgets": budgets,
                "selected_budget_counts": dict(Counter(str(value) for value in selected_budgets)),
                "upper_gap_mean": {str(k): sum(item[k] for item in upper_gaps) / len(upper_gaps) for k in budgets},
                "empirical_coverage_by_k": {
                    str(k): sum(values) / len(values) for k, values in empirical_coverage_by_k.items()
                },
                **metrics,
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
    result = {"status": "coverage_gap_tree_evaluated", "seed": options.seed, "calibration_n": len(calibration_labels),
              "development_batches": len(development_records), "roles": roles, "models": {str(k): model.metadata() for k, model in models.items()}, "rows": rows}
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

