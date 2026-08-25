#!/usr/bin/env python3
"""Evaluate direct event-risk control with a hard development gate."""

import argparse
import json
from collections import Counter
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
    parser.add_argument("--test-corruptions", nargs="+", default=["motion_blur", "brightness"])
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--run-blind-after-dev-pass", action="store_true")
    parser.add_argument("--aps-mode", choices=("split", "mondrian"), default="mondrian")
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


def make_loader(root, corruption, severity, batch_size, limit):
    from torch.utils.data import DataLoader
    from shift_cp.cifar10c import CIFAR10CDataset

    return DataLoader(
        CIFAR10CDataset(root, corruption, severity, limit=limit),
        batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )


def condition_records(probabilities, labels, calibration_probabilities, calibration_sets, threshold, budgets, batch_size, prefix, include_labels):
    from shift_cp.coverage_gap_runtime import _top_k_prediction_set
    from shift_cp.event_risk_runtime import make_condition_records
    from shift_cp.methods import prediction_set

    base_sets = [prediction_set(row, threshold) for row in probabilities]
    candidates = {
        k: [_top_k_prediction_set(row, threshold, k) for row in probabilities]
        for k in budgets
    }
    return make_condition_records(
        probabilities, labels if include_labels else None, calibration_probabilities,
        calibration_sets, base_sets, candidates, batch_size=batch_size,
        batch_prefix=prefix, include_labels=include_labels,
    )


def evaluate_condition(records, policy, nominal_coverage):
    from shift_cp.metrics import selective_prediction_metrics
    from shift_cp.event_risk_runtime import predict_event_policy

    prediction_sets, abstentions, selected_budgets, selected_risks = [], [], [], []
    labels = []
    for record in records:
        target_record = dict(record)
        labels.extend(target_record.pop("labels"))
        decision = predict_event_policy(policy, target_record)
        selected = decision["selected_budget"]
        selected_risks.append(policy["threshold_risks"][selected] if selected is not None else None)
        chosen_sets = target_record["prediction_sets_by_k"][selected] if selected is not None else [[]] * len(record["labels"])
        prediction_sets.extend(chosen_sets)
        abstentions.extend([selected is None] * len(record["labels"]))
        selected_budgets.extend([selected] * len(record["labels"]))
    metrics = selective_prediction_metrics(prediction_sets, labels, abstentions)
    return {
        **metrics,
        "selected_budget_counts": dict(Counter(str(value) for value in selected_budgets)),
        "max_selected_event_risk": max((value for value in selected_risks if value is not None), default=1.0),
        "n": len(labels),
        "nominal_coverage": nominal_coverage,
    }


def passes_development_gate(rows, split_coverage, delta):
    return bool(rows) and all(
        row["abstention_rate"] <= 0.20
        and row["service_coverage"] >= 0.90
        and row["total_coverage"] >= split_coverage - 0.01
        and row["max_selected_event_risk"] <= delta
        for row in rows
    )


def main():
    import torch
    import yaml
    from shift_cp.data_roles import make_development_batch_roles
    from shift_cp.datasets import cifar10_loaders
    from shift_cp.event_risk_runtime import fit_event_policy, predict_event_policy
    from shift_cp.methods import calibrate_mondrian_aps, calibrate_split_aps, prediction_set
    from shift_cp.model import build_resnet18
    from shift_cp.runtime import seed_everything, select_device

    options = build_parser().parse_args()
    config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    seed_everything(options.seed, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=10, pretrained=False, freeze_backbone=True).to(device)
    model.load_state_dict(torch.load(options.checkpoint, map_location=device, weights_only=False)["model"])
    calibration_loader = cifar10_loaders(options.data_root, options.seed, options.batch_size, 2, None)["calibration"]
    calibration_probabilities, calibration_labels = collect(model, calibration_loader, device)
    if len(calibration_labels) != options.calibration_samples:
        raise ValueError(f"expected {options.calibration_samples} calibration samples, got {len(calibration_labels)}")
    nominal = config["nominal_coverage"]
    budgets = config["allowed_budgets"]
    threshold = (
        calibrate_mondrian_aps(calibration_probabilities, calibration_labels, 1.0 - nominal, 10)
        if options.aps_mode == "mondrian"
        else calibrate_split_aps(calibration_probabilities, calibration_labels, 1.0 - nominal)
    )
    calibration_sets = [prediction_set(row, threshold) for row in calibration_probabilities]
    batch_size = config["batch_size"]

    development_records = []
    for corruption in options.dev_corruptions:
        for severity in options.severities:
            probabilities, labels = collect(model, make_loader(options.cifar10c_root, corruption, severity, options.batch_size, options.limit_per_condition), device)
            development_records.extend(condition_records(
                probabilities, labels, calibration_probabilities, calibration_sets,
                threshold, budgets, batch_size, f"{corruption}-{severity}", True,
            ))
    roles = make_development_batch_roles([row["batch_id"] for row in development_records], options.seed, 0.5)
    policy = fit_event_policy(
        development_records, roles["fit_batches"], roles["calibration_batches"], budgets,
        nominal, config["risk_budget"], config["delta"],
    )
    dev_rows = []
    for corruption in options.dev_corruptions:
        for severity in options.severities:
            records = [row for row in development_records if row["batch_id"].startswith(f"{corruption}-{severity}-")]
            row = evaluate_condition(records, policy, nominal)
            row.update({"split": "development", "corruption": corruption, "severity": severity})
            dev_rows.append(row)
    dev_pass = passes_development_gate(dev_rows, nominal, config["delta"])
    if options.run_blind_after_dev_pass and not dev_pass:
        raise RuntimeError("development gate failed; blind evaluation is blocked")

    rows = list(dev_rows)
    if options.run_blind_after_dev_pass:
        for corruption in options.test_corruptions:
            for severity in options.severities:
                probabilities, labels = collect(model, make_loader(options.cifar10c_root, corruption, severity, options.batch_size, options.limit_per_condition), device)
                records = condition_records(
                    probabilities, None, calibration_probabilities, calibration_sets,
                    threshold, budgets, batch_size, f"{corruption}-{severity}", False,
                )
                target_records = []
                for record, batch_labels in zip(records, [labels[index:index + batch_size] for index in range(0, len(labels), batch_size)]):
                    target_records.append({**record, "labels": batch_labels})
                row = evaluate_condition(target_records, policy, nominal)
                row.update({"split": "blind", "corruption": corruption, "severity": severity})
                rows.append(row)

    result = {
        "status": "event_risk_evaluated", "seed": options.seed,
        "calibration_n": len(calibration_labels), "split_threshold": threshold,
        "aps_mode": options.aps_mode,
        "development_pass": dev_pass, "blind_requested": options.run_blind_after_dev_pass,
        "roles": roles, "policy": policy, "rows": rows,
    }
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"development_pass": dev_pass, "rows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

