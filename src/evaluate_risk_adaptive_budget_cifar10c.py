#!/usr/bin/env python3
"""Evaluate risk-aware, target-label-efficient adaptive K selection."""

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
    parser.add_argument("--dataset", choices=("CIFAR10", "CIFAR100"), default="CIFAR10")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--calibration-samples", type=int, default=5000)
    parser.add_argument("--limit-per-condition", type=int)
    parser.add_argument("--dev-corruptions", nargs="+", default=["gaussian_noise", "fog"])
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--target-fraction", type=float, default=0.05)
    parser.add_argument("--budgets", nargs="+", type=int, default=[7, 8, 9, 10])
    parser.add_argument("--risk-delta", type=float, default=0.05)
    parser.add_argument("--risk-bins", type=int, default=4)
    parser.add_argument("--risk-borrowing", type=float, default=0.0)
    parser.add_argument("--risk-allocation", choices=("uniform", "risk_adaptive"), default="uniform")
    parser.add_argument("--joint-risk-budget", action="store_true")
    parser.add_argument("--safe-target-cp", action="store_true")
    parser.add_argument("--mondrian-risk-hybrid", action="store_true", help="class-conditional APS threshold plus risk-adaptive K")
    parser.add_argument("--mondrian-shrinkage", type=float, default=20.0)
    parser.add_argument("--risk-proxy", choices=("model", "fused", "random"), default="model")
    parser.add_argument("--threshold-multipliers", nargs="+", type=float, default=[1.0, 0.5, 0.25])
    parser.add_argument("--sampling", choices=("random", "stratified"), default="stratified")
    parser.add_argument("--per-sample-output", help="optional JSONL path for auditable evaluation-level predictions")
    return parser


def evaluate_condition(probabilities, labels, fraction, budgets, alpha, delta, bins, selection_seed=None, sampling="stratified", borrowing=0.0, allocation="uniform", joint_risk_budget=False, threshold_multipliers=None, safe_target_cp=False, proxy_mode="model", include_per_sample=False, mondrian_risk_hybrid=False):
    from shift_cp.metrics import selective_prediction_metrics
    from shift_cp.risk_adaptive_budget import fit_joint_risk_budget, fit_risk_adaptive_budget, predict_adaptive_sets, predict_joint_adaptive_sets, predict_safe_target_sets
    from shift_cp.target_calibration import select_target_calibration, select_stratified_target_calibration
    from shift_cp.transport_runtime import _bounded_set
    if mondrian_risk_hybrid:
        from shift_cp.mondrian_risk import fit_mondrian_risk_policy, evaluate_mondrian_risk_policy

    selector = select_stratified_target_calibration if sampling == "stratified" else select_target_calibration
    target_cal, target_labels, evaluation, evaluation_labels = selector(
        probabilities, labels, fraction, bins=bins, seed=selection_seed
    ) if sampling == "stratified" else selector(probabilities, labels, fraction, seed=selection_seed)
    if mondrian_risk_hybrid:
        policy = fit_mondrian_risk_policy(
            target_cal, target_labels, budgets, alpha, delta, bins=bins,
            proxy_mode=proxy_mode, proxy_seed=selection_seed or 5,
            binning="quantile", min_bin_count=max(200, len(target_labels) // max(1, bins) // 2),
            shrinkage=100.0,
            min_class_count=20,
        )
        hybrid_metrics = evaluate_mondrian_risk_policy(evaluation, evaluation_labels, policy)
        adaptive_metrics = {
            "total_coverage": hybrid_metrics["coverage"],
            "service_coverage": hybrid_metrics["coverage"],
            "abstention_rate": 0.0,
            "service_mean_set_size": hybrid_metrics["mean_set_size"],
            "risk_bin_metrics": hybrid_metrics["risk_bin_metrics"],
        }
        adaptive = {
            "prediction_sets": [],
            "selected_budgets": [policy["bin_policies"][0]["budget"]] * len(evaluation),
            "abstained": [False] * len(evaluation),
            "service_states": ["serve"] * len(evaluation),
        }
    elif joint_risk_budget:
        policy = fit_joint_risk_budget(
            target_cal, target_labels, budgets, alpha, delta, bins=bins,
            threshold_multipliers=tuple(threshold_multipliers or [1.0, 0.5, 0.25]),
            proxy_mode=proxy_mode, proxy_seed=selection_seed or 5,
        )
        adaptive = predict_safe_target_sets(evaluation, policy) if safe_target_cp else predict_joint_adaptive_sets(evaluation, policy)
    else:
        policy = fit_risk_adaptive_budget(
            target_cal, target_labels, budgets, alpha, delta, bins=bins,
            borrowing=borrowing, allocation=allocation
        )
        adaptive = predict_adaptive_sets(target_cal, target_labels, evaluation, policy)
    if not mondrian_risk_hybrid:
        adaptive_metrics = selective_prediction_metrics(
            adaptive["prediction_sets"], evaluation_labels,
            adaptive.get("abstained", [False] * len(evaluation_labels)),
        )
    fixed_budget = max(budgets)
    if mondrian_risk_hybrid:
        from shift_cp.baselines import bounded_mondrian_set
        fixed_sets = [bounded_mondrian_set(row, policy["class_thresholds"], fixed_budget) for row in evaluation]
    else:
        fixed_threshold = policy["thresholds"][0] if joint_risk_budget else policy["threshold"]
        fixed_sets = [_bounded_set(row, fixed_threshold, fixed_budget) for row in evaluation]
    fixed_metrics = selective_prediction_metrics(
        fixed_sets, evaluation_labels, [False] * len(evaluation_labels)
    )
    result = {
        "target_fraction": fraction,
        "target_calibration_n": len(target_labels),
        "evaluation_n": len(evaluation_labels),
        "adaptive": adaptive_metrics,
        "fixed_max_budget": fixed_metrics,
        "selected_budget_counts": dict(Counter(str(value) for value in adaptive["selected_budgets"])),
        "service_state_counts": dict(Counter(adaptive.get("service_states", ["abstain" if value else "serve" for value in adaptive.get("abstained", [])]))),
        "policy": policy,
    }
    if include_per_sample:
        result["per_sample"] = [
            {
                "eval_index": int(index),
                "label": int(label),
                "top1": int(max(range(len(row)), key=row.__getitem__)),
                "top1_confidence": float(max(row)),
                "set_size": int(len(prediction_set)),
                "abstained": bool(abstained),
                "service_state": adaptive.get("service_states", ["abstain" if value else "serve" for value in adaptive.get("abstained", [])])[index],
                "covered": bool(int(label) in prediction_set),
                "selected_budget": int(budget),
            }
            for index, (row, label, prediction_set, abstained, budget) in enumerate(
                zip(evaluation, evaluation_labels, adaptive["prediction_sets"], adaptive.get("abstained", [False] * len(evaluation_labels)), adaptive["selected_budgets"])
            )
        ]
    return result


def main():
    import torch
    import yaml
    from shift_cp.datasets import cifar_loaders
    from shift_cp.cifarc import CIFARCDataset
    from torch.utils.data import DataLoader
    from shift_cp.model import build_resnet18
    from shift_cp.runtime import seed_everything, select_device
    from evaluate_transport_cifar10c import collect

    options = build_parser().parse_args()
    if options.per_sample_output:
        Path(options.per_sample_output).parent.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    seed_everything(options.seed, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=100 if options.dataset == "CIFAR100" else 10, pretrained=False, freeze_backbone=True).to(device)
    model.load_state_dict(torch.load(options.checkpoint, map_location=device, weights_only=False)["model"])
    calibration_loader = cifar_loaders(
        options.data_root, options.seed, options.dataset, options.batch_size, options.num_workers, None
    )["calibration"]
    calibration_probabilities, calibration_labels = collect(model, calibration_loader, device)
    if len(calibration_labels) != options.calibration_samples:
        raise ValueError(f"expected {options.calibration_samples} calibration samples, got {len(calibration_labels)}")
    rows = []
    for corruption in options.dev_corruptions:
        for severity in options.severities:
            dataset = CIFARCDataset(options.cifar10c_root, corruption, severity, limit=options.limit_per_condition)
            loader = DataLoader(
                dataset, batch_size=options.batch_size, shuffle=False,
                num_workers=options.num_workers, pin_memory=True,
                persistent_workers=options.num_workers > 0,
                prefetch_factor=2 if options.num_workers > 0 else None,
            )
            probabilities, labels = collect(model, loader, device)
            row = evaluate_condition(
                probabilities, labels, options.target_fraction, options.budgets,
                1.0 - config.get("data", {}).get("nominal_coverage", config.get("nominal_coverage", 0.90)), options.risk_delta, options.risk_bins,
                selection_seed=options.seed,
                sampling=options.sampling,
                borrowing=options.risk_borrowing,
                allocation=options.risk_allocation,
                joint_risk_budget=options.joint_risk_budget or options.safe_target_cp,
                safe_target_cp=options.safe_target_cp,
                threshold_multipliers=options.threshold_multipliers,
                proxy_mode=options.risk_proxy,
                include_per_sample=bool(options.per_sample_output),
                mondrian_risk_hybrid=options.mondrian_risk_hybrid,
            )
            row.update({"corruption": corruption, "severity": severity})
            if options.per_sample_output:
                per_sample = row.pop("per_sample")
                with Path(options.per_sample_output).open("a", encoding="utf-8") as handle:
                    for item in per_sample:
                        item.update({"seed": options.seed, "corruption": corruption, "severity": severity})
                        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
    result = {"status": "risk_adaptive_budget_evaluated", "seed": options.seed, "rows": rows}
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


