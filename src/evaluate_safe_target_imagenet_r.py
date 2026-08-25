#!/usr/bin/env python3
"""ImageNet-R evaluation with optional target-domain temperature calibration."""
import argparse
import json
from pathlib import Path


def build_per_sample_records(probabilities, labels, prediction):
    """Build label-auditable evaluation records without changing predictions."""
    records = []
    service_states = prediction.get("service_states", [
        "abstain" if value else "serve" for value in prediction.get("abstained", [])
    ])
    for index, (row, label, prediction_set, abstained, budget, state) in enumerate(
        zip(
            probabilities,
            labels,
            prediction["prediction_sets"],
            prediction.get("abstained", [False] * len(labels)),
            prediction["selected_budgets"],
            service_states,
        )
    ):
        top1 = max(range(len(row)), key=row.__getitem__)
        records.append({
            "eval_index": int(index),
            "label": int(label),
            "top1": int(top1),
            "top1_confidence": float(row[top1]),
            "set_size": int(len(prediction_set)),
            "covered": bool(int(label) in prediction_set),
            "abstained": bool(abstained),
            "service_state": str(state),
            "selected_budget": int(budget),
        })
    return records


def main():
    import torch
    from torch.utils.data import DataLoader
    from torchvision import models, transforms
    from shift_cp.imagenet_r import build_imagenet_r_dataset
    from shift_cp.risk_adaptive_budget import fit_joint_risk_budget, predict_safe_target_sets, evaluate_safe_target_metrics
    from shift_cp.baselines import evaluate_fixed_prediction_sets, fit_mondrian_thresholds, bounded_mondrian_set
    from shift_cp.target_calibration import select_target_calibration, select_target_roles
    from shift_cp.temperature_calibration import fit_temperature, apply_temperature

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-fraction", type=float, default=.10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--risk-proxy", choices=("model", "fused", "random"), default="model")
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--delta", type=float, default=.05)
    parser.add_argument("--budgets", nargs="+", type=int, default=[10, 20, 50, 100])
    parser.add_argument("--risk-borrowing", type=float, default=0.0)
    parser.add_argument("--temperature-calibration", action="store_true")
    parser.add_argument("--backbone", choices=("resnet18", "resnet50"), default="resnet18")
    parser.add_argument("--risk-bins", type=int, default=4)
    parser.add_argument("--risk-binning", choices=("range", "quantile"), default="range")
    parser.add_argument("--min-bin-count", type=int, default=0)
    parser.add_argument("--transport-adaptation-fraction", type=float, default=0.0)
    parser.add_argument("--transport-adaptation", action="store_true")
    parser.add_argument("--transport-bins", type=int, default=20)
    parser.add_argument("--threshold-multipliers", nargs="+", type=float, default=[1.0, .5, .25])
    parser.add_argument("--per-sample-output")
    parser.add_argument("--logits-cache", help="optional reusable logits/labels cache")
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()
    if not 0.0 <= args.transport_adaptation_fraction < 1.0:
        parser.error("transport-adaptation-fraction must be in [0, 1)")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import numpy as np
    cache_path = Path(args.logits_cache) if args.logits_cache else None
    if cache_path and cache_path.exists():
        cached = np.load(cache_path)
        logits_rows = cached["logits"].tolist()
        labels = cached["labels"].astype(int).tolist()
        probabilities = torch.softmax(torch.as_tensor(cached["logits"]), dim=1).tolist()
    else:
        transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        dataset = build_imagenet_r_dataset(args.root, transform=transform, mapping_path=args.mapping)
        if args.limit:
            dataset.samples = dataset.samples[:args.limit]
            dataset.targets = dataset.targets[:args.limit]
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        if args.backbone == "resnet50":
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
        else:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device).eval()
        logits_rows, probabilities, labels = [], [], []
        with torch.no_grad():
            for images, batch_labels in loader:
                logits = model(images.to(device))
                logits_rows.extend(logits.cpu().tolist())
                probabilities.extend(torch.softmax(logits, dim=1).cpu().tolist())
                labels.extend(batch_labels.tolist())
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, logits=np.asarray(logits_rows, dtype=np.float32), labels=np.asarray(labels, dtype=np.int64))
    temperature = 1.0
    role_sizes = None
    if args.temperature_calibration:
        import numpy as np
        roles = select_target_roles(len(labels), args.target_fraction, seed=args.seed)
        temperature = fit_temperature(
            np.asarray([logits_rows[index] for index in roles["temperature"]]),
            np.asarray([labels[index] for index in roles["temperature"]]),
        )
        calibrated = apply_temperature(np.asarray(logits_rows), temperature).tolist()
        target_indices = roles["aps"] + roles["policy"]
        evaluation_indices = roles["evaluation"]
        target_cal = [calibrated[index] for index in target_indices]
        target_labels = [labels[index] for index in target_indices]
        evaluation = [calibrated[index] for index in evaluation_indices]
        evaluation_labels = [labels[index] for index in evaluation_indices]
        role_sizes = {key: len(value) for key, value in roles.items()}
    else:
        target_cal, target_labels, evaluation, evaluation_labels = select_target_calibration(probabilities, labels, args.target_fraction, seed=args.seed)
    transport_target = None
    if args.transport_adaptation_fraction > 0.0:
        adaptation_n = max(1, int(len(evaluation) * args.transport_adaptation_fraction))
        transport_target = evaluation[:adaptation_n] if args.transport_adaptation else None
        evaluation = evaluation[adaptation_n:]
        evaluation_labels = evaluation_labels[adaptation_n:]
    policy = fit_joint_risk_budget(
        target_cal, target_labels, args.budgets, args.alpha, args.delta,
        bins=args.risk_bins, threshold_multipliers=tuple(args.threshold_multipliers), proxy_mode=args.risk_proxy,
        proxy_seed=args.seed, borrowing=args.risk_borrowing,
        binning=args.risk_binning, min_bin_count=args.min_bin_count,
        transport_target_probabilities=transport_target, transport_bins=args.transport_bins,
    )
    prediction = predict_safe_target_sets(evaluation, policy) if args.per_sample_output else None
    if prediction is not None:
        covered = [int(label) in prediction_set for label, prediction_set in zip(evaluation_labels, prediction["prediction_sets"])]
        abstained = prediction["abstained"]
        served = [not value for value in abstained]
        adaptive_metrics = {"total_coverage": sum(covered)/len(covered), "service_coverage": sum(ok for ok, serve in zip(covered, served) if serve)/max(1,sum(served)), "abstention_rate": sum(abstained)/len(abstained), "service_mean_set_size": sum(len(item) for item, serve in zip(prediction["prediction_sets"], served) if serve)/max(1,sum(served))}
    else:
        adaptive_metrics = evaluate_safe_target_metrics(evaluation, evaluation_labels, policy)
    from shift_cp.transport_runtime import _bounded_set
    fixed_by_budget = {}
    mondrian_by_budget = {}
    fixed_budget = max(args.budgets)
    fixed_max = {"total_coverage": None, "mean_set_size": None, "budget": fixed_budget}
    if not args.skip_baselines:
        fixed_sets = [_bounded_set(row, policy["thresholds"][0], fixed_budget) for row in evaluation]
        fixed_covered = [int(label) in prediction_set for label, prediction_set in zip(evaluation_labels, fixed_sets)]
        fixed_max = {"total_coverage":sum(fixed_covered)/len(fixed_covered),"mean_set_size":sum(len(item) for item in fixed_sets)/len(fixed_sets),"budget":fixed_budget}
        baseline_split = max(1, len(target_cal) // 2)
        mondrian_thresholds = fit_mondrian_thresholds(target_cal[:baseline_split], target_labels[:baseline_split], args.alpha, len(evaluation[0]))
        for budget in sorted(set(args.budgets)):
            sets = [_bounded_set(row, policy["thresholds"][0], budget) for row in evaluation]
            hits = [int(label) in prediction_set for label, prediction_set in zip(evaluation_labels, sets)]
            fixed_by_budget[str(budget)] = {"coverage": sum(hits) / len(hits), "mean_set_size": sum(len(item) for item in sets) / len(sets)}
            mondrian_sets = [bounded_mondrian_set(row, mondrian_thresholds, budget) for row in evaluation]
            mondrian_by_budget[str(budget)] = evaluate_fixed_prediction_sets(evaluation, evaluation_labels, mondrian_sets)
    result = {"status":"evaluated","dataset":"ImageNet-R","seed":args.seed,"backbone":args.backbone,"risk_bins":args.risk_bins,"temperature_calibration":bool(args.temperature_calibration),"temperature":float(temperature),"role_sizes":role_sizes,"n":len(labels),"target_calibration_n":len(target_labels),"transport_adaptation_n":0 if transport_target is None else len(transport_target),"evaluation_n":len(evaluation_labels),"adaptive":adaptive_metrics,"fixed_max_budget":fixed_max,"fixed_by_budget":fixed_by_budget,"mondrian_fixed_by_budget":mondrian_by_budget,"policy":policy}
    if args.per_sample_output:
        audit_path = Path(args.per_sample_output)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in build_per_sample_records(evaluation, evaluation_labels, prediction)) + "\n",
            encoding="utf-8",
        )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
