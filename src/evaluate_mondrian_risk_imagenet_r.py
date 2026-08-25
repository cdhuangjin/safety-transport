#!/usr/bin/env python3
"""CPU-only cached evaluation of Mondrian APS + risk-adaptive budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from shift_cp.mondrian_risk import fit_mondrian_risk_policy, evaluate_mondrian_risk_policy
from shift_cp.target_calibration import select_target_roles
from shift_cp.temperature_calibration import fit_temperature, apply_temperature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--target-fraction", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.06)
    parser.add_argument("--risk-bins", type=int, default=4)
    parser.add_argument("--risk-binning", choices=("range", "quantile"), default="quantile")
    parser.add_argument("--min-bin-count", type=int, default=1000)
    parser.add_argument("--risk-proxy", choices=("model", "fused", "random"), default="fused")
    parser.add_argument("--shrinkage", type=float, default=20.0)
    parser.add_argument("--min-class-count", type=int, default=20)
    parser.add_argument("--budgets", nargs="+", type=int, default=[10, 20, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
    args = parser.parse_args()
    cached = np.load(args.logits_cache)
    logits = cached["logits"].astype(np.float64)
    labels = cached["labels"].astype(int).tolist()
    roles = select_target_roles(len(labels), args.target_fraction, seed=args.seed)
    temperature = fit_temperature(logits[roles["temperature"]], np.asarray(labels)[roles["temperature"]])
    probabilities = apply_temperature(logits, temperature).tolist()
    target_indices = roles["aps"] + roles["policy"]
    target_probabilities = [probabilities[index] for index in target_indices]
    target_labels = [labels[index] for index in target_indices]
    evaluation = [probabilities[index] for index in roles["evaluation"]]
    evaluation_labels = [labels[index] for index in roles["evaluation"]]
    policy = fit_mondrian_risk_policy(
        target_probabilities, target_labels, args.budgets, args.alpha, args.delta,
        bins=args.risk_bins, proxy_mode=args.risk_proxy, proxy_seed=args.seed,
        binning=args.risk_binning, min_bin_count=args.min_bin_count,
        shrinkage=args.shrinkage,
        min_class_count=args.min_class_count,
    )
    metrics = evaluate_mondrian_risk_policy(evaluation, evaluation_labels, policy)
    result = {"status": "evaluated", "method": "mondrian_risk_adaptive", "seed": args.seed,
              "temperature": float(temperature), "evaluation_n": len(evaluation_labels),
              "metrics": metrics, "policy": policy}
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
