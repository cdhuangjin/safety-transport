#!/usr/bin/env python3
"""CPU evaluation of LP-ambiguity-inspired robust APS."""

import argparse
import json
from pathlib import Path

import numpy as np

from shift_cp.lp_robust_conformal import evaluate_lp_robust_aps_policy, fit_lp_robust_aps_policy
from shift_cp.target_calibration import select_target_roles
from shift_cp.temperature_calibration import apply_temperature, fit_temperature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--target-fraction", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--proxy-bins", type=int, default=20)
    parser.add_argument("--rho-cap", type=float, default=0.25)
    parser.add_argument("--epsilon-cap", type=float, default=0.25)
    parser.add_argument("--max-set-size", type=int, default=1000)
    args = parser.parse_args()
    cached = np.load(args.logits_cache)
    logits = cached["logits"].astype(np.float64)
    labels = cached["labels"].astype(int).tolist()
    roles = select_target_roles(len(labels), args.target_fraction, seed=args.seed)
    temperature = fit_temperature(logits[roles["temperature"]], np.asarray(labels)[roles["temperature"]])
    probabilities = apply_temperature(logits, temperature).tolist()
    source_probabilities = [probabilities[i] for i in roles["aps"]]
    source_labels = [labels[i] for i in roles["aps"]]
    adaptation = [probabilities[i] for i in roles["policy"]]
    evaluation = [probabilities[i] for i in roles["evaluation"]]
    evaluation_labels = [labels[i] for i in roles["evaluation"]]
    policy = fit_lp_robust_aps_policy(
        source_probabilities, source_labels, adaptation, args.alpha,
        proxy_bins=args.proxy_bins, rho_cap=args.rho_cap, epsilon_cap=args.epsilon_cap,
    )
    metrics = evaluate_lp_robust_aps_policy(evaluation, evaluation_labels, policy, args.max_set_size)
    result = {"status": "evaluated", "method": "lp_robust_aps", "seed": args.seed,
              "temperature": float(temperature), "role_sizes": {k: len(v) for k, v in roles.items()},
              "metrics": metrics, "policy": policy}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
