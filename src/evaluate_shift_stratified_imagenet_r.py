#!/usr/bin/env python3
"""CPU evaluation for conservative unlabeled shift-stratified transport calibration."""

import argparse
import json
from pathlib import Path

import numpy as np

from shift_cp.shift_stratified_transport import (
    evaluate_shift_stratified_transport_policy,
    fit_shift_stratified_transport_policy,
)
from shift_cp.target_calibration import select_target_roles
from shift_cp.temperature_calibration import apply_temperature, fit_temperature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--target-fraction", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--bins", type=int, default=4)
    parser.add_argument("--distance-guard", type=float, default=0.10)
    parser.add_argument("--transport-bins", type=int, default=10)
    parser.add_argument("--proxy-mode", choices=("model", "fused"), default="fused")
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
    adaptation_probabilities = [probabilities[i] for i in roles["policy"]]
    evaluation_probabilities = [probabilities[i] for i in roles["evaluation"]]
    evaluation_labels = [labels[i] for i in roles["evaluation"]]
    policy = fit_shift_stratified_transport_policy(
        source_probabilities, source_labels, adaptation_probabilities,
        args.alpha, bins=args.bins, distance_guard=args.distance_guard,
        transport_bins=args.transport_bins, proxy_mode=args.proxy_mode,
    )
    metrics = evaluate_shift_stratified_transport_policy(
        evaluation_probabilities, evaluation_labels, policy, args.max_set_size
    )
    result = {
        "status": "evaluated",
        "method": "shift_stratified_transport_conservative",
        "seed": args.seed,
        "temperature": float(temperature),
        "role_sizes": {key: len(value) for key, value in roles.items()},
        "evaluation_n": len(evaluation_labels),
        "metrics": metrics,
        "policy": policy,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
