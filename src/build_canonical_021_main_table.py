#!/usr/bin/env python3
"""Build a canonical 021 summary table from the aggregated 75-condition JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)


def stdev(values: Iterable[float]) -> float:
    values = list(values)
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


def ci95(values: Iterable[float]) -> tuple[float, float]:
    values = list(values)
    avg = mean(values)
    if len(values) < 2:
        return avg, avg
    se = stdev(values) / math.sqrt(len(values))
    return avg - 1.96 * se, avg + 1.96 * se


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to full_eval_summary_3corr_5seeds.json")
    parser.add_argument("--output", required=True, help="Path to canonical JSON output")
    return parser


def summarize(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)

    methods = []
    for method, items in grouped.items():
        coverages = [item["coverage"] for item in items]
        worst_bins = [item["worst_risk_bin_coverage"] for item in items]
        set_sizes = [item["mean_set_size"] for item in items]
        below_90 = [item for item in items if item["worst_risk_bin_coverage"] < 0.90]
        methods.append({
            "method": method,
            "conditions": len(items),
            "coverage_mean": mean(coverages),
            "coverage_ci": list(ci95(coverages)),
            "worst_bin_mean": mean(worst_bins),
            "worst_bin_ci": list(ci95(worst_bins)),
            "mean_set_size": mean(set_sizes),
            "conditions_below_0_90": len(below_90),
        })

    methods.sort(key=lambda item: item["method"])

    delta = None
    method_map = {item["method"]: item for item in methods}
    if {"safety", "mondrian"} <= set(method_map):
        delta = {
            "worst_bin_delta": method_map["safety"]["worst_bin_mean"] - method_map["mondrian"]["worst_bin_mean"],
            "set_size_delta": method_map["safety"]["mean_set_size"] - method_map["mondrian"]["mean_set_size"],
        }

    return {"methods": methods, "delta": delta}


def main() -> None:
    args = build_parser().parse_args()
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    rows = []
    for item in raw["results"]:
        for method_name in ("safety", "mondrian", "global_aps"):
            metrics = item[method_name]
            rows.append({
                "method": method_name,
                "corruption": item["corruption"],
                "severity": item["severity"],
                "seed": item["seed"],
                "evaluation_n": item["evaluation_n"],
                "coverage": metrics["coverage"],
                "mean_set_size": metrics["mean_set_size"],
                "worst_risk_bin_coverage": metrics["worst_risk_bin_coverage"],
            })

    summary = summarize(rows)
    canonical = {
        "status": "canonical_main_table",
        "nominal_coverage": 0.90,
        "dataset": "CIFAR-10-C",
        "corruptions": sorted({row["corruption"] for row in rows}),
        "severities": sorted({row["severity"] for row in rows}),
        "seeds": sorted({row["seed"] for row in rows}),
        "conditions": len(rows) // len(summary["methods"]),
        "per_condition_rows": rows,
        "summary": summary,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(canonical, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "methods": len(summary["methods"]), "conditions": canonical["conditions"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
