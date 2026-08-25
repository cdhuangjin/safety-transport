#!/usr/bin/env python3
"""Aggregate 021 records while preserving dataset-specific inference."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from stats_utils import ci95, cohen_d, mean, ttest_paired


def load_seed_rows(directory, expected_schema):
    rows = []
    for path in sorted(Path(directory).glob("seed*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != expected_schema:
            raise ValueError(f"unexpected result schema: {path}")
        rows.extend(record["rows"])
    return rows


def load_cifar10_rows(path):
    """Normalize legacy and expanded CIFAR-10-C canonical schemas."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "per_condition_rows" in payload:
        return [{**row, "dataset": "CIFAR-10-C"} for row in payload["per_condition_rows"]]
    if "rows" in payload:
        rows = []
        for row in payload["rows"]:
            rows.extend([
                {
                    "dataset": "CIFAR-10-C",
                    "corruption": row["corruption"],
                    "severity": row["severity"],
                    "seed": row["seed"],
                    "coverage": row["safety_coverage"],
                    "worst_risk_bin_coverage": row["safety_worst_bin"],
                    "mean_set_size": row["safety_set_size"],
                    "method": "safety",
                },
                {
                    "dataset": "CIFAR-10-C",
                    "corruption": row["corruption"],
                    "severity": row["severity"],
                    "seed": row["seed"],
                    "coverage": row["mondrian_coverage"],
                    "worst_risk_bin_coverage": row["mondrian_worst_bin"],
                    "mean_set_size": row["mondrian_set_size"],
                    "method": "mondrian",
                },
                {
                    "dataset": "CIFAR-10-C",
                    "corruption": row["corruption"],
                    "severity": row["severity"],
                    "seed": row["seed"],
                    "coverage": row["global_coverage"],
                    "worst_risk_bin_coverage": row["global_worst_bin"],
                    "mean_set_size": row["global_set_size"],
                    "method": "global_aps",
                },
            ])
        return rows
    raise ValueError(f"unsupported CIFAR-10-C canonical schema: {path}")


def summarize_dataset(rows):
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    summary = {}
    for dataset, items in by_dataset.items():
        by_method, paired = defaultdict(list), defaultdict(dict)
        for row in items:
            by_method[row["method"]].append(row)
            paired[(row.get("corruption"), row.get("severity"), row.get("seed"))][row["method"]] = row
        methods = {method: {"count": len(values), "coverage_mean": mean(row["coverage"] for row in values), "worst_bin_mean": mean(row["worst_risk_bin_coverage"] for row in values), "mean_set_size": mean(row["mean_set_size"] for row in values)} for method, values in sorted(by_method.items())}
        def paired_comparison(baseline, analysis=None):
            safety, reference = [], []
            for key in sorted(paired):
                if {"safety", baseline} <= paired[key].keys():
                    safety.append(paired[key]["safety"]["worst_risk_bin_coverage"])
                    reference.append(paired[key][baseline]["worst_risk_bin_coverage"])
            if not safety:
                return None
            diffs = [left - right for left, right in zip(safety, reference)]
            t_stat, p_value = ttest_paired(safety, reference)
            result = {"n": len(diffs), "delta_mean": mean(diffs), "ci95_delta": list(ci95(diffs)), "t_stat": t_stat, "p_value": p_value, "cohen_d": cohen_d(safety, reference)}
            if analysis is not None:
                result["analysis"] = analysis
            return result
        summary[dataset] = {
            "methods": methods,
            "safety_vs_mondrian": paired_comparison("mondrian"),
            "safety_vs_ot_reweighted": paired_comparison("ot_reweighted", "exploratory_direct_baseline"),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar10-canonical", required=True)
    parser.add_argument("--cifar100-dir", required=True)
    parser.add_argument("--imagenet-r-dir")
    parser.add_argument("--cifar100-schema", default="021_crossdomain_v1")
    parser.add_argument("--output-canonical", required=True)
    parser.add_argument("--output-stats", required=True)
    args = parser.parse_args()
    rows = load_cifar10_rows(args.cifar10_canonical)
    rows.extend(load_seed_rows(args.cifar100_dir, args.cifar100_schema))
    if args.imagenet_r_dir:
        rows.extend(load_seed_rows(args.imagenet_r_dir, "021_imagenet_r_v1"))
    summary = summarize_dataset(rows)
    canonical = {"status": "crossdomain_canonical_main_table", "rows": rows, "summary": summary}
    stats = {"status": "crossdomain_stats_report", "dataset_summaries": summary}
    for path, payload in ((args.output_canonical, canonical), (args.output_stats, stats)):
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"datasets": sorted(summary), "rows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
