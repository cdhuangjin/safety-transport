#!/usr/bin/env python3
"""Create auditable paired summaries for Safety Transport ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stats_utils import ci95, cohen_d, mean, ttest_paired


METRICS = ("coverage", "worst_risk_bin_coverage", "mean_set_size")


def _safety_by_condition(rows):
    return {
        (row["corruption"], row["severity"], row["seed"]): row
        for row in rows if row["method"] == "safety"
    }


def summarize_paired_safety(baseline_rows, variant_rows):
    baseline, variant = _safety_by_condition(baseline_rows), _safety_by_condition(variant_rows)
    keys = sorted(set(baseline) & set(variant))
    if not keys:
        raise ValueError("no matched Safety Transport conditions")

    result = {"n_pairs": len(keys), "baseline": {}, "variant": {}, "paired_deltas": {}}
    for metric in METRICS:
        left = [baseline[key][metric] for key in keys]
        right = [variant[key][metric] for key in keys]
        deltas = [a - b for a, b in zip(left, right)]
        t_stat, p_value = ttest_paired(left, right)
        result["baseline"][f"{metric}_mean"] = mean(left)
        result["variant"][f"{metric}_mean"] = mean(right)
        result["paired_deltas"][metric] = {
            "delta_mean": mean(deltas), "ci95_delta": list(ci95(deltas)),
            "t_stat": t_stat, "p_value": p_value, "cohen_d": cohen_d(left, right),
        }
    return result


def _load_rows(paths):
    rows = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows.extend(payload["rows"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--variant", nargs="+", required=True)
    parser.add_argument("--baseline-label", required=True)
    parser.add_argument("--variant-label", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {
        "status": "paired_ablation_summary",
        "baseline_label": args.baseline_label,
        "variant_label": args.variant_label,
        **summarize_paired_safety(_load_rows(args.baseline), _load_rows(args.variant)),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
