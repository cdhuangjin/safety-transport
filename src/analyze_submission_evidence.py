#!/usr/bin/env python3
"""Create claim-bounded Global APS and clustered-effect summaries from frozen rows."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


REQUIRED_METHODS = {"safety", "mondrian", "global_aps"}


def _pair_key(row: dict) -> tuple:
    return (
        row.get("dataset"),
        row.get("corruption", row.get("condition", "single_shift")),
        row.get("severity", row.get("split", "single")),
        row.get("seed", row.get("target_split", "single")),
    )


def _cluster(row: dict) -> str:
    return str(row.get("corruption", row.get("condition", row.get("dataset", "single_shift"))))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def cluster_summary(values: list[float], clusters: list[str]) -> dict:
    if len(values) != len(clusters) or not values:
        raise ValueError("values and clusters must be non-empty and aligned")
    grouped: dict[str, list[float]] = defaultdict(list)
    for value, cluster in zip(values, clusters):
        grouped[str(cluster)].append(float(value))
    means = [_mean(grouped[key]) for key in sorted(grouped)]
    return {
        "cluster_count": len(means),
        "mean": _mean(means),
        "median": _quantile(means, 0.5),
        "iqr": [_quantile(means, 0.25), _quantile(means, 0.75)],
        "minimum": min(means),
        "maximum": max(means),
    }


def matched_contrasts(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        grouped[_pair_key(row)][row["method"]] = row
    contrasts = []
    for key, methods in grouped.items():
        missing = REQUIRED_METHODS - set(methods)
        if missing:
            raise ValueError(f"missing required methods for pair {key}: {sorted(missing)}")
        safety, mondrian, global_aps = (methods[name] for name in ("safety", "mondrian", "global_aps"))
        safety_worst = float(safety["worst_risk_bin_coverage"])
        global_worst = float(global_aps["worst_risk_bin_coverage"])
        safety_size = float(safety["mean_set_size"])
        global_size = float(global_aps["mean_set_size"])
        contrasts.append({
            "dataset": safety.get("dataset", "unknown"),
            "cluster": _cluster(safety),
            "pair_key": "|".join(str(item) for item in key),
            "safety_minus_mondrian_worst_bin": safety_worst - float(mondrian["worst_risk_bin_coverage"]),
            "safety_minus_global_worst_bin": safety_worst - global_worst,
            "safety_minus_global_set_size": safety_size - global_size,
            "safety_dominates_global": safety_worst >= global_worst and safety_size <= global_size,
            "global_dominates_safety": global_worst >= safety_worst and global_size <= safety_size,
        })
    return contrasts


def summarize_dataset(contrasts: list[dict]) -> dict:
    worst = [row["safety_minus_global_worst_bin"] for row in contrasts]
    size = [row["safety_minus_global_set_size"] for row in contrasts]
    clusters = [row["cluster"] for row in contrasts]
    return {
        "pair_count": len(contrasts),
        "safety_minus_global_worst_bin": cluster_summary(worst, clusters),
        "safety_minus_global_set_size": cluster_summary(size, clusters),
        "safety_better_worst_bin_pairs": sum(value > 0.0 for value in worst),
        "global_better_or_equal_worst_bin_pairs": sum(value <= 0.0 for value in worst),
        "safety_dominates_global_pairs": sum(row["safety_dominates_global"] for row in contrasts),
        "global_dominates_safety_pairs": sum(row["global_dominates_safety"] for row in contrasts),
    }


def write_markdown(summary: dict, path: Path) -> None:
    lines = [
        "# Global APS trade-off and clustered descriptive summary",
        "",
        "All values use matched frozen condition/split rows. Cluster summaries average within corruption (or the available shift cluster) first; they are descriptive and are not pair-independence p-values.",
        "",
        "| Dataset | Pairs | Clusters | Safety−Global worst-bin mean (median; IQR; min) | Safety−Global set-size mean | Safety dominates Global | Global dominates Safety |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for dataset, item in summary["datasets"].items():
        worst = item["safety_minus_global_worst_bin"]
        size = item["safety_minus_global_set_size"]
        lines.append(
            f"| {dataset} | {item['pair_count']} | {worst['cluster_count']} | "
            f"{worst['mean']:.4f} ({worst['median']:.4f}; [{worst['iqr'][0]:.4f}, {worst['iqr'][1]:.4f}]; {worst['minimum']:.4f}) | "
            f"{size['mean']:.2f} | {item['safety_dominates_global_pairs']} | {item['global_dominates_safety_pairs']} |"
        )
    lines.extend([
        "",
        "## Decision rule",
        "",
        "Use Global APS when it has at-least-as-high worst-bin coverage and no larger mean set size on the applicable validation protocol. Safety Transport is not presented as a universal replacement: its value must be supported by a matched worst-bin gain that justifies its accompanying set-size increase.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    contrasts = matched_contrasts(raw["rows"])
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in contrasts:
        by_dataset[row["dataset"]].append(row)
    summary = {
        "status": "derived_from_frozen_rows",
        "input": str(args.input),
        "decision_rule": "Global APS is preferred if it has at-least-as-high worst-bin coverage and no larger mean set size.",
        "datasets": {dataset: summarize_dataset(items) for dataset, items in sorted(by_dataset.items())},
    }
    for output in (args.output_json, args.output_csv, args.output_md):
        output.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    write_markdown(summary, args.output_md)


if __name__ == "__main__":
    main()
