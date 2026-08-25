#!/usr/bin/env python3
"""Summarize marginal-to-worst-bin coverage gaps from a figure-source CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def summarize_gaps(rows: list[dict]) -> dict:
    unique: dict[tuple, dict] = {}
    for row in rows:
        key = (
            row["dataset"], row.get("corruption", "single"), str(row.get("severity", "single")),
            str(row.get("seed", "single")), row["method"],
        )
        if key in unique:
            fields = ("coverage", "worst_risk_bin_coverage", "mean_set_size")
            if any(float(unique[key][field]) != float(row[field]) for field in fields):
                raise ValueError(f"conflicting duplicate condition row: {key}")
            continue
        unique[key] = row
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in unique.values():
        grouped[(row["dataset"], row["method"])].append(row)
    output: dict[str, dict[str, dict]] = defaultdict(dict)
    for (dataset, method), values in sorted(grouped.items()):
        gaps = [float(row["coverage"]) - float(row["worst_risk_bin_coverage"]) for row in values]
        output[dataset][method] = {
            "count": len(values),
            "mean_coverage_gap": sum(gaps) / len(gaps),
            "mean_coverage": sum(float(row["coverage"]) for row in values) / len(values),
            "mean_worst_bin_coverage": sum(float(row["worst_risk_bin_coverage"]) for row in values) / len(values),
            "mean_set_size": sum(float(row["mean_set_size"]) for row in values) / len(values),
        }
    return dict(output)


def write_markdown(summary: dict, output: Path) -> None:
    lines = [
        "# Marginal-to-worst-bin coverage gaps",
        "",
        "The coverage gap is marginal coverage minus empirical worst-bin coverage. Smaller values indicate that a high marginal average is less able to conceal low-coverage risk strata; this remains a descriptive endpoint, not a conditional-coverage guarantee.",
        "",
        "| Dataset | Method | Rows | Marginal coverage | Worst-bin coverage | Coverage gap | Mean set size |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, methods in summary.items():
        for method, value in methods.items():
            lines.append(
                f"| {dataset} | {method} | {value['count']} | {value['mean_coverage']:.4f} | "
                f"{value['mean_worst_bin_coverage']:.4f} | {value['mean_coverage_gap']:.4f} | {value['mean_set_size']:.2f} |"
            )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as handle:
        summary = summarize_gaps(list(csv.DictReader(handle)))
    for output in (args.output_json, args.output_md):
        output.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(summary, args.output_md)


if __name__ == "__main__":
    main()
