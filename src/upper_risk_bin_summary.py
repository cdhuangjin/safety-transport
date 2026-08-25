#!/usr/bin/env python3
"""Summarize outcomes in the highest fixed proxy-risk bin from run records."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _condition_key(row: dict) -> tuple:
    return (
        row["dataset"], row.get("corruption", "single"), str(row.get("severity", "single")),
        str(row.get("seed", "single")), row["method"],
    )


def _upper_bin(row: dict) -> dict:
    metrics = row.get("risk_bin_metrics", [])
    if not metrics:
        raise ValueError(f"row has no risk-bin metrics: {_condition_key(row)}")
    return max(metrics, key=lambda metric: int(metric["bin"]))


def summarize_upper_risk_bins(rows: list[dict]) -> dict:
    """Average the largest recorded proxy-risk bin across unique condition rows."""
    unique: dict[tuple, dict] = {}
    for row in rows:
        key = _condition_key(row)
        upper = _upper_bin(row)
        normalized = {"bin": int(upper["bin"]), "count": int(upper["count"]),
                      "coverage": float(upper["coverage"]), "mean_set_size": float(upper["mean_set_size"])}
        if key in unique:
            if unique[key] != normalized:
                raise ValueError(f"conflicting duplicate condition row: {key}")
            continue
        unique[key] = normalized

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for (dataset, _corruption, _severity, _seed, method), value in unique.items():
        grouped[(dataset, method)].append(value)
    summary: dict[str, dict[str, dict]] = defaultdict(dict)
    for (dataset, method), values in sorted(grouped.items()):
        count = len(values)
        summary[dataset][method] = {
            "count": count,
            "mean_upper_bin_id": sum(item["bin"] for item in values) / count,
            "mean_upper_bin_coverage": sum(item["coverage"] for item in values) / count,
            "mean_upper_bin_set_size": sum(item["mean_set_size"] for item in values) / count,
            "mean_upper_bin_count": sum(item["count"] for item in values) / count,
        }
    return dict(summary)


def _load_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(payload.get("rows", []))
    return rows


def write_markdown(summary: dict, output: Path) -> None:
    lines = [
        "# Upper proxy-risk-bin outcomes",
        "",
        "For each condition--seed row, this report selects the risk-bin metric with the largest bin index. It is an auxiliary, proxy-defined subgroup summary; it does not replace empirical worst-bin coverage and is not a conditional-coverage guarantee.",
        "",
        "| Dataset | Method | Rows | Mean upper-bin ID | Upper-bin coverage | Upper-bin mean set size | Mean upper-bin n |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, methods in summary.items():
        for method, value in methods.items():
            lines.append(
                f"| {dataset} | {method} | {value['count']} | {value['mean_upper_bin_id']:.2f} | "
                f"{value['mean_upper_bin_coverage']:.4f} | {value['mean_upper_bin_set_size']:.2f} | "
                f"{value['mean_upper_bin_count']:.1f} |"
            )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, action="append", type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()
    rows = _load_rows(args.input_json)
    summary = summarize_upper_risk_bins(rows)
    for output in (args.output_json, args.output_md):
        output.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(summary, args.output_md)


if __name__ == "__main__":
    main()
