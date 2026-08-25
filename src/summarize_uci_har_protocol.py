#!/usr/bin/env python3
"""Summarize the predeclared UCI-HAR cross-subject protocol."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    methods = defaultdict(list)
    by_seed = defaultdict(dict)
    for row in rows:
        methods[row["method"]].append(row)
        by_seed[row["seed"]][row["method"]] = row
    method_summary = {method: {"count": len(values), "mean_coverage": sum(v["coverage"] for v in values)/len(values), "mean_worst_bin_coverage": sum(v["worst_risk_bin_coverage"] for v in values)/len(values), "mean_set_size": sum(v["mean_set_size"] for v in values)/len(values)} for method, values in methods.items()}
    paired = {}
    for baseline in ("global_aps", "mondrian", "ot_reweighted"):
        pairs = [(values["safety"], values[baseline]) for values in by_seed.values() if "safety" in values and baseline in values]
        if pairs:
            paired[baseline] = {"count": len(pairs), "mean_worst_bin_difference": sum(a["worst_risk_bin_coverage"]-b["worst_risk_bin_coverage"] for a,b in pairs)/len(pairs), "mean_set_size_difference": sum(a["mean_set_size"]-b["mean_set_size"] for a,b in pairs)/len(pairs)}
    return {"methods": method_summary, "safety_minus": paired}


def write_markdown(summary, output):
    lines = ["# UCI-HAR cross-subject non-image extension", "", "Source subjects 1--20 train the classifier and supply source calibration. Each of five disjoint target cohorts (subjects 21--22 through 29--30) is split into unlabeled adaptation and labelled evaluation halves. This is a small sensor-domain extension, not a deployment study or a formal conditional-coverage guarantee.", "", "| Method | Target cohorts | Marginal coverage | Worst-bin coverage | Mean set size |", "|---|---:|---:|---:|---:|"]
    for method in ("global_aps", "mondrian", "ot_reweighted", "safety"):
        value = summary["methods"][method]
        lines.append(f"| {method} | {value['count']} | {value['mean_coverage']:.4f} | {value['mean_worst_bin_coverage']:.4f} | {value['mean_set_size']:.2f} |")
    lines += ["", "| Paired comparison | Cohorts | Worst-bin difference | Set-size difference |", "|---|---:|---:|---:|"]
    for method, value in summary["safety_minus"].items():
        label = "Safety minus OT reweighted (exploratory)" if method == "ot_reweighted" else f"Safety minus {method}"
        lines.append(f"| {label} | {value['count']} | {value['mean_worst_bin_difference']:+.4f} | {value['mean_set_size_difference']:+.2f} |")
    output.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()
    summary = summarize(json.loads(args.input.read_text(encoding="utf-8"))["rows"])
    for path in (args.output_json, args.output_md): path.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(summary, args.output_md)


if __name__ == "__main__": main()
