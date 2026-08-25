#!/usr/bin/env python3
"""Summarize top-tier metrics for project 021 from canonical rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser


def summarize(rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["method"], []).append(row)

    def group_stats(items: list[dict]) -> dict:
        coverages = [item["coverage"] for item in items]
        worst = [item["worst_risk_bin_coverage"] for item in items]
        sizes = [item["mean_set_size"] for item in items]
        return {
            "conditions": len(items),
            "coverage_mean": sum(coverages) / len(coverages),
            "worst_bin_mean": sum(worst) / len(worst),
            "mean_set_size": sum(sizes) / len(sizes),
            "conditions_below_0_90": sum(1 for value in worst if value < 0.90),
        }

    corruption_summary = {}
    for corruption in sorted({row["corruption"] for row in rows}):
        corruption_summary[corruption] = {
            method: group_stats([row for row in rows if row["corruption"] == corruption and row["method"] == method])
            for method in groups
        }

    overall = {method: group_stats(items) for method, items in groups.items()}
    delta = {
        "worst_bin_delta": overall["safety"]["worst_bin_mean"] - overall["mondrian"]["worst_bin_mean"],
        "set_size_delta": overall["safety"]["mean_set_size"] - overall["mondrian"]["mean_set_size"],
    }

    return {
        "overall": overall,
        "corruption_summary": corruption_summary,
        "delta": delta,
        "top_tier_notes": [
            "当前 canonical 覆盖 75 条件，三类 corruption family（噪声/模糊/天气模拟）。",
            "已有 group-conditional worst-bin 和 conditions_below_0_90，可支撑条件覆盖讨论。",
            "下一步建议补齐 sample-conditional 覆盖与 spectral risk measure，以进入更强顶刊叙事。"
        ],
    }


def main() -> None:
    args = build_parser().parse_args()
    canonical = json.loads(Path(args.input).read_text(encoding="utf-8"))
    summary = summarize(canonical["per_condition_rows"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
