#!/usr/bin/env python3
"""Random-intercept sensitivity analysis for frozen CIFAR-10-C paired effects."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf


def extract_safety_mondrian_deltas(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        if row.get("dataset") != "CIFAR-10-C":
            continue
        key = (row["corruption"], row["severity"], row["seed"])
        grouped[key][row["method"]] = row
    output = []
    for (corruption, severity, seed), methods in sorted(grouped.items()):
        if not {"safety", "mondrian"} <= set(methods):
            raise ValueError(f"missing safety or mondrian for {(corruption, severity, seed)}")
        output.append({
            "corruption": corruption,
            "severity": severity,
            "seed": seed,
            "delta": float(methods["safety"]["worst_risk_bin_coverage"]) - float(methods["mondrian"]["worst_risk_bin_coverage"]),
        })
    if not output:
        raise ValueError("no CIFAR-10-C matched rows")
    return output


def fit_random_intercept(deltas: list[dict]) -> dict:
    frame = pd.DataFrame(deltas)
    result = smf.mixedlm("delta ~ 1", frame, groups=frame["corruption"]).fit(reml=True, method="bfgs")
    intercept = float(result.params["Intercept"])
    ci = result.conf_int().loc["Intercept"]
    return {
        "model": "delta ~ 1 + (1 | corruption)",
        "n_rows": int(len(frame)),
        "n_corruptions": int(frame["corruption"].nunique()),
        "converged": bool(result.converged),
        "intercept": intercept,
        "standard_error": float(result.bse["Intercept"]),
        "ci95": [float(ci.iloc[0]), float(ci.iloc[1])],
        "p_value": float(result.pvalues["Intercept"]),
        "random_intercept_variance": float(result.cov_re.iloc[0, 0]),
    }


def write_markdown(summary: dict, output: Path) -> None:
    lines = [
        "# CIFAR-10-C random-intercept sensitivity analysis",
        "",
        "Outcome: paired Safety Transport minus Mondrian APS worst-bin coverage. The model uses a corruption random intercept; severity and seed remain repeated within corruption. This is a model-based sensitivity analysis, complementary to the corruption-cluster bootstrap rather than evidence that all 475 rows are independent.",
        "",
        f"- Model: `{summary['model']}`",
        f"- Rows / corruption clusters: {summary['n_rows']} / {summary['n_corruptions']}",
        f"- Converged: {summary['converged']}",
        f"- Fixed intercept: {summary['intercept']:.6f} (SE {summary['standard_error']:.6f}; 95% CI [{summary['ci95'][0]:.6f}, {summary['ci95'][1]:.6f}]; Wald p={summary['p_value']:.3g})",
        f"- Random-intercept variance: {summary['random_intercept_variance']:.6f}",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()
    rows = json.loads(args.input.read_text(encoding="utf-8"))["rows"]
    summary = fit_random_intercept(extract_safety_mondrian_deltas(rows))
    for path in (args.output_json, args.output_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(summary, args.output_md)


if __name__ == "__main__":
    main()
