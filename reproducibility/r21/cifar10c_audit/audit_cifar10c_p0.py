"""Recompute the CIFAR-10-C aggregate audit and expose APS set semantics."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def summarize_canonical(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for row in payload["rows"] if row.get("dataset") == "CIFAR-10-C"]
    methods = ("global_aps", "safety", "mondrian")
    by_method = {method: [row for row in rows if row["method"] == method] for method in methods}
    expected_conditions = {
        (row["corruption"], row["severity"], row["seed"])
        for row in by_method["global_aps"]
    }
    checks = {
        "row_counts": {method: len(items) for method, items in by_method.items()},
        "unique_conditions": len(expected_conditions),
        "method_condition_sets_match": all(
            {(r["corruption"], r["severity"], r["seed"]) for r in items}
            == expected_conditions
            for items in by_method.values()
        ),
    }
    metrics = ("coverage", "worst_risk_bin_coverage", "mean_set_size")
    means = {
        method: {
            metric: sum(row[metric] for row in items) / len(items)
            for metric in metrics
        }
        for method, items in by_method.items()
    }
    indexed = {
        method: {
            (row["corruption"], row["severity"], row["seed"]): row
            for row in by_method[method]
        }
        for method in methods
    }
    keys = sorted(expected_conditions)
    paired = {
        "safety_lower_worst_bin_than_global": sum(
            indexed["safety"][key]["worst_risk_bin_coverage"]
            < indexed["global_aps"][key]["worst_risk_bin_coverage"]
            for key in keys
        ),
        "safety_lower_marginal_coverage_than_global": sum(
            indexed["safety"][key]["coverage"] < indexed["global_aps"][key]["coverage"]
            for key in keys
        ),
        "safety_smaller_set_than_global": sum(
            indexed["safety"][key]["mean_set_size"]
            < indexed["global_aps"][key]["mean_set_size"]
            for key in keys
        ),
    }
    checks["expected_475_rows_per_method"] = all(
        checks["row_counts"][method] == 475 for method in methods
    )
    return {"checks": checks, "means": means, "paired_counts": paired}


def demonstrate_construction_mismatch() -> dict:
    probabilities = [0.6, 0.3, 0.1]
    global_q, safety_q = 0.7, 0.8
    cumulative = 0.0
    old_prefix = []
    for class_id, probability in sorted(
        enumerate(probabilities), key=lambda item: (-item[1], item[0])
    ):
        old_prefix.append(class_id)
        cumulative += probability
        if cumulative >= global_q:
            break

    def direct_score_set(threshold: float) -> list[int]:
        cumulative = 0.0
        scores: dict[int, float] = {}
        for class_id, probability in sorted(
            enumerate(probabilities), key=lambda item: (-item[1], item[0])
        ):
            cumulative += probability
            scores[class_id] = cumulative
        return [class_id for class_id in range(len(probabilities)) if scores[class_id] <= threshold]

    old_safety = direct_score_set(safety_q)
    corrected_global = direct_score_set(global_q)
    corrected_safety = direct_score_set(safety_q)
    return {
        "probabilities": probabilities,
        "global_q": global_q,
        "safety_q": safety_q,
        "old_global_prefix_set": old_prefix,
        "old_safety_score_threshold_set": old_safety,
        "old_global_subset_safety": set(old_prefix).issubset(old_safety),
        "corrected_global_score_threshold_set": corrected_global,
        "corrected_safety_score_threshold_set": corrected_safety,
        "corrected_global_subset_safety": set(corrected_global).issubset(corrected_safety),
    }


def summarize_57_cell_reanalysis(path: Path) -> dict:
    records = json.loads(path.read_text(encoding="utf-8"))
    return {
        "conditions": len(records),
        "families": len({row["family"] for row in records}),
        "severities": sorted({row["severity"] for row in records}),
        "separate_from_475_condition_seed_table": True,
        "records_contain_thresholds_or_per_example_traces": any(
            any(key in row for key in ("thresholds", "raw_evaluation", "evaluation_bins"))
            for row in records
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical", type=Path, default=Path(__file__).with_name("crossdomain_canonical_main_table_submission_5seed.json"))
    parser.add_argument("--reanalysis-57", type=Path, default=Path(__file__).with_name("all_results.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "canonical_475_cell_table": summarize_canonical(args.canonical),
        "separate_seed5_57_cell_reanalysis": summarize_57_cell_reanalysis(args.reanalysis_57),
        "aps_constructor_counterexample": demonstrate_construction_mismatch(),
        "interpretation": (
            "The canonical table's row counts and means can be recomputed, but its records do not carry "
            "per-example candidate scores, thresholds, or frozen evaluation-bin assignments. The helper-level "
            "constructor mismatch is verified; attribution of the historical 475-cell result to that mismatch "
            "requires the original run traces or a frozen rerun."
        ),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
