#!/usr/bin/env python3
"""Generate the frozen-data IJAR statistics, figures, and source-data files.

Only reads evaluation records; it never alters the frozen inputs or manuscript.
Run from any directory with: python generate_021_ijar_figures.py
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "05_运行记录"
OUT = ROOT / "06_分析与图表" / "ijar_submission"
SOURCE = ROOT / "07_论文" / "ijar_submission" / "figure_source_data"
BOOTSTRAP_SEED = 20260824
N_BOOTSTRAP = 10_000
METHOD_LABEL = {"safety": "Safety Transport", "mondrian": "Mondrian APS", "global_aps": "Global APS"}
COLORS = {"safety": "#0072B2", "mondrian": "#D55E00", "global_aps": "#666666"}
# Explicit, journal-ready export targets (used by ``save_figure`` below).
EXPORT_SUFFIXES = (".svg", ".pdf", ".tiff", ".png")


def read_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def finite(value, context: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value at {context}: {value!r}")
    return value


def validate_finite(obj, context="root"):
    if isinstance(obj, dict):
        for key, value in obj.items():
            validate_finite(value, f"{context}.{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            validate_finite(value, f"{context}[{index}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite output at {context}: {obj!r}")


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(rows[0])
    for row in rows:
        if list(row) != fields:
            raise ValueError(f"Inconsistent CSV fields for {path}")
        validate_finite(row, str(path))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def exact_paired_sign_test(deltas: list[float]) -> dict:
    nonzero = [x for x in deltas if x != 0]
    positive = sum(x > 0 for x in nonzero)
    negative = sum(x < 0 for x in nonzero)
    n = len(nonzero)
    if n == 0:
        p_value = 1.0
    else:
        k = min(positive, negative)
        p_value = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"n_pairs": len(deltas), "n_nonzero": n, "positive": positive,
            "negative": negative, "ties": len(deltas) - n,
            "p_value_two_sided": p_value}


def cluster_bootstrap(records: list[dict], cluster_key="corruption") -> tuple[float, float]:
    """Resample corruption clusters, retaining all condition-seed observations per draw."""
    grouped = defaultdict(list)
    for record in records:
        grouped[record[cluster_key]].append(record["delta_worst_bin"])
    clusters = sorted(grouped)
    if not clusters:
        raise ValueError("No clusters available for bootstrap")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = np.empty(N_BOOTSTRAP, dtype=float)
    for index in range(N_BOOTSTRAP):
        selected = rng.choice(clusters, size=len(clusters), replace=True)
        values = [value for cluster in selected for value in grouped[cluster]]
        estimates[index] = np.mean(values)
    if not np.isfinite(estimates).all():
        raise ValueError("Non-finite bootstrap estimate")
    return percentile(estimates.tolist(), 2.5), percentile(estimates.tolist(), 97.5)


def paired_records(rows: list[dict], dataset: str) -> list[dict]:
    by_key = defaultdict(dict)
    for row in rows:
        if row["dataset"] != dataset or row["method"] not in {"safety", "mondrian"}:
            continue
        key = (row["corruption"], int(row["severity"]), int(row["seed"]))
        by_key[key][row["method"]] = row
    output = []
    for (corruption, severity, seed), methods in sorted(by_key.items()):
        if set(methods) != {"safety", "mondrian"}:
            raise ValueError(f"Unmatched Safety/Mondrian pair in {dataset}: {(corruption, severity, seed)}")
        safety, mondrian = methods["safety"], methods["mondrian"]
        output.append({
            "dataset": dataset, "corruption": corruption, "severity": severity, "seed": seed,
            "safety_worst_bin": finite(safety["worst_risk_bin_coverage"], "safety worst bin"),
            "mondrian_worst_bin": finite(mondrian["worst_risk_bin_coverage"], "mondrian worst bin"),
            "delta_worst_bin": finite(safety["worst_risk_bin_coverage"], "safety") - finite(mondrian["worst_risk_bin_coverage"], "mondrian"),
        })
    return output


def expanded_records() -> list[dict]:
    raw = read_json(RUNS / "canonical_main_table_expanded.json")["rows"]
    output = []
    for row in raw:
        for method, prefix in (("safety", "safety"), ("mondrian", "mondrian"), ("global_aps", "global")):
            output.append({"dataset": "CIFAR-10-C", "corruption": row["corruption"],
                           "severity": int(row["severity"]), "seed": int(row["seed"]), "method": method,
                           "coverage": finite(row[f"{prefix}_coverage"], f"expanded {prefix} coverage"),
                           "mean_set_size": finite(row[f"{prefix}_set_size"], f"expanded {prefix} set size"),
                           "worst_risk_bin_coverage": finite(row[f"{prefix}_worst_bin"], f"expanded {prefix} worst bin")})
    return output


def ablation_rows(filename_pattern: str) -> list[dict]:
    folder = RUNS / "021_cifar100c_crossdomain"
    rows = []
    for path in sorted(folder.glob(filename_pattern)):
        rows.extend(read_json(path)["rows"])
    return [row for row in rows if row["method"] == "safety"]


def pair_ablation(baseline: list[dict], variant: list[dict], label: str) -> list[dict]:
    def indexed(rows):
        return {(row["corruption"], int(row["severity"]), int(row["seed"])): row for row in rows}
    base, var = indexed(baseline), indexed(variant)
    if set(base) != set(var):
        raise ValueError(f"Unmatched validated ablation pairs: {label}")
    output = []
    for key in sorted(base):
        a, b = base[key], var[key]
        output.append({"ablation": label, "corruption": key[0], "severity": key[1], "seed": key[2],
                       "full_worst_bin": finite(a["worst_risk_bin_coverage"], label),
                       "variant_worst_bin": finite(b["worst_risk_bin_coverage"], label),
                       "delta_worst_bin": finite(a["worst_risk_bin_coverage"], label) - finite(b["worst_risk_bin_coverage"], label),
                       "full_set_size": finite(a["mean_set_size"], label),
                       "variant_set_size": finite(b["mean_set_size"], label)})
    return output


def save_figure(fig, stem: str):
    for suffix, dpi in (("svg", None), ("pdf", None), ("tiff", 600), ("png", 600)):
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if dpi:
            kwargs["dpi"] = dpi
        fig.savefig(OUT / f"{stem}.{suffix}", **kwargs)
    plt.close(fig)


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 9,
                         "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})


def make_effect_figure(summary, c10_pairs):
    fig, (forest, condition) = plt.subplots(1, 2, figsize=(7.25, 3.35), constrained_layout=True,
                                             gridspec_kw={"width_ratios": [1.0, 1.45]})
    ordered = ["CIFAR-10-C", "CIFAR-100-C", "ImageNet-R"]
    for y, dataset in enumerate(ordered[::-1]):
        item = summary[dataset]
        forest.errorbar(item["delta_mean"] * 100, y,
                         xerr=[[item["delta_mean"] * 100 - item["bootstrap_ci95"][0] * 100],
                               [item["bootstrap_ci95"][1] * 100 - item["delta_mean"] * 100]],
                         fmt="o", ms=5, color=COLORS["safety"], capsize=2)
        forest.text(item["bootstrap_ci95"][1] * 100 + 0.6, y,
                    f"{item['delta_mean']*100:.1f} pp\nP={item['sign_test']['p_value_two_sided']:.2g}", va="center", fontsize=6.5)
    forest.axvline(0, color="black", lw=0.8)
    forest.set(yticks=range(3), yticklabels=ordered[::-1], xlabel="Safety − Mondrian worst-bin coverage (pp)", title="Dataset-level paired effect")
    forest.spines[["top", "right"]].set_visible(False)

    by_corruption = defaultdict(list)
    for row in c10_pairs:
        by_corruption[row["corruption"]].append(row["delta_worst_bin"])
    effects = sorted(((name, mean(values) * 100) for name, values in by_corruption.items()), key=lambda x: x[1])
    names, values = zip(*effects)
    ypos = np.arange(len(names))
    condition.hlines(ypos, 0, values, color="#8a8a8a", lw=1)
    condition.scatter(values, ypos, color=COLORS["safety"], s=22, zorder=3)
    condition.axvline(0, color="black", lw=0.8)
    condition.set(yticks=ypos, yticklabels=[name.replace("_", " ") for name in names],
                  xlabel="Mean paired difference (pp)", title="CIFAR-10-C, 19 corruption clusters")
    condition.spines[["top", "right"]].set_visible(False)
    save_figure(fig, "ijar_forest_condition_effect")


def make_pareto_figure(rows):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.65), constrained_layout=True, sharey=False)
    datasets = ["CIFAR-10-C", "CIFAR-100-C", "ImageNet-R"]
    for ax, dataset in zip(axes, datasets):
        for method in ("global_aps", "mondrian", "safety"):
            values = [row for row in rows if row["dataset"] == dataset and row["method"] == method]
            x = mean(row["mean_set_size"] for row in values)
            y = mean(row["coverage"] for row in values) * 100
            xerr = stdev([row["mean_set_size"] for row in values]) / math.sqrt(len(values)) if len(values) > 1 else 0
            yerr = stdev([row["coverage"] for row in values]) / math.sqrt(len(values)) * 100 if len(values) > 1 else 0
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o", ms=5, capsize=2, color=COLORS[method], label=METHOD_LABEL[method])
            ax.annotate(METHOD_LABEL[method].replace(" ", "\n"), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6)
        ax.set_title(dataset)
        ax.set_xlabel("Mean set size")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Coverage (%)")
    fig.suptitle("Coverage–efficiency trade-off (points: mean; bars: SEM)", fontsize=9)
    save_figure(fig, "ijar_pareto_coverage_set_size")


def make_ablation_figure(guard_pairs, sparse_pairs):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), constrained_layout=True)
    for ax, (title, pairs) in zip(axes, [("Transport-distance guard", guard_pairs), ("Sparse-bin merging (1% adaptation)", sparse_pairs)]):
        full = [x["full_worst_bin"] * 100 for x in pairs]
        variant = [x["variant_worst_bin"] * 100 for x in pairs]
        means = [mean(full), mean(variant)]
        sems = [stdev(full) / math.sqrt(len(full)), stdev(variant) / math.sqrt(len(variant))]
        ax.bar([0, 1], means, yerr=sems, capsize=3, color=[COLORS["safety"], "#999999"], width=0.62)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        for i, values in enumerate([full, variant]):
            ax.scatter(np.full(len(values), i) + rng.uniform(-.09, .09, len(values)), values, s=8, color="black", alpha=.35, zorder=3)
        test = exact_paired_sign_test([x["delta_worst_bin"] for x in pairs])
        ax.text(.5, max(means) + max(sems) + 1.0, f"Δ = {mean(x['delta_worst_bin'] for x in pairs)*100:.2f} pp\nexact sign P = {test['p_value_two_sided']:.3g}", ha="center", fontsize=7)
        ax.set_xticks([0, 1], ["Full Safety", "Ablated"])
        ax.set_ylim(min(min(full), min(variant)) - 4, max(max(full), max(variant)) + 7)
        ax.set_ylabel("Worst-bin coverage (%)")
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, "ijar_guard_sparse_bin_diagnostic")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    style()

    crossdomain = [{key: row[key] for key in ("dataset", "corruption", "severity", "seed", "method",
                                                "coverage", "mean_set_size", "worst_risk_bin_coverage")}
                   for row in read_json(RUNS / "crossdomain_canonical_main_table_submission_5seed.json")["rows"]]
    all_rows = expanded_records() + crossdomain
    for row in all_rows:
        validate_finite(row, "input row")
    datasets = ["CIFAR-10-C", "CIFAR-100-C", "ImageNet-R"]
    pair_rows = [pair for dataset in datasets for pair in paired_records(all_rows, dataset)]
    write_csv(SOURCE / "ijar_condition_seed_safety_minus_mondrian.csv", pair_rows)
    write_csv(SOURCE / "ijar_pareto_coverage_set_size.csv", all_rows)

    summaries = {}
    for dataset in datasets:
        pairs = [row for row in pair_rows if row["dataset"] == dataset]
        ci_low, ci_high = cluster_bootstrap(pairs)
        summaries[dataset] = {"n_condition_seed_pairs": len(pairs), "n_corruption_clusters": len({x['corruption'] for x in pairs}),
                              "delta_mean": mean(x["delta_worst_bin"] for x in pairs),
                              "bootstrap_method": "10,000 corruption-cluster resamples; seed 20260824",
                              "bootstrap_ci95": [ci_low, ci_high],
                              "sign_test": exact_paired_sign_test([x["delta_worst_bin"] for x in pairs])}

    full_c100 = [row for row in crossdomain if row["dataset"] == "CIFAR-100-C" and row["method"] == "safety"]
    guard_pairs = pair_ablation(full_c100, ablation_rows("ablation_no_distance_guard_seed*.json"), "transport_distance_guard")
    sparse_pairs = pair_ablation(ablation_rows("ablation_sparse_adaptation_seed*.json"), ablation_rows("ablation_sparse_adaptation_no_merge_seed*.json"), "sparse_bin_merging_1pct_adaptation")
    ablations = guard_pairs + sparse_pairs
    write_csv(SOURCE / "ijar_validated_ablation_condition_seed.csv", ablations)
    ablation_summary = {}
    for label, pairs in (("transport_distance_guard", guard_pairs), ("sparse_bin_merging_1pct_adaptation", sparse_pairs)):
        ablation_summary[label] = {"n_pairs": len(pairs), "delta_worst_bin_mean": mean(x["delta_worst_bin"] for x in pairs),
                                   "sign_test": exact_paired_sign_test([x["delta_worst_bin"] for x in pairs]),
                                   "validated_input_files": (["021_cifar100c_crossdomain/seed{5,17,29}.json", "021_cifar100c_crossdomain/ablation_no_distance_guard_seed{5,17,29}.json"] if label == "transport_distance_guard" else ["021_cifar100c_crossdomain/ablation_sparse_adaptation_seed{5,17,29}.json", "021_cifar100c_crossdomain/ablation_sparse_adaptation_no_merge_seed{5,17,29}.json"])}

    make_effect_figure(summaries, [x for x in pair_rows if x["dataset"] == "CIFAR-10-C"])
    make_pareto_figure(all_rows)
    make_ablation_figure(guard_pairs, sparse_pairs)

    report = {"status": "validated", "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": N_BOOTSTRAP,
              "inputs": ["05_运行记录/canonical_main_table_expanded.json", "05_运行记录/crossdomain_canonical_main_table_submission_5seed.json",
                         "05_运行记录/021_cifar100c_crossdomain/ablation_no_distance_guard_seed{5,17,29}.json",
                         "05_运行记录/021_cifar100c_crossdomain/ablation_sparse_adaptation{,_no_merge}_seed{5,17,29}.json"],
              "dataset_effects": summaries, "validated_ablations": ablation_summary,
              "figures": ["ijar_forest_condition_effect", "ijar_pareto_coverage_set_size", "ijar_guard_sparse_bin_diagnostic"],
              "validation": {"all_input_and_derived_values_finite": True, "matched_safety_mondrian_pairs": len(pair_rows), "matched_ablation_pairs": len(ablations)}}
    validate_finite(report)
    with (OUT / "ijar_statistics_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    markdown = ["# IJAR submission statistics and figures", "", "All reported inputs and derived values passed finite-value validation.", "", "## Safety − Mondrian worst-bin coverage", "", "| Dataset | Pairs | Mean difference | 95% cluster-bootstrap CI | Exact paired sign-test P |", "|---|---:|---:|---:|---:|"]
    for dataset in datasets:
        item = summaries[dataset]
        markdown.append(f"| {dataset} | {item['n_condition_seed_pairs']} | {item['delta_mean']*100:.2f} pp | [{item['bootstrap_ci95'][0]*100:.2f}, {item['bootstrap_ci95'][1]*100:.2f}] pp | {item['sign_test']['p_value_two_sided']:.3g} |")
    markdown += ["", "Bootstrap intervals use 10,000 corruption-cluster resamples with NumPy RNG seed 20260824. Exact two-sided paired sign tests discard zero differences and use the binomial null.", "", "## Validated ablation diagnostic", "", "| Ablation (full − ablated) | Pairs | Worst-bin difference | Exact paired sign-test P |", "|---|---:|---:|---:|"]
    for label, item in ablation_summary.items():
        markdown.append(f"| {label} | {item['n_pairs']} | {item['delta_worst_bin_mean']*100:.2f} pp | {item['sign_test']['p_value_two_sided']:.3g} |")
    markdown += ["", "The diagnostic uses only frozen, validated CIFAR-100-C ablation records; its source filenames are listed in the JSON summary. Figure source CSVs are in `07_论文/ijar_submission/figure_source_data/`."]
    (OUT / "ijar_statistics_summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps({"status": "validated", "output": str(OUT), "source": str(SOURCE), "pairs": len(pair_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
