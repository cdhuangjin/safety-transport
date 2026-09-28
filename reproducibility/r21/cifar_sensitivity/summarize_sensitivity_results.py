from __future__ import annotations
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
records = json.loads((OUT / "sensitivity_records.json").read_text(encoding="utf-8"))
summaries = json.loads((OUT / "sensitivity_summary.json").read_text(encoding="utf-8"))
wcp = json.loads((OUT / "weighted_aps_baseline" / "weighted_aps_summary.json").read_text(encoding="utf-8"))
wcp_manifest = json.loads((OUT / "weighted_aps_baseline" / "weighted_aps_manifest.json").read_text(encoding="utf-8"))
sensitivity_manifest = json.loads((OUT / "sensitivity_manifest.json").read_text(encoding="utf-8"))

def family_mean(rows, method, metric):
    families = sorted({r["family"] for r in rows})
    return float(np.mean([np.mean([r["metrics"][method][metric] for r in rows if r["family"] == f]) for f in families]))

def fmt_ci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]"

parts = []
parts.append("# r19 Sensitivity and Weighted APS Results")
parts.append("")
parts.append("## Scope and analysis")
parts.append("")
parts.append("The prespecified 15-row one-factor grid was rerun under the corrected protocol. It contains 24 screened CIFAR-100-C condition cells (eight corruption families × severities 1/3/5), 27 held-out CIFAR-100-C cells (nine families × severities 1/3/5), and five ImageNet-R split-seed evaluations. CIFAR-100-C uses the fixed final 5,000 target examples for evaluation; the preceding 5,000 are an unlabeled adaptation reservoir. ImageNet-R uses the same 30,000 cached images across five seeded splits, with 15,000 evaluation images and an adaptation reservoir. The ImageNet-R splits measure split sensitivity and are not independent replications.")
parts.append("")
parts.append("For CIFAR-100-C, rows report family-equal means after averaging severity cells within family. The 95% intervals resample corruption families (50,000 bootstrap draws; seed 20260926). The primary endpoints are worst-bin coverage and mean set size. Marginal coverage is included descriptively. The screened family set is reused development evidence; the nine-family holdout is a separate previously reported family set, not a new untouched benchmark.")
parts.append("")
parts.append("All method comparisons use the same evaluation examples and risk-bin assignments within each cell/configuration. The corrected prediction sets use the same cumulative APS candidate score and direct threshold rule. The invariant audit covered all 840 cell/configuration records and 4,275 per-example trace arrays; it found no Safety-vs-Global pointwise hit/set-size or fixed-bin coverage violations, and every q=1 bin returned the full 100-class (CIFAR-100-C) or 1,000-class (ImageNet-R model output) support.")
parts.append("")
parts.append("## CIFAR-100-C family-screen sensitivity")
parts.append("")
parts.append("| Configuration | Worst-bin Global → Safety | Δ (95% family-cluster CI) | Set size Global → Safety | Δ (95% family-cluster CI) | Marginal coverage Global → Safety | Fallback cells | Mean retained bins | q=1 bin uses |")
parts.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for row in summaries:
    if row["dataset"] != "cifar100c_family_screen":
        continue
    cfg = row["config"]["config_id"]
    w, s = row["worst_bin"], row["size"]
    subset = [x for x in records if x["dataset"] == row["dataset"] and x["config_id"] == cfg]
    mg, ms = family_mean(subset, "global_aps", "coverage"), family_mean(subset, "safety", "coverage")
    parts.append(
        f"| {cfg} | {w['global_family_mean']:.3f} → {w['safety_family_mean']:.3f} | "
        f"{w['safety_minus_global']:+.3f} {fmt_ci(w['paired_95pct_cluster_bootstrap_ci'])} | "
        f"{s['global_family_mean']:.1f} → {s['safety_family_mean']:.1f} | "
        f"{s['safety_minus_global']:+.1f} {fmt_ci(s['paired_95pct_cluster_bootstrap_ci'])} | "
        f"{mg:.3f} → {ms:.3f} | {row['fallback_cells']}/24 | {row['mean_retained_bins']:.2f} | {row['q1_bin_uses']} |"
    )
parts.append("")
parts.append("## CIFAR-100-C nine-family holdout sensitivity")
parts.append("")
parts.append("| Configuration | Worst-bin Global → Safety | Δ (95% family-cluster CI) | Set size Global → Safety | Δ (95% family-cluster CI) | Marginal coverage Global → Safety | Fallback cells | Mean retained bins | q=1 bin uses |")
parts.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for row in summaries:
    if row["dataset"] != "cifar100c_heldout_family":
        continue
    cfg = row["config"]["config_id"]
    w, s = row["worst_bin"], row["size"]
    subset = [x for x in records if x["dataset"] == row["dataset"] and x["config_id"] == cfg]
    mg, ms = family_mean(subset, "global_aps", "coverage"), family_mean(subset, "safety", "coverage")
    parts.append(
        f"| {cfg} | {w['global_family_mean']:.3f} → {w['safety_family_mean']:.3f} | "
        f"{w['safety_minus_global']:+.3f} {fmt_ci(w['paired_95pct_cluster_bootstrap_ci'])} | "
        f"{s['global_family_mean']:.1f} → {s['safety_family_mean']:.1f} | "
        f"{s['safety_minus_global']:+.1f} {fmt_ci(s['paired_95pct_cluster_bootstrap_ci'])} | "
        f"{mg:.3f} → {ms:.3f} | {row['fallback_cells']}/27 | {row['mean_retained_bins']:.2f} | {row['q1_bin_uses']} |"
    )
parts.append("")
parts.append("## ImageNet-R split sensitivity")
parts.append("")
parts.append("Values are medians across the five reused splits; Δ columns show the median paired Safety-minus-Global difference followed by its split range. No inferential CI is reported.")
parts.append("")
parts.append("| Configuration | Worst-bin Global → Safety (median) | Paired Δ median [range] | Set size Global → Safety (median) | Paired Δ median [range] | Marginal coverage Global → Safety (median) | Safety full-set rate (median) | Fallback splits | Mean bins | q=1 bin uses |")
parts.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for row in summaries:
    if row["dataset"] != "imagenet_r_convnext_tiny":
        continue
    cfg = row["config"]["config_id"]
    subset = [x for x in records if x["dataset"] == row["dataset"] and x["config_id"] == cfg]
    paired = {}
    for metric in ("worst_bin_coverage", "mean_set_size"):
        paired[metric] = [x["metrics"]["safety"][metric] - x["metrics"]["global_aps"][metric] for x in subset]
    m = row["by_method_seed_sensitivity"]
    w0 = m["global_aps"]["worst_bin_coverage"]["median"]
    w1 = m["safety"]["worst_bin_coverage"]["median"]
    s0 = m["global_aps"]["mean_set_size"]["median"]
    s1 = m["safety"]["mean_set_size"]["median"]
    c0 = m["global_aps"]["coverage"]["median"]
    c1 = m["safety"]["coverage"]["median"]
    fs = m["safety"]["full_set_rate"]["median"]
    dw, ds = paired["worst_bin_coverage"], paired["mean_set_size"]
    parts.append(
        f"| {cfg} | {w0:.3f} → {w1:.3f} | {np.median(dw):+.3f} [{min(dw):+.3f}, {max(dw):+.3f}] | "
        f"{s0:.1f} → {s1:.1f} | {np.median(ds):+.1f} [{min(ds):+.1f}, {max(ds):+.1f}] | "
        f"{c0:.3f} → {c1:.3f} | {fs:.3f} | {row['fallback_splits']}/5 | {row['mean_retained_bins']:.2f} | {row['q1_bin_uses']} |"
    )
parts.append("")
parts.append("## Estimated density-ratio weighted APS on the nine-family holdout")
parts.append("")
parts.append("| Method | Marginal coverage | Worst-bin coverage | Mean set size | Full-set rate |")
parts.append("|---|---:|---:|---:|---:|")
for method, label in (("global_aps", "Global APS"), ("safety", "Safety Transport"), ("weighted_aps", "Estimated weighted APS")):
    v = wcp["mean"][method]
    parts.append(f"| {label} | {v['coverage']:.3f} | {v['worst_bin_coverage']:.3f} | {v['mean_set_size']:.1f} | {v['full_set_rate']:.3f} |")
parts.append("")
parts.append(f"Family-equal worst-bin differences: Safety − Global = {wcp['coverage_difference_safety_minus_global']['family_equal_difference']:+.3f} (95% family-cluster CI {fmt_ci(wcp['coverage_difference_safety_minus_global']['95pct_family_cluster_bootstrap_ci'])}); weighted APS − Global = {wcp['coverage_difference_weighted_aps_minus_global']['family_equal_difference']:+.3f} (95% family-cluster CI {fmt_ci(wcp['coverage_difference_weighted_aps_minus_global']['95pct_family_cluster_bootstrap_ci'])}). Mean source calibration-weight ESS was {wcp['mean_calibration_weight_ess']:.1f}/2,500, and {wcp['mean_infinite_threshold_rate']:.3f} of weighted APS test thresholds were infinite.")
parts.append("")
parts.append("This comparator uses a fixed StandardScaler plus logistic-regression domain classifier on log-clipped probability vectors; source calibration scores are weighted by the estimated source-to-target density ratio, and each test point receives its own weight at infinity in the weighted quantile. The domain model sees 2,500 unlabeled source and 2,500 unlabeled target adaptation rows; weighted APS calibrates on a disjoint 2,500 labeled source rows and evaluates on 5,000 target rows. This is an estimated-ratio diagnostic under a covariate-shift assumption. Probability-vector compression and estimated ratios mean the known-ratio finite-sample guarantee does not apply. The low observed coverage and high infinite-threshold rate are outcomes of this implementation/data setting, not evidence against weighted conformal prediction generally.")
parts.append("")
parts.append("## Interpretation and claim limits")
parts.append("")
parts.append("On both CIFAR-100-C family sets, Safety's family-mean worst-bin coverage exceeds Global APS in all 15 prespecified configurations; the family-cluster intervals for each paired difference are positive. The increase comes with larger prediction sets, with larger costs for more bins and for the KS sensitivity row. Thus these results support a bounded robustness statement for this policy/protocol, not a universal shift-coverage guarantee.")
parts.append("")
parts.append("ImageNet-R shows the same efficiency tradeoff and a parameter-dependent result: the two-bin configuration has no median worst-bin improvement, while other settings improve the median worst-bin endpoint with materially larger sets. All five split fits trigger the distance fallback, and some settings produce very large sets or high full-set rates. These seeds reuse the same target images.")
parts.append("")
parts.append("The historical 475-cell CIFAR-10-C table remains unresolved because the original run's per-example scores, thresholds, sample identifiers, frozen evaluation bins, and code/protocol hashes are unavailable. Its reported aggregate arithmetic is reproducible, but it is excluded from r19 efficacy claims until the original five-seed prediction run can be regenerated with traceable inputs and the corrected shared APS set builder.")
parts.append("")
parts.append("## Provenance")
parts.append("")
parts.append(f"- Sensitivity protocol SHA-256: {sensitivity_manifest['protocol_sha256']}")
parts.append(f"- Sensitivity code SHA-256: {sensitivity_manifest['code_sha256']}")
parts.append(f"- Sensitivity records SHA-256: {sensitivity_manifest['records_sha256']}")
parts.append(f"- Sensitivity per-example trace SHA-256: {sensitivity_manifest['traces_sha256']}")
parts.append("- Invariant audit: sensitivity_invariant_validation.json (840/840 cell/configuration checks passed).")
parts.append(f"- Weighted APS code SHA-256: {wcp_manifest['code_sha256']}; records SHA-256: {wcp_manifest['records_sha256']}; trace SHA-256: {wcp_manifest['traces_sha256']}.")
parts.append(f"- Weighted APS domain-source rows: {wcp_manifest['domain_source_examples']}; labeled calibration rows: {wcp_manifest['calibration_labels']}; target adaptation rows: {wcp_manifest['target_adaptation_examples']}; evaluation rows per condition: {wcp_manifest['evaluation_examples_per_condition']}.")
text = "\n".join(parts) + "\n"
(OUT / "P1_SENSITIVITY_RESULTS.md").write_text(text, encoding="utf-8")
print(f"wrote {OUT / 'P1_SENSITIVITY_RESULTS.md'} ({len(text)} chars)")
