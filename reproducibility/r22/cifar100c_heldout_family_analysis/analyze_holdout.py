from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
records = json.loads((ROOT / "all_results_1000.json").read_text(encoding="utf-8"))
verifier = json.loads((ROOT / "independent_reanalysis_1000.json").read_text(encoding="utf-8"))
gate500 = json.loads((ROOT / "gate_status_500.json").read_text(encoding="utf-8"))
gate1000 = json.loads((ROOT / "gate_status_1000.json").read_text(encoding="utf-8"))
assert verifier.get("status") == "exact_match"
assert verifier.get("conditions") == 27
assert verifier.get("method_rows") == 135
assert len(records) == 27
assert len({r["family"] for r in records}) == 9

methods = ["source_global", "source_mondrian", "safety", "ordinary_target_bin", "certified_target_bin"]
def metrics(row, method):
    x = row["rows"][method]
    return {"coverage": float(x["coverage"]),
            "worst_bin_coverage": float(x.get("worst_bin_coverage", x.get("worst_risk_bin_coverage"))),
            "mean_set_size": float(x["mean_set_size"])}

families = sorted({r["family"] for r in records})
fam = {m: {f: {} for f in families} for m in methods}
for m in methods:
    for f in families:
        rows = [r for r in records if r["family"] == f]
        for metric in ("coverage", "worst_bin_coverage", "mean_set_size"):
            fam[m][f][metric] = float(np.mean([metrics(r, m)[metric] for r in rows]))

rng = np.random.Generator(np.random.PCG64(20260926))
B = 50000
boot_idx = rng.integers(0, len(families), size=(B, len(families)))
def family_vector(method, metric):
    return np.asarray([fam[method][f][metric] for f in families], dtype=float)
def boot_mean(method, metric):
    a = family_vector(method, metric)
    return a[boot_idx].mean(axis=1)
def ci(x):
    return [float(v) for v in np.quantile(np.asarray(x), [0.025, 0.975])]

summary = {
    "analysis": "CIFAR-100-C held-out corruption-family reaggregation",
    "input_sha256": {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
        for n in ["all_results_1000.json", "all_results_500.json", "protocol.md",
                  "cache_manifest.json", "independent_reanalysis_1000.json", "independent_reanalysis_500.json"]},
    "provenance": {
        "independent_reanalysis_status_1000": verifier["status"],
        "verified_conditions": verifier["conditions"],
        "verified_method_rows": verifier["method_rows"],
        "evaluation_records_per_condition": verifier["evaluation_records_per_condition"],
        "independent_reanalysis_status_500": json.loads((ROOT / "independent_reanalysis_500.json").read_text(encoding="utf-8"))["status"]},
    "design": {"family_clusters": len(families), "conditions": len(records),
        "severity_levels_per_family": 3, "target_label_audit_budget_per_condition": [500, 1000],
        "bootstrap": {"unit": "corruption family; severities averaged within family",
            "replicates": B, "seed": 20260926, "interval": "percentile 95% cluster-bootstrap interval"}},
    "metrics": {}, "paired_safety_effects": {}, "per_family": {},
    "target_label_audit_gates": {"500": gate500, "1000": gate1000}}
for m in methods:
    summary["metrics"][m] = {}
    for metric in ("coverage", "worst_bin_coverage", "mean_set_size"):
        vals = np.asarray([metrics(r, m)[metric] for r in records])
        fb = family_vector(m, metric)
        summary["metrics"][m][metric] = {
            "condition_mean": float(vals.mean()), "family_equal_mean": float(fb.mean()),
            "cluster_bootstrap_95pct_ci": ci(boot_mean(m, metric)),
            "condition_median": float(np.median(vals)),
            "condition_q05_q95": [float(v) for v in np.quantile(vals, [0.05, 0.95])],
            "conditions_worst_bin_ge_0_90": int(sum(metrics(r,m)["worst_bin_coverage"] >= .90 for r in records))}
    summary["per_family"][m] = {f: fam[m][f] for f in families}

for baseline in ("source_global", "source_mondrian"):
    summary["paired_safety_effects"][f"safety_minus_{baseline}"] = {}
    for metric in ("coverage", "worst_bin_coverage", "mean_set_size"):
        delta = family_vector("safety", metric) - family_vector(baseline, metric)
        bs = boot_mean("safety", metric) - boot_mean(baseline, metric)
        summary["paired_safety_effects"][f"safety_minus_{baseline}"][metric] = {
            "family_equal_mean_difference": float(delta.mean()),
            "cluster_bootstrap_95pct_ci": ci(bs),
            "families_safety_higher": int((delta > 0).sum()),
            "families_equal": int((delta == 0).sum())}
    ratio = family_vector("safety", "mean_set_size") / family_vector(baseline, "mean_set_size")
    bs_ratio = boot_mean("safety", "mean_set_size") / boot_mean(baseline, "mean_set_size")
    summary["paired_safety_effects"][f"safety_over_{baseline}_set_size_ratio"] = {
        "family_equal_mean_ratio": float(ratio.mean()),
        "cluster_bootstrap_95pct_ci": ci(bs_ratio),
        "families_safety_smaller": int((ratio < 1).sum())}

summary["target_label_audit_gates"]["interpretation"] = (
    "These are separate target-labelled comparators, not evidence for the zero-label Safety Transport policy.")
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
lines = [
    "# CIFAR-100-C held-out family analysis", "",
    "This re-aggregates the frozen 27-condition, nine-family holdout. Inference summaries resample corruption families; three severity cells within each family are averaged before resampling.", "",
    f"- Independent reanalysis: exact match for {verifier['conditions']} conditions and {verifier['method_rows']} method rows.",
    f"- Design: {len(families)} families, {len(records)} severity conditions, 7,500 evaluation observations per condition.",
    "- The condition cells reuse the same underlying clean CIFAR-100 test images and are not treated as 27 independent datasets.", "",
    "## Primary zero-target-label comparison", "",
    "| Method | Worst-bin coverage (family mean, 95% cluster bootstrap CI) | Mean set size | Cells with worst-bin coverage >= 0.90 |",
    "|---|---:|---:|---:|"]
for m in ("source_global", "source_mondrian", "safety"):
    x = summary["metrics"][m]
    cov, size = x["worst_bin_coverage"], x["mean_set_size"]
    lines.append(f"| {m} | {cov['family_equal_mean']:.3f} [{cov['cluster_bootstrap_95pct_ci'][0]:.3f}, {cov['cluster_bootstrap_95pct_ci'][1]:.3f}] | {size['family_equal_mean']:.2f} | {cov['conditions_worst_bin_ge_0_90']}/27 |")
lines += ["", "## Label-audited comparator boundary", "",
    f"- 500 target labels/condition: gate {gate500['decision']}; certified target-bin calibration passed the worst-bin >=0.90 endpoint in {gate500['by_budget']['500']['worst_ge_90']}/27 conditions, was smaller than Safety in {gate500['by_budget']['500']['smaller_than_safety']}/27, and averaged {gate500['by_budget']['500']['mean_size']:.2f} labels.",
    f"- 1,000 target labels/condition: gate {gate1000['decision']}; certified target-bin calibration passed the endpoint in {gate1000['certified_coverage_conditions']}/27 conditions and averaged {gate1000['mean_certified_size']:.2f} labels versus Safety {gate1000['mean_safety_size']:.2f}.",
    "- These target-labelled policies are separate comparators, not validation of the zero-label Safety Transport policy.", "",
    "## Reproducibility", "",
    "Input hashes are recorded in summary.json. Run python analyze_holdout.py to regenerate the cluster summaries and this report."]
(ROOT / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"conditions":len(records),"families":len(families),
    "independent_verification":verifier["status"],"metrics":summary["metrics"],
    "paired_safety_effects":summary["paired_safety_effects"],
    "target_label_audit_gates":summary["target_label_audit_gates"]}, indent=2))
