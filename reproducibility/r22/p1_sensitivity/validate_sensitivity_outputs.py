from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
records = json.loads((OUT / "sensitivity_records.json").read_text(encoding="utf-8"))
summaries = json.loads((OUT / "sensitivity_summary.json").read_text(encoding="utf-8"))
trace_path = OUT / "sensitivity_per_example_traces.npz"
with np.load(trace_path) as trace:
    keys = set(trace.files)
    counts = Counter()
    evaluated = 0
    q1_bins_used = 0
    worst_coverage_gap = 0.0
    max_fixed_bin_gap = 0.0
    per_dataset = Counter()
    split_indices = {}

    assert len(records) == 840, f"expected 840 records, got {len(records)}"
    assert len(summaries) == 45, f"expected 45 summary rows, got {len(summaries)}"
    for row in records:
        dataset = row["dataset"]
        condition = row["condition"]
        config = row["config_id"]
        policy = row["policy"]
        if dataset == "imagenet_r_convnext_tiny":
            prefix = f"imagenet_r__seed_{row['seed']}__{config}"
            expected_n, n_classes = 15000, 1000
            index_key = f"{prefix}__evaluation_indices"
            assert index_key in keys
            idx = trace[index_key]
            old = split_indices.setdefault(row["seed"], idx.copy())
            assert np.array_equal(old, idx), f"ImageNet-R evaluation split changed for seed {row['seed']}"
        else:
            prefix = f"{dataset}__{condition}__{config}"
            expected_n, n_classes = 5000, 100

        bins = trace[f"{prefix}__bins"].astype(int)
        global_hit = trace[f"{prefix}__global_hit"].astype(bool)
        safety_hit = trace[f"{prefix}__safety_hit"].astype(bool)
        global_size = trace[f"{prefix}__global_size"].astype(int)
        safety_size = trace[f"{prefix}__safety_size"].astype(int)
        assert all(a.shape == (expected_n,) for a in (bins, global_hit, safety_hit, global_size, safety_size)), (dataset, condition, config)
        assert len(policy["thresholds"]) == policy["retained_bins"]
        assert len(policy["local_thresholds"]) == policy["retained_bins"]
        assert len(policy["bin_distances"]) == policy["retained_bins"]
        assert len(policy["adaptation_bin_counts"]) == policy["retained_bins"]
        gq = float(policy["global_q"])
        thresholds = np.asarray(policy["thresholds"], dtype=float)
        local = np.asarray(policy["local_thresholds"], dtype=float)
        assert np.all(thresholds >= gq - 1e-15), (dataset, condition, config, "threshold below global")
        assert policy["q1_bins"] == int(np.sum(thresholds >= 1.0 - 1e-15))
        assert int(bins.min()) >= 0 and int(bins.max()) < len(thresholds)
        assert np.all(safety_size >= global_size), (dataset, condition, config, "pointwise set-size containment failed")
        assert np.all(safety_hit >= global_hit), (dataset, condition, config, "pointwise hit containment failed")
        for b in range(len(thresholds)):
            selected = bins == b
            if not np.any(selected):
                continue
            g_cov = float(global_hit[selected].mean())
            s_cov = float(safety_hit[selected].mean())
            gap = s_cov - g_cov
            max_fixed_bin_gap = min(max_fixed_bin_gap, gap)
            assert gap >= -1e-12, (dataset, condition, config, b, g_cov, s_cov)
            q = thresholds[b]
            assert q >= gq - 1e-15
            if q >= 1.0 - 1e-15:
                q1_bins_used += 1
                assert np.all(safety_size[selected] == n_classes), (dataset, condition, config, b, "q=1 did not return full support")
        gm = row["metrics"]["global_aps"]
        sm = row["metrics"]["safety"]
        for method, hit, size, reported in (
            ("global_aps", global_hit, global_size, gm),
            ("safety", safety_hit, safety_size, sm),
        ):
            assert abs(float(hit.mean()) - reported["coverage"]) < 1e-12
            assert abs(float(size.mean()) - reported["mean_set_size"]) < 1e-9
            bin_cov = [float(hit[bins == b].mean()) for b in np.unique(bins)]
            assert abs(min(bin_cov) - reported["worst_bin_coverage"]) < 1e-12
        counts[(dataset, config)] += 1
        per_dataset[dataset] += 1
        evaluated += expected_n

    expected_cells = {
        "cifar100c_family_screen": 24,
        "cifar100c_heldout_family": 27,
        "imagenet_r_convnext_tiny": 5,
    }
    for (dataset, config), n in counts.items():
        assert n == expected_cells[dataset], (dataset, config, n)
    assert len(counts) == 45
    assert set(split_indices) == {5, 17, 29, 41, 53}

validation = {
    "records_checked": len(records),
    "summary_rows_checked": len(summaries),
    "trace_arrays": len(keys),
    "evaluation_rows_across_configurations": evaluated,
    "records_by_dataset": dict(per_dataset),
    "fixed_bin_safety_ge_global_checks": len(records),
    "pointwise_hit_and_size_containment_checks": len(records),
    "q1_full_support_bin_uses_checked": q1_bins_used,
    "q1_support_sizes": {"CIFAR-100-C": 100, "ImageNet-R ConvNeXt-Tiny output": 1000},
    "passed": True,
    "protocol_sha256": hashlib.sha256((ROOT / "p1_sensitivity_protocol.md").read_bytes()).hexdigest(),
    "code_sha256": hashlib.sha256((ROOT / "run_sensitivity.py").read_bytes()).hexdigest(),
    "records_sha256": hashlib.sha256((OUT / "sensitivity_records.json").read_bytes()).hexdigest(),
    "traces_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
}
(OUT / "sensitivity_invariant_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
print(json.dumps(validation, indent=2))
