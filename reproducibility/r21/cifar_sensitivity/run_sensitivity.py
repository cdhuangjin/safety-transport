"""Run the frozen one-factor sensitivity grid on archived probability caches."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance


OUT = Path(__file__).resolve().parent / "results"
ALPHA = 0.10
CONFIGS = []


def materials_root() -> Path:
    value = os.environ.get("PAPERSPINE_MATERIALS")
    if not value:
        raise RuntimeError(
            "Set PAPERSPINE_MATERIALS to the directory containing the archived "
            "20260923_* sensitivity input folders."
        )
    return Path(value).expanduser().resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0) or np.any(~np.isfinite(values)):
        raise ValueError("invalid probability rows")
    return values / totals


def candidate_scores(probabilities: np.ndarray, labels: np.ndarray, chunk: int = 512) -> np.ndarray:
    result = np.empty(len(labels), dtype=np.float64)
    class_ids = np.arange(probabilities.shape[1])[None, :]
    for start in range(0, len(labels), chunk):
        stop = min(start + chunk, len(labels))
        block = normalized(probabilities[start:stop])
        target = labels[start:stop]
        order = np.argsort(-block, axis=1, kind="stable")
        ordered = np.take_along_axis(block, order, axis=1)
        cumulative = np.minimum(1.0, np.cumsum(ordered, axis=1, dtype=np.float64))
        positions = np.argmax(order == target[:, None], axis=1)
        result[start:stop] = cumulative[np.arange(stop - start), positions]
    return result


def sorted_cumulative(probabilities: np.ndarray) -> np.ndarray:
    values = normalized(probabilities)
    order = np.argsort(-values, axis=1, kind="stable")
    ordered = np.take_along_axis(values, order, axis=1)
    return np.minimum(1.0, np.cumsum(ordered, axis=1, dtype=np.float64))


def proxy_values(probabilities: np.ndarray, mode: str, chunk: int = 512) -> np.ndarray:
    classes = probabilities.shape[1]
    values = np.empty(len(probabilities), dtype=np.float64)
    for start in range(0, len(probabilities), chunk):
        stop = min(start + chunk, len(probabilities))
        block = normalized(probabilities[start:stop])
        confidence_risk = 1.0 - block.max(axis=1)
        entropy_risk = -np.sum(block * np.log(np.maximum(block, 1e-12)), axis=1) / math.log(classes)
        if mode == "confidence":
            values[start:stop] = confidence_risk
        elif mode == "entropy":
            values[start:stop] = entropy_risk
        elif mode == "combined":
            values[start:stop] = 0.625 * confidence_risk + 0.375 * entropy_risk
        else:
            raise ValueError(f"unknown proxy mode: {mode}")
    return values


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    rank = min(len(scores), math.ceil((len(scores) + 1) * (1.0 - alpha)))
    return float(np.partition(scores, rank - 1)[rank - 1])


def quantile_edges(pooled: np.ndarray, bins: int) -> np.ndarray:
    ordered = np.sort(np.asarray(pooled, dtype=np.float64))
    n = len(ordered)
    if not n or bins < 1:
        raise ValueError("invalid pooled proxy or bin count")
    return np.asarray([ordered[0], *(ordered[(i * n) // bins] for i in range(1, bins)), ordered[-1]])


def bin_ids(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    if len(edges) == 2 and edges[0] == edges[1]:
        return np.zeros(len(values), dtype=np.int16)
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2).astype(np.int16)


def merge_sparse(edges: np.ndarray, target_proxy: np.ndarray, min_count: int) -> np.ndarray:
    result = list(map(float, edges))
    while len(result) > 2:
        counts = np.bincount(bin_ids(target_proxy, np.asarray(result)), minlength=len(result) - 1)
        sparse = np.flatnonzero(counts < min_count)
        if not len(sparse):
            break
        index = min(sparse.tolist(), key=lambda item: (counts[item], item))
        if index == 0:
            del result[1]
        elif index == len(counts) - 1:
            del result[-2]
        elif counts[index - 1] <= counts[index + 1]:
            del result[index]
        else:
            del result[index + 1]
    return np.asarray(result, dtype=np.float64)


def ks_distance(left: np.ndarray, right: np.ndarray) -> float:
    points = np.unique(np.concatenate((left, right)))
    a = np.sort(left)
    b = np.sort(right)
    cdf_a = np.searchsorted(a, points, side="right") / len(a)
    cdf_b = np.searchsorted(b, points, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def distance(left: np.ndarray, right: np.ndarray, metric: str) -> float:
    if not len(left) or not len(right):
        return 0.0
    if metric == "wasserstein":
        return float(wasserstein_distance(left, right))
    if metric == "ks":
        return ks_distance(left, right)
    raise ValueError(f"unknown distance metric: {metric}")


def histogram_weights(source_proxy: np.ndarray, target_proxy: np.ndarray) -> np.ndarray:
    low = float(min(source_proxy.min(), target_proxy.min()))
    high = float(max(source_proxy.max(), target_proxy.max()))
    if high <= low:
        return np.ones(len(source_proxy), dtype=np.float64)
    source_bin = np.minimum(9, np.maximum(0, ((source_proxy - low) / (high - low) * 10).astype(int)))
    target_bin = np.minimum(9, np.maximum(0, ((target_proxy - low) / (high - low) * 10).astype(int)))
    source_count = np.bincount(source_bin, minlength=10)
    target_count = np.bincount(target_bin, minlength=10)
    weights = (target_count[source_bin] + 1.0) / (source_count[source_bin] + 1.0)
    return weights / weights.mean()


def weighted_threshold(scores: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(scores, kind="stable")
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    index = min(len(order) - 1, int(np.searchsorted(cumulative, (1.0 - ALPHA) * cumulative[-1], side="left")))
    return float(scores[order[index]])


def fit_policy(
    source_scores: np.ndarray,
    source_proxy: np.ndarray,
    target_proxy: np.ndarray,
    config: dict,
) -> dict:
    global_q = conformal_quantile(source_scores)
    edges = quantile_edges(np.concatenate((source_proxy, target_proxy)), config["bins"])
    edges = merge_sparse(edges, target_proxy, config["min_count"])
    source_bins = bin_ids(source_proxy, edges)
    target_bins = bin_ids(target_proxy, edges)
    global_distance = distance(source_proxy, target_proxy, config["distance"])
    distances, local_q, source_counts, target_counts = [], [], [], []
    for group in range(len(edges) - 1):
        source_mask = source_bins == group
        target_mask = target_bins == group
        s_proxy = source_proxy[source_mask]
        t_proxy = target_proxy[target_mask]
        source_counts.append(int(source_mask.sum()))
        target_counts.append(int(target_mask.sum()))
        if not np.any(source_mask) or not np.any(target_mask):
            distances.append(0.0)
            local_q.append(global_q)
            continue
        distances.append(distance(s_proxy, t_proxy, config["distance"]))
        weights = histogram_weights(s_proxy, t_proxy)
        local_q.append(max(global_q, weighted_threshold(source_scores[source_mask], weights)))
    fallback = global_distance > config["guard"] or any(value > config["guard"] for value in distances)
    if fallback:
        safety_distance_limit = 0.75 * config["guard"]
        safety_sparse_limit = 0.10 * len(target_proxy)
        thresholds = [
            1.0 if local_distance >= safety_distance_limit or target_count <= safety_sparse_limit else global_q
            for local_distance, target_count in zip(distances, target_counts)
        ]
    else:
        thresholds = local_q
    return {
        "global_q": global_q,
        "edges": edges.tolist(),
        "thresholds": thresholds,
        "local_thresholds": local_q,
        "global_distance": global_distance,
        "bin_distances": distances,
        "source_bin_counts": source_counts,
        "adaptation_bin_counts": target_counts,
        "retained_bins": len(edges) - 1,
        "fallback": bool(fallback),
        "q1_bins": sum(float(q) >= 1.0 for q in thresholds),
        "min_count": config["min_count"],
        "guard": config["guard"],
        "distance": config["distance"],
        "proxy": config["proxy"],
    }


def evaluate(probabilities: np.ndarray, labels: np.ndarray, cumulative: np.ndarray, scores: np.ndarray,
             bins: np.ndarray, thresholds: list[float]) -> tuple[dict, np.ndarray, np.ndarray]:
    q = np.asarray(thresholds, dtype=np.float64)[bins]
    hits = scores <= q
    sizes = np.sum(cumulative <= q[:, None], axis=1).astype(np.int16)
    full = q >= 1.0
    hits[full] = True
    sizes[full] = probabilities.shape[1]
    bin_rows = []
    for group in np.unique(bins):
        selected = bins == group
        bin_rows.append({
            "bin": int(group), "n": int(selected.sum()),
            "coverage": float(hits[selected].mean()),
            "mean_set_size": float(sizes[selected].mean()),
            "full_set_rate": float(np.mean(sizes[selected] == probabilities.shape[1])),
        })
    metrics = {
        "coverage": float(hits.mean()),
        "worst_bin_coverage": min(row["coverage"] for row in bin_rows),
        "mean_set_size": float(sizes.mean()),
        "full_set_rate": float(np.mean(sizes == probabilities.shape[1])),
        "evaluable_bins": len(bin_rows),
        "risk_bin_metrics": bin_rows,
    }
    return metrics, hits.astype(np.uint8), sizes


def configs() -> list[dict]:
    base = {"guard": 0.125, "bins": 4, "min_count": 50, "adapt_fraction": 0.25,
            "proxy": "combined", "distance": "wasserstein"}
    rows = [{"config_id": "reference_guard_0.125", **base}]
    for value in (0.05, 0.10, 0.15, 0.20):
        rows.append({"config_id": f"guard_{value:.2f}", **{**base, "guard": value}})
    for value in (2, 6, 8):
        rows.append({"config_id": f"bins_{value}", **{**base, "bins": value}})
    for value in (25, 100):
        rows.append({"config_id": f"min_count_{value}", **{**base, "min_count": value}})
    for value in (0.10, 0.50):
        rows.append({"config_id": f"adapt_{value:.2f}", **{**base, "adapt_fraction": value}})
    for value in ("confidence", "entropy"):
        rows.append({"config_id": f"proxy_{value}", **{**base, "proxy": value}})
    rows.append({"config_id": "distance_ks", **{**base, "distance": "ks"}})
    if len(rows) != 15 or len({row["config_id"] for row in rows}) != 15:
        raise RuntimeError("unexpected prespecified grid")
    return rows


def cluster_bootstrap(records: list[dict], metric: str, dataset: str, seed: int = 20260926) -> dict:
    families = sorted({row["family"] for row in records})
    methods = {method: [] for method in ("global_aps", "safety")}
    for family in families:
        for method in methods:
            values = [row["metrics"][method][metric] for row in records if row["family"] == family]
            methods[method].append(float(np.mean(values)))
    g = np.asarray(methods["global_aps"])
    s = np.asarray(methods["safety"])
    paired = s - g
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(families), size=(50000, len(families)))
    boot = paired[draws].mean(axis=1)
    return {
        "families": families,
        "global_family_mean": float(g.mean()),
        "safety_family_mean": float(s.mean()),
        "safety_minus_global": float(paired.mean()),
        "paired_95pct_cluster_bootstrap_ci": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "bootstrap_replicates": 50000,
        "bootstrap_seed": seed,
        "unit": "corruption family; severity cells averaged within family",
    }


def scenario_records(records: list[dict], dataset: str) -> list[dict]:
    output = []
    for config in configs():
        subset = [row for row in records if row["config_id"] == config["config_id"]]
        if dataset in ("cifar100c_family_screen", "cifar100c_heldout_family"):
            worst = cluster_bootstrap(subset, "worst_bin_coverage", dataset)
            size = cluster_bootstrap(subset, "mean_set_size", dataset)
            output.append({"dataset": dataset, "config": config, "worst_bin": worst, "size": size,
                           "fallback_cells": sum(row["policy"]["fallback"] for row in subset),
                           "mean_retained_bins": float(np.mean([row["policy"]["retained_bins"] for row in subset])),
                           "q1_bin_uses": int(sum(row["policy"]["q1_bins"] for row in subset))})
        else:
            method_values = {}
            for method in ("global_aps", "safety"):
                vals = [row["metrics"][method] for row in subset]
                method_values[method] = {
                    metric: {"median": float(np.median([v[metric] for v in vals])),
                             "min": float(np.min([v[metric] for v in vals])),
                             "max": float(np.max([v[metric] for v in vals]))}
                    for metric in ("worst_bin_coverage", "mean_set_size", "coverage", "full_set_rate")
                }
            output.append({"dataset": dataset, "config": config, "by_method_seed_sensitivity": method_values,
                           "split_seeds": [row["seed"] for row in subset],
                           "fallback_splits": sum(row["policy"]["fallback"] for row in subset),
                           "mean_retained_bins": float(np.mean([row["policy"]["retained_bins"] for row in subset])),
                           "q1_bin_uses": int(sum(row["policy"]["q1_bins"] for row in subset)),
                           "interpretation": "same ImageNet-R images reused across split seeds; no independent-replication CI"})
    return output


def add_cifar_dataset(dataset_id: str, root: Path, records: list[dict], raw: dict) -> None:
    cache = root / "cache"
    with np.load(cache / "source_seed5.npz") as source:
        source_prob = np.asarray(source["probabilities"])
        source_labels = np.asarray(source["labels"], dtype=np.int64)
    source_scores = candidate_scores(source_prob, source_labels)
    proxy_source = {name: proxy_values(source_prob, name) for name in ("combined", "confidence", "entropy")}
    scenario_rows = []
    for target_file in sorted(cache.glob("*.npz")):
        if target_file.name == "source_seed5.npz":
            continue
        condition = target_file.stem
        family, severity_text = condition.rsplit("_s", 1)
        with np.load(target_file) as target:
            target_prob = np.asarray(target["probabilities"])
            target_labels = np.asarray(target["labels"], dtype=np.int64)
        if target_prob.shape[0] != 10000:
            raise ValueError(f"{condition}: expected 10,000 target rows")
        target_proxy = {name: proxy_values(target_prob, name) for name in ("combined", "confidence", "entropy")}
        eval_prob = target_prob[5000:]
        eval_labels = target_labels[5000:]
        eval_scores = candidate_scores(eval_prob, eval_labels)
        cumulative = sorted_cumulative(eval_prob)
        for config in configs():
            adapt_n = int(round(config["adapt_fraction"] * 10000))
            if adapt_n > 5000:
                raise RuntimeError("adaptation fraction exceeds the frozen reservoir")
            mode = config["proxy"]
            policy = fit_policy(source_scores, proxy_source[mode], target_proxy[mode][:adapt_n], config)
            edges = np.asarray(policy["edges"], dtype=np.float64)
            eval_bins = bin_ids(target_proxy[mode][5000:], edges)
            global_thresholds = [policy["global_q"]] * policy["retained_bins"]
            global_metrics, global_hit, global_size = evaluate(
                eval_prob, eval_labels, cumulative, eval_scores, eval_bins, global_thresholds)
            safety_metrics, safety_hit, safety_size = evaluate(
                eval_prob, eval_labels, cumulative, eval_scores, eval_bins, policy["thresholds"])
            row = {
                "dataset": dataset_id, "condition": condition, "family": family,
                "severity": int(severity_text), "config_id": config["config_id"],
                "seed": 5, "policy": policy,
                "metrics": {"global_aps": global_metrics, "safety": safety_metrics},
                "input_sha256": sha256(target_file),
            }
            records.append(row)
            trace = f"{dataset_id}__{condition}__{config['config_id']}"
            raw[f"{trace}__bins"] = eval_bins.astype(np.int16)
            raw[f"{trace}__global_hit"] = global_hit
            raw[f"{trace}__global_size"] = global_size
            raw[f"{trace}__safety_hit"] = safety_hit
            raw[f"{trace}__safety_size"] = safety_size
            scenario_rows.append(row)
    return


def add_imagenet_r(records: list[dict], raw: dict) -> None:
    root = materials_root() / "20260923_backbone_robustness" / "cache_convnext_full"
    source_path = root / "imagenet_val_probabilities.npz"
    target_path = root / "imagenet_r_probabilities.npz"
    with np.load(source_path) as source:
        source_prob = np.asarray(source["probabilities"])
        source_labels = np.asarray(source["labels"], dtype=np.int64)
    with np.load(target_path) as target:
        target_prob = np.asarray(target["probabilities"])
        target_labels = np.asarray(target["labels"], dtype=np.int64)
    source_scores = candidate_scores(source_prob, source_labels)
    proxy_source = {name: proxy_values(source_prob, name) for name in ("combined", "confidence", "entropy")}
    n = len(target_labels)
    if len(source_labels) != 50000 or n != 30000:
        raise ValueError("unexpected ImageNet-R cache dimensions")
    target_proxy_all = {name: proxy_values(target_prob, name) for name in ("combined", "confidence", "entropy")}
    for seed in (5, 17, 29, 41, 53):
        permutation = np.random.default_rng(seed).permutation(n)
        adaptation_reservoir = permutation[: n // 2]
        evaluation_indices = permutation[n // 2 :]
        eval_prob = target_prob[evaluation_indices]
        eval_labels = target_labels[evaluation_indices]
        eval_scores = candidate_scores(eval_prob, eval_labels)
        cumulative = sorted_cumulative(eval_prob)
        for config in configs():
            adapt_n = int(round(config["adapt_fraction"] * n))
            if adapt_n > len(adaptation_reservoir):
                raise RuntimeError("ImageNet-R adaptation fraction exceeds the frozen reservoir")
            mode = config["proxy"]
            adapt_indices = adaptation_reservoir[:adapt_n]
            policy = fit_policy(source_scores, proxy_source[mode], target_proxy_all[mode][adapt_indices], config)
            edges = np.asarray(policy["edges"], dtype=np.float64)
            eval_bins = bin_ids(target_proxy_all[mode][evaluation_indices], edges)
            global_thresholds = [policy["global_q"]] * policy["retained_bins"]
            global_metrics, global_hit, global_size = evaluate(eval_prob, eval_labels, cumulative, eval_scores, eval_bins, global_thresholds)
            safety_metrics, safety_hit, safety_size = evaluate(eval_prob, eval_labels, cumulative, eval_scores, eval_bins, policy["thresholds"])
            row = {
                "dataset": "imagenet_r_convnext_tiny", "condition": f"split_seed_{seed}",
                "family": "ImageNet-R", "severity": 0, "config_id": config["config_id"],
                "seed": seed, "policy": policy,
                "metrics": {"global_aps": global_metrics, "safety": safety_metrics},
                "source_sha256": sha256(source_path), "target_sha256": sha256(target_path),
            }
            records.append(row)
            trace = f"imagenet_r__seed_{seed}__{config['config_id']}"
            raw[f"{trace}__evaluation_indices"] = evaluation_indices.astype(np.int32)
            raw[f"{trace}__bins"] = eval_bins.astype(np.int16)
            raw[f"{trace}__global_hit"] = global_hit
            raw[f"{trace}__global_size"] = global_size
            raw[f"{trace}__safety_hit"] = safety_hit
            raw[f"{trace}__safety_size"] = safety_size


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    raw: dict[str, np.ndarray] = {}
    materials = materials_root()
    screen_root = materials / "20260923_cifar100c_family_screen"
    holdout_root = materials / "20260923_cifar100c_heldout_families"
    add_cifar_dataset("cifar100c_family_screen", screen_root, records, raw)
    add_cifar_dataset("cifar100c_heldout_family", holdout_root, records, raw)
    add_imagenet_r(records, raw)
    (OUT / "sensitivity_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "sensitivity_per_example_traces.npz", **raw)
    summaries = []
    for dataset in ("cifar100c_family_screen", "cifar100c_heldout_family", "imagenet_r_convnext_tiny"):
        subset = [row for row in records if row["dataset"] == dataset]
        summaries.extend(scenario_records(subset, dataset))
    (OUT / "sensitivity_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    manifest = {
        "protocol_sha256": sha256(Path(__file__).with_name("p1_sensitivity_protocol.md")),
        "code_sha256": sha256(Path(__file__)),
        "records_sha256": sha256(OUT / "sensitivity_records.json"),
        "traces_sha256": sha256(OUT / "sensitivity_per_example_traces.npz"),
        "input_cache_sha256": {
            "cifar100c_family_screen_source": sha256(screen_root / "cache" / "source_seed5.npz"),
            "cifar100c_heldout_family_source": sha256(holdout_root / "cache" / "source_seed5.npz"),
            "imagenet_r_source": sha256(materials / "20260923_backbone_robustness" / "cache_convnext_full" / "imagenet_val_probabilities.npz"),
            "imagenet_r_target": sha256(materials / "20260923_backbone_robustness" / "cache_convnext_full" / "imagenet_r_probabilities.npz"),
        },
        "families_screen": sorted({r["family"] for r in records if r["dataset"] == "cifar100c_family_screen"}),
        "families_holdout": sorted({r["family"] for r in records if r["dataset"] == "cifar100c_heldout_family"}),
        "imagenet_r_split_seeds": [5, 17, 29, 41, 53],
        "unique_configs": len(configs()),
    }
    (OUT / "sensitivity_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"records": len(records), "configs": len(configs()), "trace_arrays": len(raw),
                      "summary_rows": len(summaries), "output_dir": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
