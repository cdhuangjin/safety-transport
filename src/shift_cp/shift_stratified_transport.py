"""Conservative unlabeled shift-stratified transport calibration."""

from bisect import bisect_right

from .conformal import aps_nonconformity
from .methods import calibrate_split_aps
from .transport_conformal import transport_weighted_threshold, unlabeled_score_proxy, wasserstein_1d_distance
from .transport_runtime import _bounded_set


def _proxy(probabilities, mode="model", augmented_probabilities=None):
    values = unlabeled_score_proxy(probabilities)
    if mode == "model":
        return values
    if mode == "fused":
        from .risk_score_fusion import fused_risk_scores
        return fused_risk_scores(probabilities)
    if mode == "consistency":
        from .risk_score_fusion import consistency_risk_scores
        if augmented_probabilities is None:
            raise ValueError("augmented probabilities are required for consistency mode")
        return consistency_risk_scores(probabilities, augmented_probabilities)
    raise ValueError("proxy mode must be model or fused")


def _quantile_edges(values, bins):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("proxy values must not be empty")
    if bins < 1:
        raise ValueError("bins must be positive")
    if bins == 1:
        return [ordered[0], ordered[-1]]
    edges = [ordered[0]]
    n = len(ordered)
    for index in range(1, bins):
        edges.append(ordered[min(n - 1, (index * n) // bins)])
    edges.append(ordered[-1])
    return edges


def _bucket(value, edges):
    if len(edges) <= 2 and edges[0] == edges[-1]:
        return 0
    return min(len(edges) - 2, max(0, bisect_right(edges, float(value)) - 1))


def _merge_sparse_edges(source_proxy, target_proxy, edges, minimum_target_count):
    """Merge adjacent bins until every target adaptation bin is sufficiently populated."""
    if minimum_target_count <= 0:
        return edges
    edges = list(edges)
    while len(edges) > 2:
        counts = [0] * (len(edges) - 1)
        for value in target_proxy:
            counts[_bucket(value, edges)] += 1
        sparse = [index for index, count in enumerate(counts) if count < minimum_target_count]
        if not sparse:
            break
        index = min(sparse, key=lambda item: counts[item])
        if index == 0:
            del edges[1]
        elif index == len(counts) - 1:
            del edges[-2]
        elif counts[index - 1] <= counts[index + 1]:
            del edges[index]
        else:
            del edges[index + 1]
    return edges


def _effective_sample_size(weights):
    total = sum(float(value) for value in weights)
    square = sum(float(value) ** 2 for value in weights)
    return 0.0 if square <= 0.0 else total * total / square


def fit_shift_stratified_transport_policy(
    source_probabilities,
    source_labels,
    target_adaptation_probabilities,
    alpha,
    bins=4,
    distance_guard=0.10,
    transport_bins=10,
    proxy_mode="model",
    source_augmented_probabilities=None,
    target_adaptation_augmented_probabilities=None,
    minimum_target_bin_count=0,
    safety_distance_fraction=0.0,
    safety_target_fraction=0.0,
    bin_edge_source="source_target",
    fallback_mode="hard",
):
    if not source_probabilities or len(source_probabilities) != len(source_labels):
        raise ValueError("source probabilities and labels must be aligned and non-empty")
    if not target_adaptation_probabilities:
        raise ValueError("target adaptation probabilities must be non-empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if distance_guard <= 0.0:
        raise ValueError("distance_guard must be positive")
    if not 0.0 <= safety_distance_fraction <= 1.0:
        raise ValueError("safety_distance_fraction must be between 0 and 1")
    if not 0.0 <= safety_target_fraction <= 1.0:
        raise ValueError("safety_target_fraction must be between 0 and 1")
    if bin_edge_source not in {"source_target", "source"}:
        raise ValueError("bin_edge_source must be source_target or source")
    if fallback_mode not in {"hard", "smooth"}:
        raise ValueError("fallback_mode must be hard or smooth")
    source_proxy = _proxy(source_probabilities, proxy_mode, source_augmented_probabilities)
    target_proxy = _proxy(
        target_adaptation_probabilities,
        proxy_mode,
        target_adaptation_augmented_probabilities,
    )
    edge_values = source_proxy if bin_edge_source == "source" else source_proxy + target_proxy
    edges = _quantile_edges(edge_values, bins)
    edges = _merge_sparse_edges(source_proxy, target_proxy, edges, minimum_target_bin_count)
    source_scores = [aps_nonconformity(row, label) for row, label in zip(source_probabilities, source_labels)]
    global_threshold = calibrate_split_aps(source_probabilities, source_labels, alpha)
    thresholds, distances, effective_sizes, source_counts, target_counts = [], [], [], [], []
    global_distance = wasserstein_1d_distance(source_proxy, target_proxy)
    fallback = global_distance > distance_guard
    for index in range(len(edges) - 1):
        source_indices = [i for i, value in enumerate(source_proxy) if _bucket(value, edges) == index]
        target_values = [value for value in target_proxy if _bucket(value, edges) == index]
        source_counts.append(len(source_indices))
        target_counts.append(len(target_values))
        if not source_indices or not target_values:
            thresholds.append(float(global_threshold))
            distances.append(0.0)
            effective_sizes.append(float(len(source_indices)))
            continue
        result = transport_weighted_threshold(
            [source_scores[i] for i in source_indices],
            [source_proxy[i] for i in source_indices],
            target_values,
            alpha,
            bins=transport_bins,
        )
        distances.append(float(result["transport_distance"]))
        effective_sizes.append(_effective_sample_size(result["weights"]))
        if result["transport_distance"] > distance_guard:
            fallback = True
        thresholds.append(max(float(global_threshold), float(result["threshold"])))
    local_thresholds = list(thresholds)
    if fallback:
        thresholds = [float(global_threshold)] * (len(edges) - 1)
        if fallback_mode == "smooth":
            thresholds = [
                float(global_threshold) + max(0.0, 1.0 - distance / distance_guard) * (local - float(global_threshold))
                for local, distance in zip(local_thresholds, distances)
            ]
        elif safety_distance_fraction > 0.0:
            safety_limit = distance_guard * safety_distance_fraction
            sparse_limit = len(target_adaptation_probabilities) * safety_target_fraction
            thresholds = [
                1.0 if distance >= safety_limit or (
                    safety_target_fraction > 0.0 and count <= sparse_limit
                ) else threshold
                for threshold, distance, count in zip(thresholds, distances, target_counts)
            ]
    return {
        "alpha": float(alpha),
        "bins": len(edges) - 1,
        "proxy_mode": proxy_mode,
        "bin_edge_source": bin_edge_source,
        "proxy_edges": [float(value) for value in edges],
        "class_threshold": float(global_threshold),
        "thresholds": thresholds,
        "transport_distance": distances,
        "global_transport_distance": float(global_distance),
        "effective_sample_size": effective_sizes,
        "source_bin_counts": source_counts,
        "target_bin_counts": target_counts,
        "distance_guard": float(distance_guard),
        "fallback_global": bool(fallback),
        "fallback_mode": fallback_mode,
        "transport_adaptation_n": len(target_adaptation_probabilities),
        "minimum_target_bin_count": int(minimum_target_bin_count),
        "safety_distance_fraction": float(safety_distance_fraction),
        "safety_target_fraction": float(safety_target_fraction),
    }


def evaluate_shift_stratified_transport_policy(
    probabilities, labels, policy, max_set_size, augmented_probabilities=None
):
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("evaluation probabilities and labels must be aligned and non-empty")
    proxies = _proxy(probabilities, policy["proxy_mode"], augmented_probabilities)
    hits = [0] * policy["bins"]
    counts = [0] * policy["bins"]
    sizes = [0.0] * policy["bins"]
    for row, label, proxy in zip(probabilities, labels, proxies):
        bucket = _bucket(proxy, policy["proxy_edges"])
        prediction = _bounded_set(row, policy["thresholds"][bucket], max_set_size)
        counts[bucket] += 1
        hits[bucket] += int(int(label) in prediction)
        sizes[bucket] += len(prediction)
    metrics = [
        {
            "bin": index,
            "count": counts[index],
            "coverage": hits[index] / max(1, counts[index]),
            "mean_set_size": sizes[index] / max(1, counts[index]),
        }
        for index in range(policy["bins"])
    ]
    return {
        "coverage": sum(hits) / len(labels),
        "mean_set_size": sum(sizes) / len(labels),
        "risk_bin_metrics": metrics,
    }
