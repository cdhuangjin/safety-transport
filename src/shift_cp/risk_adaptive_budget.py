"""Label-efficient, risk-aware adaptive prediction-set budgets."""

import math
import random
from bisect import bisect_right

from .methods import calibrate_split_aps
from .conformal import aps_nonconformity
from .target_calibration import select_target_calibration
from .transport_runtime import _bounded_set
from .transport_conformal import unlabeled_score_proxy
from .transport_conformal import transport_weighted_threshold


def _bucket(value, low, high, bins):
    if high <= low:
        return 0
    return min(bins - 1, max(0, int((value - low) / (high - low) * bins)))


def _quantile_edges(values, bins):
    """Return deterministic equal-mass bin edges, including endpoints."""
    ordered = sorted(float(value) for value in values)
    if not ordered or bins <= 1:
        return [ordered[0], ordered[-1]] if ordered else [0.0, 0.0]
    edges = [ordered[0]]
    n = len(ordered)
    for index in range(1, bins):
        position = min(n - 1, (index * n) // bins)
        edges.append(ordered[position])
    edges.append(ordered[-1])
    return edges


def _bucket_edges(value, edges):
    if len(edges) <= 2 and edges[0] == edges[-1]:
        return 0
    # Right-closed bins make tied proxy values deterministic and keep the
    # largest value in the final bin.
    return min(len(edges) - 2, max(0, bisect_right(edges, float(value)) - 1))


def _policy_bucket(value, policy):
    edges = policy.get("proxy_edges")
    if edges:
        return _bucket_edges(value, edges)
    return _bucket(value, policy["proxy_low"], policy["proxy_high"], policy["bins"])


def _upper_error(errors, count, confidence):
    if count == 0:
        return 1.0
    if errors == 0:
        return min(1.0, 1.0 - confidence ** (1.0 / count))
    empirical = errors / count
    log_term = math.log(2.0 / confidence)
    radius = math.sqrt(2.0 * empirical * log_term / count) + 3.0 * log_term / count
    return min(1.0, empirical + radius)


def _ranked_stats(probabilities):
    """Cache one ranking/cumulative pass for all threshold-budget candidates."""
    ranked = sorted(enumerate(probabilities), key=lambda item: (-item[1], item[0]))
    cumulative = 0.0
    cumulative_by_index = [0.0] * len(probabilities)
    cumulative_ranked = []
    rank_by_index = [0] * len(probabilities)
    for rank, (index, probability) in enumerate(ranked, start=1):
        cumulative += probability
        cumulative_by_index[index] = cumulative
        cumulative_ranked.append(cumulative)
        rank_by_index[index] = rank
    return cumulative_by_index, rank_by_index, ranked, cumulative_ranked


def _candidate_stats(probabilities, label, threshold, budget, cached=None):
    cumulative_by_index, rank_by_index, ranked, cumulative_ranked = cached or _ranked_stats(probabilities)
    eligible = bisect_right(cumulative_ranked, threshold)
    size = min(eligible, budget)
    hit = cumulative_by_index[label] <= threshold and rank_by_index[label] <= min(eligible, budget)
    return int(hit), float(size)


def _borrowed_upper_error(errors, count, global_errors, global_count, confidence, borrowing):
    """Pool global error evidence into each local bin conservatively.

    ``borrowing`` is a shrinkage strength, not a new guarantee: the pooled
    estimate is used for policy selection and the resulting policy must be
    validated on an untouched target set.
    """
    if borrowing <= 0.0 or count == 0 or global_count == 0:
        return _upper_error(errors, count, confidence)
    global_rate = global_errors / global_count
    effective_errors = errors + borrowing * count * global_rate
    effective_count = count * (1.0 + borrowing)
    return _upper_error(effective_errors, effective_count, confidence)


def _allocate_confidence(errors, counts, confidence, mode):
    if mode == "uniform":
        share = confidence / len(counts)
        return [share] * len(counts)
    if mode != "risk_adaptive":
        raise ValueError("allocation must be uniform or risk_adaptive")
    # Give more confidence mass to bins with lower observed error. The policy
    # remains exploratory and must be checked on untouched target labels.
    rates = [errors[i] / counts[i] if counts[i] else 1.0 for i in range(len(counts))]
    weights = [1.0 / (0.01 + rate) for rate in rates]
    total = sum(weights)
    return [confidence * weight / total for weight in weights]


def _risk_proxy(probabilities, mode="model", seed=5):
    values = list(unlabeled_score_proxy(probabilities))
    if mode == "model":
        return values
    if mode == "fused":
        from .risk_score_fusion import fused_risk_scores
        return fused_risk_scores(probabilities)
    if mode == "random":
        random.Random(seed).shuffle(values)
        return values
    raise ValueError("proxy mode must be model, fused, or random")


def fit_risk_adaptive_budget(
    probabilities, labels, budgets, alpha, delta, bins=4, confidence=0.05,
    borrowing=0.0, allocation="uniform",
):
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be aligned and non-empty")
    if not budgets or any(int(value) < 1 for value in budgets):
        raise ValueError("budgets must contain positive values")
    if not 0.0 < alpha < 1.0 or not 0.0 < delta < 1.0 or not 0.0 < confidence < 1.0:
        raise ValueError("alpha, delta, and confidence must be between 0 and 1")
    if not 0.0 <= borrowing <= 1.0:
        raise ValueError("borrowing must be between 0 and 1")
    if allocation not in {"uniform", "risk_adaptive"}:
        raise ValueError("allocation must be uniform or risk_adaptive")
    if bins < 1:
        raise ValueError("bins must be positive")
    split = max(1, len(probabilities) // 2)
    threshold_probabilities = probabilities[:split]
    threshold_labels = labels[:split]
    policy_probabilities = probabilities[split:]
    policy_labels = labels[split:]
    threshold = calibrate_split_aps(threshold_probabilities, threshold_labels, alpha)
    all_proxy = unlabeled_score_proxy(probabilities)
    low, high = min(all_proxy), max(all_proxy)
    counts = [0] * bins
    errors = {budget: [0] * bins for budget in budgets}
    cached_rows = [_ranked_stats(row) for row in policy_probabilities]
    for row_index, (row, label, proxy) in enumerate(zip(policy_probabilities, policy_labels, all_proxy[split:])):
        bucket = _bucket(proxy, low, high, bins)
        counts[bucket] += 1
        for budget in budgets:
            prediction = _bounded_set(row, threshold, budget)
            errors[budget][bucket] += int(label not in prediction)
    global_count = sum(counts)
    global_errors = {budget: sum(values) for budget, values in errors.items()}
    bin_policies = []
    for bucket in range(bins):
        selected = max(budgets)
        for budget in sorted(budgets):
            confidence_parts = _allocate_confidence(
                errors[budget], counts, confidence, allocation
            )
            if _borrowed_upper_error(
                errors[budget][bucket], counts[bucket], global_errors[budget],
                global_count, confidence_parts[bucket], borrowing
            ) <= delta:
                selected = budget
                break
        bin_policies.append(selected)
    return {
        "threshold": float(min(1.0, threshold)),
        "budgets": [int(value) for value in budgets],
        "delta": float(delta),
        "alpha": float(alpha),
        "confidence": float(confidence),
        "borrowing": float(borrowing),
        "allocation": allocation,
        "bins": int(bins),
        "proxy_low": float(low),
        "proxy_high": float(high),
        "bin_policies": bin_policies,
        "bin_counts": counts,
        "global_errors": global_errors,
        "global_count": global_count,
    }


def predict_adaptive_sets(calibration_probabilities, calibration_labels, target_probabilities, policy):
    del calibration_probabilities, calibration_labels
    target_proxy = _risk_proxy(target_probabilities, policy.get("proxy_mode", "model"), policy.get("proxy_seed", 5))
    selected_budgets = [
        policy["bin_policies"][_bucket(proxy, policy["proxy_low"], policy["proxy_high"], policy["bins"])]
        for proxy in target_proxy
    ]
    prediction_sets = [
        _bounded_set(row, policy["threshold"], budget)
        for row, budget in zip(target_probabilities, selected_budgets)
    ]
    return {"prediction_sets": prediction_sets, "selected_budgets": selected_budgets}


def fit_joint_risk_budget(
    probabilities, labels, budgets, alpha, delta, bins=4, confidence=0.05,
    threshold_multipliers=(1.0, 0.5, 0.25), proxy_mode="model", proxy_seed=5,
    borrowing=0.0, binning="range", min_bin_count=0,
    transport_target_probabilities=None, transport_bins=20,
):
    """Select a risk-controlled (threshold, budget) pair per proxy bin.

    The first target-label split calibrates several APS thresholds and the
    second split selects the smallest observed set-size pair whose bin-wise
    upper error is below ``delta``.  The selection is therefore label-efficient
    but deliberately requires untouched labels for validation in experiments.
    """
    if not threshold_multipliers or any(value <= 0.0 for value in threshold_multipliers):
        raise ValueError("threshold_multipliers must contain positive values")
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be aligned and non-empty")
    if not 0.0 <= borrowing <= 1.0:
        raise ValueError("borrowing must be between 0 and 1")
    if binning not in {"range", "quantile"}:
        raise ValueError("binning must be range or quantile")
    if min_bin_count < 0:
        raise ValueError("min_bin_count must be non-negative")
    if transport_bins < 2:
        raise ValueError("transport_bins must be at least 2")
    split = max(1, len(probabilities) // 2)
    threshold_probabilities = probabilities[:split]
    threshold_labels = labels[:split]
    policy_probabilities = probabilities[split:]
    policy_labels = labels[split:]
    thresholds = []
    transport_diagnostics = []
    for multiplier in threshold_multipliers:
        level = alpha * multiplier
        if transport_target_probabilities is None:
            threshold = calibrate_split_aps(threshold_probabilities, threshold_labels, level)
            transport_diagnostics.append(None)
        else:
            scores = [
                aps_nonconformity(row, label)
                for row, label in zip(threshold_probabilities, threshold_labels)
            ]
            result = transport_weighted_threshold(
                scores,
                unlabeled_score_proxy(threshold_probabilities),
                unlabeled_score_proxy(transport_target_probabilities),
                level,
                bins=transport_bins,
            )
            threshold = result["threshold"]
            transport_diagnostics.append({
                "transport_distance": result["transport_distance"],
                "bins": result["bins"],
            })
        thresholds.append(threshold)
    all_proxy = _risk_proxy(probabilities, proxy_mode, proxy_seed)
    low, high = min(all_proxy), max(all_proxy)
    # Quantile boundaries must be estimated on the policy split—the only
    # labeled sample used to estimate local risk. Using all roles can make a
    # distribution-shifted policy split collapse into a sparse tail bin.
    proxy_edges = _quantile_edges(all_proxy[split:], bins) if binning == "quantile" else None
    counts = [0] * bins
    candidates = []
    for threshold_index, threshold in enumerate(thresholds):
        for budget in sorted(budgets):
            candidates.append((threshold_index, int(budget), threshold))
    errors = {(ti, budget): [0] * bins for ti, budget, _ in candidates}
    sizes = {(ti, budget): [0.0] * bins for ti, budget, _ in candidates}
    cached_rows = [_ranked_stats(row) for row in policy_probabilities]
    for row_index, (row, label, proxy) in enumerate(zip(policy_probabilities, policy_labels, all_proxy[split:])):
        bucket = _bucket_edges(proxy, proxy_edges) if proxy_edges else _bucket(proxy, low, high, bins)
        counts[bucket] += 1
        for threshold_index, budget, threshold in candidates:
            key = (threshold_index, budget)
            hit, size = _candidate_stats(row, label, threshold, budget, cached_rows[row_index])
            errors[key][bucket] += 1 - hit
            sizes[key][bucket] += size
    global_count = sum(counts)
    global_errors = {
        key: sum(values) for key, values in errors.items()
    }
    confidence_part = confidence / bins
    bin_policies = []
    for bucket in range(bins):
        feasible = []
        for threshold_index, budget, threshold in candidates:
            key = (threshold_index, budget)
            upper = _borrowed_upper_error(
                errors[key][bucket], counts[bucket], global_errors[key],
                global_count, confidence_part, borrowing,
            )
            mean_size = sizes[key][bucket] / counts[bucket] if counts[bucket] else float("inf")
            feasible.append((upper <= delta, mean_size, threshold_index, budget, threshold, upper))
        valid = [item for item in feasible if item[0]]
        has_valid = bool(valid)
        if has_valid:
            chosen = min(valid, key=lambda item: (item[1], item[2], item[3]))
        else:
            # No empirical candidate satisfies the risk gate. Fall back to the
            # largest threshold and budget; choosing the smallest set here can
            # silently destroy coverage under severe shift.
            chosen = max(feasible, key=lambda item: (item[2], item[3]))
        _, _, threshold_index, budget, threshold, upper = chosen
        # Quantile bins are only used when they have enough calibration
        # evidence. Sparse bins fall back to the conservative largest budget
        # instead of producing an overconfident local estimate.
        if min_bin_count and counts[bucket] < min_bin_count:
            has_valid = False
            threshold_index = len(thresholds) - 1
            threshold = thresholds[-1]
            budget = max(budgets)
            upper = 1.0
        bin_policies.append({
            "feasible": has_valid,
            "threshold_index": int(threshold_index),
            "threshold": float(min(1.0, threshold)),
            "budget": int(budget),
            "upper_error": float(upper),
        })
    return {
        "thresholds": [float(min(1.0, value)) for value in thresholds],
        "threshold_multipliers": [float(value) for value in threshold_multipliers],
        "proxy_mode": proxy_mode,
        "proxy_seed": int(proxy_seed),
        "budgets": [int(value) for value in budgets],
        "delta": float(delta),
        "alpha": float(alpha),
        "confidence": float(confidence),
        "borrowing": float(borrowing),
        "bins": int(bins),
        "proxy_low": float(low),
        "proxy_high": float(high),
        "proxy_edges": [float(value) for value in proxy_edges] if proxy_edges else None,
        "binning": binning,
        "min_bin_count": int(min_bin_count),
        "transport_adaptation_n": 0 if transport_target_probabilities is None else len(transport_target_probabilities),
        "transport_bins": int(transport_bins),
        "transport_diagnostics": transport_diagnostics,
        "bin_policies": bin_policies,
        "bin_counts": counts,
    }


def predict_joint_adaptive_sets(target_probabilities, policy):
    target_proxy = _risk_proxy(
        target_probabilities, policy.get("proxy_mode", "model"), policy.get("proxy_seed", 5)
    )
    selected = [
        policy["bin_policies"][_policy_bucket(proxy, policy)]
        for proxy in target_proxy
    ]
    prediction_sets = [
        _bounded_set(row, item["threshold"], item["budget"])
        for row, item in zip(target_probabilities, selected)
    ]
    return {
        "prediction_sets": prediction_sets,
        "selected_budgets": [item["budget"] for item in selected],
        "selected_thresholds": [item["threshold"] for item in selected],
    }


def predict_safe_target_sets(target_probabilities, policy):
    """Serve only bins with an empirically feasible risk-controlled policy."""
    target_proxy = _risk_proxy(
        target_probabilities, policy.get("proxy_mode", "model"), policy.get("proxy_seed", 5)
    )
    selected = [
        policy["bin_policies"][_policy_bucket(proxy, policy)]
        for proxy in target_proxy
    ]
    prediction_sets = []
    abstained = []
    selected_budgets = []
    service_states = []
    max_budget = max(policy["budgets"])
    for row, item in zip(target_probabilities, selected):
        is_abstained = not item["feasible"]
        abstained.append(is_abstained)
        selected_budgets.append(item["budget"])
        service_states.append("abstain" if is_abstained else ("conservative-serve" if item["budget"] == max_budget else "serve"))
        prediction_sets.append([] if is_abstained else _bounded_set(row, item["threshold"], item["budget"]))
    return {
        "prediction_sets": prediction_sets,
        "selected_budgets": selected_budgets,
        "abstained": abstained,
        "service_states": service_states,
    }


def evaluate_safe_target_metrics(target_probabilities, target_labels, policy):
    """Fast metric-only evaluation; preserves the prediction-set semantics."""
    target_proxy = _risk_proxy(
        target_probabilities, policy.get("proxy_mode", "model"), policy.get("proxy_seed", 5)
    )
    total_hits = 0
    served_hits = 0
    served_count = 0
    abstained_count = 0
    served_size = 0.0
    bin_count = len(policy["bin_policies"])
    per_bin = [{
        "count": 0,
        "hits": 0,
        "served_count": 0,
        "served_hits": 0,
        "abstained_count": 0,
        "set_size_sum": 0.0,
    } for _ in range(bin_count)]
    for row, label, proxy in zip(target_probabilities, target_labels, target_proxy):
        bucket = _policy_bucket(proxy, policy)
        item = policy["bin_policies"][bucket]
        bin_stats = per_bin[bucket]
        bin_stats["count"] += 1
        if not item["feasible"]:
            abstained_count += 1
            bin_stats["abstained_count"] += 1
            continue
        hit, size = _candidate_stats(row, int(label), item["threshold"], item["budget"])
        total_hits += hit
        served_hits += hit
        served_count += 1
        served_size += size
        bin_stats["hits"] += hit
        bin_stats["served_hits"] += hit
        bin_stats["served_count"] += 1
        bin_stats["set_size_sum"] += size
    n = len(target_labels)
    risk_bin_metrics = []
    for index, (stats, item) in enumerate(zip(per_bin, policy["bin_policies"])):
        count = stats["count"]
        served = stats["served_count"]
        risk_bin_metrics.append({
            "bin": index,
            "count": count,
            "coverage": stats["hits"] / max(1, count),
            "service_coverage": stats["served_hits"] / max(1, served),
            "abstention_rate": stats["abstained_count"] / max(1, count),
            "mean_set_size": stats["set_size_sum"] / max(1, served),
            "served_count": served,
            "feasible": bool(item["feasible"]),
            "budget": int(item["budget"]),
            "threshold": float(item["threshold"]),
            "upper_error": float(item["upper_error"]),
        })
    return {
        "total_coverage": total_hits / n,
        "service_coverage": served_hits / max(1, served_count),
        "abstention_rate": abstained_count / n,
        "service_mean_set_size": served_size / max(1, served_count),
        "risk_bin_metrics": risk_bin_metrics,
    }
