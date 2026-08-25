"""Class-conditional APS thresholds with risk-adaptive set budgets."""

from .baselines import bounded_mondrian_set, fit_mondrian_thresholds
from .methods import calibrate_split_aps
from .risk_adaptive_budget import _policy_bucket, _quantile_edges, _upper_error, _risk_proxy


def fit_mondrian_risk_policy(
    probabilities, labels, budgets, alpha, delta, bins=1, proxy_mode="fused",
    proxy_seed=5, binning="range", min_bin_count=0,
    shrinkage=0.0,
    min_class_count=0,
):
    if len(probabilities) != len(labels) or len(probabilities) < 4:
        raise ValueError("probabilities and labels must be aligned and non-empty")
    split = max(1, len(probabilities) // 2)
    threshold_probabilities = probabilities[:split]
    threshold_labels = labels[:split]
    policy_probabilities = probabilities[split:]
    policy_labels = labels[split:]
    num_classes = len(probabilities[0])
    class_thresholds = fit_mondrian_thresholds(
        threshold_probabilities, threshold_labels, alpha, num_classes
    )
    global_threshold = calibrate_split_aps(threshold_probabilities, threshold_labels, alpha)
    class_counts = [sum(int(label) == class_id for label in threshold_labels) for class_id in range(num_classes)]
    if min_class_count and min(class_counts) < min_class_count:
        class_thresholds = [global_threshold] * num_classes
    elif shrinkage > 0:
        class_thresholds = [
            (count * threshold + shrinkage * global_threshold) / (count + shrinkage)
            for count, threshold in zip(class_counts, class_thresholds)
        ]
    proxies = _risk_proxy(policy_probabilities, proxy_mode, proxy_seed)
    if binning == "quantile":
        edges = _quantile_edges(proxies, bins)
        bucket = lambda value: min(len(edges) - 2, max(0, __import__("bisect").bisect_right(edges, value) - 1))
    else:
        low, high = min(proxies), max(proxies)
        bucket = lambda value: 0 if high <= low else min(bins - 1, max(0, int((value - low) / (high - low) * bins)))
        edges = None
    counts = [0] * bins
    errors = {(budget, index): 0 for budget in budgets for index in range(bins)}
    sizes = {(budget, index): 0.0 for budget in budgets for index in range(bins)}
    for row, label, proxy in zip(policy_probabilities, policy_labels, proxies):
        index = bucket(proxy)
        counts[index] += 1
        for budget in budgets:
            prediction = bounded_mondrian_set(row, class_thresholds, budget)
            errors[(budget, index)] += int(int(label) not in prediction)
            sizes[(budget, index)] += len(prediction)
    policies = []
    for index in range(bins):
        selected = None
        for budget in sorted(budgets):
            count = counts[index]
            if count == 0 or (min_bin_count and count < min_bin_count):
                continue
            upper = _upper_error(errors[(budget, index)], count, 0.05)
            if upper <= delta:
                selected = (budget, upper)
                break
        if selected is None:
            selected = (max(budgets), 1.0)
        policies.append({"budget": int(selected[0]), "upper_error": float(selected[1]), "feasible": selected[1] <= delta})
    return {
        "class_thresholds": [float(value) for value in class_thresholds],
        "budgets": [int(value) for value in budgets],
        "alpha": float(alpha), "delta": float(delta), "bins": int(bins),
        "proxy_mode": proxy_mode, "proxy_seed": int(proxy_seed),
        "shrinkage": float(shrinkage),
        "min_class_count": int(min_class_count),
        "binning": binning, "proxy_edges": edges, "bin_counts": counts,
        "bin_policies": policies,
    }


def evaluate_mondrian_risk_policy(probabilities, labels, policy):
    proxies = _risk_proxy(probabilities, policy["proxy_mode"], policy["proxy_seed"])
    edges = policy.get("proxy_edges")
    if edges:
        import bisect
        bucket = lambda value: min(len(edges) - 2, max(0, bisect.bisect_right(edges, value) - 1))
    else:
        low, high = min(proxies), max(proxies)
        bucket = lambda value: 0 if high <= low else min(policy["bins"] - 1, max(0, int((value - low) / (high - low) * policy["bins"])))
    thresholds = policy["class_thresholds"]
    hits = 0
    size_sum = 0.0
    per_bin = [{"count": 0, "hits": 0, "size": 0.0} for _ in policy["bin_policies"]]
    for row, label, proxy in zip(probabilities, labels, proxies):
        index = bucket(proxy)
        prediction = bounded_mondrian_set(row, thresholds, policy["bin_policies"][index]["budget"])
        hit = int(int(label) in prediction)
        hits += hit
        size_sum += len(prediction)
        per_bin[index]["count"] += 1
        per_bin[index]["hits"] += hit
        per_bin[index]["size"] += len(prediction)
    return {
        "coverage": hits / len(labels),
        "mean_set_size": size_sum / len(labels),
        "budgets": [item["budget"] for item in policy["bin_policies"]],
        "risk_bin_metrics": [
            {"bin": i, "count": item["count"], "coverage": item["hits"] / max(1, item["count"]),
             "mean_set_size": item["size"] / max(1, item["count"]), "budget": policy["bin_policies"][i]["budget"]}
            for i, item in enumerate(per_bin)
        ],
    }
