"""LP-ambiguity-inspired robust APS thresholding under unlabeled shift."""

from .conformal import aps_nonconformity, conformal_quantile
from .transport_conformal import unlabeled_score_proxy, wasserstein_1d_distance
from .transport_runtime import _bounded_set


def _histogram_tv(left, right, bins):
    low = min(left + right)
    high = max(left + right)
    if high <= low:
        return 0.0
    width = (high - low) / bins
    counts_left = [0] * bins
    counts_right = [0] * bins
    for value in left:
        counts_left[min(bins - 1, max(0, int((value - low) / width)))] += 1
    for value in right:
        counts_right[min(bins - 1, max(0, int((value - low) / width)))] += 1
    n_left, n_right = len(left), len(right)
    return 0.5 * sum(abs(a / n_left - b / n_right) for a, b in zip(counts_left, counts_right))


def fit_lp_robust_aps_policy(
    source_probabilities,
    source_labels,
    target_adaptation_probabilities,
    alpha,
    proxy_bins=20,
    rho_cap=0.25,
    epsilon_cap=0.25,
):
    if not source_probabilities or len(source_probabilities) != len(source_labels):
        raise ValueError("source probabilities and labels must be aligned and non-empty")
    if not target_adaptation_probabilities:
        raise ValueError("target adaptation probabilities must be non-empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    source_proxy = unlabeled_score_proxy(source_probabilities)
    target_proxy = unlabeled_score_proxy(target_adaptation_probabilities)
    distance = wasserstein_1d_distance(source_proxy, target_proxy)
    rho = min(float(rho_cap), _histogram_tv(source_proxy, target_proxy, proxy_bins))
    epsilon = min(float(epsilon_cap), float(distance))
    scores = [aps_nonconformity(row, label) for row, label in zip(source_probabilities, source_labels)]
    robust_alpha = max(1.0 / (len(scores) + 1.0), alpha - rho)
    threshold = min(1.0, conformal_quantile(scores, robust_alpha) + epsilon)
    return {
        "alpha": float(alpha),
        "robust_alpha": float(robust_alpha),
        "rho": float(rho),
        "epsilon": float(epsilon),
        "proxy_wasserstein": float(distance),
        "proxy_histogram_tv": float(rho),
        "threshold": float(threshold),
        "source_n": len(source_probabilities),
        "transport_adaptation_n": len(target_adaptation_probabilities),
        "proxy_bins": int(proxy_bins),
    }


def evaluate_lp_robust_aps_policy(probabilities, labels, policy, max_set_size):
    hits = 0
    total_size = 0
    for row, label in zip(probabilities, labels):
        prediction = _bounded_set(row, policy["threshold"], max_set_size)
        hits += int(int(label) in prediction)
        total_size += len(prediction)
    return {"coverage": hits / len(labels), "mean_set_size": total_size / len(labels)}
