"""Label-free optimal-transport reweighted split conformal baseline.

This module implements the min/max auxiliary-distribution variant described by
Correia and Louizos (NeurIPS 2025) for classification.  Target adaptation
labels are deliberately absent from every public function signature.
"""

from __future__ import annotations

import math


def _validated_probability_matrix(probabilities, name):
    rows = [[float(value) for value in row] for row in probabilities]
    if not rows or not rows[0]:
        raise ValueError(f"{name} must be a non-empty probability matrix")
    width = len(rows[0])
    for row in rows:
        if len(row) != width:
            raise ValueError(f"{name} rows must have a shared class count")
        if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in row):
            raise ValueError(f"{name} values must be finite probabilities")
        if not math.isclose(sum(row), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"{name} rows must sum to one")
    return rows


def candidate_nonconformity_scores(probabilities):
    """Return the published classification score ``1 - p(c|x)`` for all classes."""
    rows = _validated_probability_matrix(probabilities, "probabilities")
    return [[1.0 - value for value in row] for row in rows]


def target_min_max_scores(target_probabilities):
    """Create strict min/max target-score auxiliaries without target labels."""
    candidates = candidate_nonconformity_scores(target_probabilities)
    return [min(row) for row in candidates], [max(row) for row in candidates]


def probability_threshold_prediction_set(probabilities, threshold):
    """Return all classes with probability at least a global conformal cutoff."""
    row = _validated_probability_matrix([probabilities], "probabilities")[0]
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    return [index for index, probability in enumerate(row) if probability >= threshold]


def _source_true_label_scores(source_probabilities, source_labels):
    source = _validated_probability_matrix(source_probabilities, "source_probabilities")
    labels = [int(label) for label in source_labels]
    if len(labels) != len(source):
        raise ValueError("source_labels must align with source_probabilities")
    if any(label < 0 or label >= len(source[0]) for label in labels):
        raise ValueError("source_labels contain an out-of-range class")
    return [1.0 - row[label] for row, label in zip(source, labels)], len(source[0])


def _scott_bandwidth(scores):
    """Scott bandwidth, scaled by 0.1 as in the paper's classification setting."""
    import torch

    n = scores.numel()
    standard_deviation = torch.std(scores, correction=1) if n > 1 else torch.tensor(0.0, dtype=scores.dtype)
    fallback = torch.tensor(0.05, dtype=scores.dtype)
    scale = torch.where(standard_deviation > 0, standard_deviation, fallback)
    return torch.clamp(0.1 * scale * (float(n) ** (-0.2)), min=1e-4)


def _reflected_gaussian_kde(grid, scores, weights, bandwidth):
    """Evaluate a weighted Gaussian KDE with reflection at 0 and 1."""
    import torch

    normalizer = bandwidth * math.sqrt(2.0 * math.pi)
    differences = (grid[:, None] - scores[None, :]) / bandwidth
    left_reflection = (grid[:, None] + scores[None, :]) / bandwidth
    right_reflection = (grid[:, None] - (2.0 - scores)[None, :]) / bandwidth
    kernels = torch.exp(-0.5 * differences.square())
    kernels += torch.exp(-0.5 * left_reflection.square())
    kernels += torch.exp(-0.5 * right_reflection.square())
    return (kernels * weights[None, :]).sum(dim=1) / normalizer


def _weighted_cdf(grid, source_scores, weights):
    return ((source_scores[None, :] <= grid[:, None]).to(weights.dtype) * weights[None, :]).sum(dim=1)


def _empirical_cdf(grid, scores):
    import torch

    return (scores[None, :] <= grid[:, None]).to(torch.float64).mean(dim=1)


def _weighted_cdf_bound(grid, source_scores, weights, lower, upper, bandwidth):
    density = _reflected_gaussian_kde(grid, source_scores, weights, bandwidth)
    source_cdf = _weighted_cdf(grid, source_scores, weights)
    lower_cdf, upper_cdf = _empirical_cdf(grid, lower), _empirical_cdf(grid, upper)
    integrand = density * (torch_abs(source_cdf - upper_cdf) + torch_abs(source_cdf - lower_cdf) + lower_cdf - upper_cdf)
    return 0.5 * integrand.mean()


def torch_abs(value):
    """Keep torch import local to the optional optimisation dependency."""
    return value.abs()


def _weighted_threshold(scores, weights, alpha):
    ranked = sorted(zip(scores, weights), key=lambda item: item[0])
    target_mass = 1.0 - float(alpha)
    # Algorithm 2 assigns an unnormalised weight one to a prospective test point.
    # With source weights summing to one, its normalised mass is 1/(n+1).
    source_mass = len(ranked) / (len(ranked) + 1.0)
    cumulative = 0.0
    for score, weight in ranked:
        cumulative += source_mass * float(weight)
        if cumulative >= target_mass:
            return float(score)
    return 1.0


def fit_ot_reweighted_conformal(
    source_probabilities,
    source_labels,
    target_probabilities,
    alpha,
    *,
    steps=1000,
    learning_rate=0.01,
    grid_size=256,
):
    """Fit free-form OT weights using only labelled source and unlabeled target inputs."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if int(steps) < 1 or float(learning_rate) <= 0.0 or int(grid_size) < 8:
        raise ValueError("steps, learning_rate, and grid_size are invalid")

    source_scores, source_classes = _source_true_label_scores(source_probabilities, source_labels)
    target = _validated_probability_matrix(target_probabilities, "target_probabilities")
    if len(target[0]) != source_classes:
        raise ValueError("source and target class counts must match")
    lower_scores, upper_scores = target_min_max_scores(target)

    import torch

    dtype, device = torch.float64, torch.device("cpu")
    source = torch.tensor(source_scores, dtype=dtype, device=device)
    lower = torch.tensor(lower_scores, dtype=dtype, device=device)
    upper = torch.tensor(upper_scores, dtype=dtype, device=device)
    grid = torch.linspace(0.0, 1.0, int(grid_size), dtype=dtype, device=device)
    logits = torch.zeros(source.numel(), dtype=dtype, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=float(learning_rate))

    for _ in range(int(steps)):
        optimizer.zero_grad()
        weights = torch.softmax(logits, dim=0)
        objective = _weighted_cdf_bound(grid, source, weights, lower, upper, _scott_bandwidth(source))
        objective.backward()
        optimizer.step()

    with torch.no_grad():
        weights = torch.softmax(logits, dim=0)
        objective = _weighted_cdf_bound(grid, source, weights, lower, upper, _scott_bandwidth(source))
    weight_values = [float(value) for value in weights.tolist()]
    score_threshold = _weighted_threshold(source_scores, weight_values, alpha)
    return {
        "weights": weight_values,
        "score_threshold": score_threshold,
        "probability_threshold": 1.0 - score_threshold,
        "objective": float(objective.item()),
        "auxiliary_mode": "min_max",
        "score": "one_minus_probability",
        "optimizer": {
            "name": "Adam",
            "steps": int(steps),
            "learning_rate": float(learning_rate),
            "grid_size": int(grid_size),
            "kde_bandwidth": "scott_x_0.1_reflection",
        },
    }
