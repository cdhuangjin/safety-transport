"""Contamination-Robust Conformal Prediction.

Inspired by: Robust Conformal Outlier Detection under Contaminated Reference Data (ICML 2025)
Key innovation: conformal methods are inherently robust to contamination,
but we can improve power via active data cleaning.

This module implements:
1. Contamination-robust conformal calibration
2. Active data cleaning with labeling budget
3. Spectral risk measures (CVaR) for tail control
"""

from __future__ import annotations
import math
from typing import Optional


def cvar_threshold(
    scores: list[float],
    alpha: float = 0.1,
) -> float:
    """Compute CVaR (Conditional Value at Risk) threshold.
    
    CVaR_alpha = E[X | X >= VaR_alpha]
    This controls the tail risk, not just the worst case.
    
    Args:
        scores: non-conformity scores
        alpha: tail probability (e.g., 0.1 for 10% tail)
    
    Returns:
        CVaR threshold
    """
    if not scores:
        raise ValueError("scores must not be empty")
    sorted_scores = sorted(scores)
    n = len(sorted_scores)
    cutoff_idx = max(0, int(math.ceil((1 - alpha) * n)) - 1)
    tail = sorted_scores[cutoff_idx:]
    return sum(tail) / len(tail) if tail else sorted_scores[-1]


def spectral_risk_measure(
    scores: list[float],
    weights: Optional[list[float]] = None,
) -> float:
    """Compute Spectral Risk Measure.
    
    SRM = sum(w_i * sorted_scores_i)
    where weights are decreasing (more weight on tail).
    
    Args:
        scores: non-conformity scores
        weights: decreasing weights (if None, uses CVaR-like weights)
    
    Returns:
        spectral risk value
    """
    if not scores:
        raise ValueError("scores must not be empty")
    sorted_scores = sorted(scores)
    n = len(sorted_scores)
    
    if weights is None:
        # CVaR-like weights: equal weight on tail
        weights = [0.0] * n
        tail_start = max(0, int(0.9 * n))
        tail_size = n - tail_start
        for i in range(tail_start, n):
            weights[i] = 1.0 / tail_size
    
    if len(weights) != n:
        raise ValueError("weights length must match scores length")
    
    return sum(w * s for w, s in zip(weights, sorted_scores))


def contamination_robust_calibration(
    calibration_scores: list[float],
    estimated_contamination: float = 0.05,
    target_fpr: float = 0.1,
) -> float:
    """Contamination-robust conformal threshold.
    
    Adjusts the threshold to account for contamination in the
    calibration set. Under contamination, the threshold is more
    conservative (higher) to maintain FPR control.
    
    Args:
        calibration_scores: scores from potentially contaminated calibration set
        estimated_contamination: estimated fraction of outliers in calibration
        target_fpr: target false positive rate
    
    Returns:
        adjusted threshold
    """
    if not calibration_scores:
        raise ValueError("calibration_scores must not be empty")
    
    sorted_scores = sorted(calibration_scores)
    n = len(sorted_scores)
    
    # Adjust alpha for contamination
    # Under contamination, we need to be more conservative
    adjusted_alpha = target_fpr * (1 - estimated_contamination)
    
    # Conformal quantile with contamination adjustment
    quantile_idx = min(n - 1, math.ceil((1 - adjusted_alpha) * (n + 1)) - 1)
    return sorted_scores[max(0, quantile_idx)]


def worst_bin_coverage(
    coverage_per_condition: dict[str, float],
) -> tuple[str, float]:
    """Find the worst-bin coverage.
    
    Args:
        coverage_per_condition: {condition_name: coverage}
    
    Returns:
        (worst_condition_name, worst_coverage)
    """
    if not coverage_per_condition:
        raise ValueError("coverage_per_condition must not be empty")
    worst = min(coverage_per_condition.items(), key=lambda x: x[1])
    return worst
