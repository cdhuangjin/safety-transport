"""Deterministic, label-isolated temperature scaling utilities."""

import math

import numpy as np


def _validate(logits, labels):
    values = np.asarray(logits, dtype=float)
    targets = np.asarray(labels, dtype=int)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("logits must be a non-empty two-dimensional array")
    if targets.ndim != 1 or len(targets) != values.shape[0]:
        raise ValueError("labels must align with logits")
    if np.any(targets < 0) or np.any(targets >= values.shape[1]):
        raise ValueError("labels must be valid class indices")
    if not np.all(np.isfinite(values)):
        raise ValueError("logits must be finite")
    return values, targets


def apply_temperature(logits, temperature):
    values = np.asarray(logits, dtype=float)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("logits must be a finite two-dimensional array")
    if not math.isfinite(float(temperature)) or not 0.05 <= float(temperature) <= 20.0:
        raise ValueError("temperature must be between 0.05 and 20")
    scaled = values / float(temperature)
    scaled -= scaled.max(axis=1, keepdims=True)
    probabilities = np.exp(scaled)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def multiclass_nll(logits, labels):
    values, targets = _validate(logits, labels)
    probabilities = apply_temperature(values, 1.0)
    return float(-np.mean(np.log(np.maximum(probabilities[np.arange(len(targets)), targets], 1e-12))))


def fit_temperature(logits, labels, grid_size=2001):
    """Fit one scalar temperature by deterministic held-out-label grid search."""
    values, targets = _validate(logits, labels)
    if int(grid_size) < 2:
        raise ValueError("grid_size must be at least 2")
    temperatures = np.exp(np.linspace(math.log(0.05), math.log(20.0), int(grid_size)))
    best_temperature = 1.0
    best_loss = float("inf")
    for temperature in temperatures:
        probabilities = apply_temperature(values, float(temperature))
        loss = -np.mean(np.log(np.maximum(probabilities[np.arange(len(targets)), targets], 1e-12)))
        if loss < best_loss - 1e-12 or (abs(loss - best_loss) <= 1e-12 and temperature < best_temperature):
            best_loss = float(loss)
            best_temperature = float(temperature)
    return best_temperature
