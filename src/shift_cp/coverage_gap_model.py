"""Feature extraction and calibrated models for coverage-gap estimation."""

import math

from sklearn.ensemble import HistGradientBoostingRegressor


def _validate_probabilities(probabilities, name):
    if not probabilities:
        raise ValueError(f"{name} must not be empty")
    width = len(probabilities[0])
    if width < 2:
        raise ValueError("probability vectors must have at least two classes")
    for row in probabilities:
        if len(row) != width or any(not math.isfinite(float(value)) or value < 0 for value in row):
            raise ValueError(f"{name} contains an invalid probability vector")
        if sum(row) <= 0:
            raise ValueError(f"{name} contains a zero-sum probability vector")
    return width


def _normalized_entropy(row):
    total = sum(row)
    probabilities = [value / total for value in row]
    return -sum(value * math.log(max(value, 1e-12)) for value in probabilities) / math.log(len(row))


def _quantile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _class_distribution(probabilities):
    width = len(probabilities[0])
    counts = [0] * width
    for row in probabilities:
        counts[max(range(width), key=lambda index: row[index])] += 1
    total = len(probabilities)
    return [count / total for count in counts]


def _jensen_shannon(left, right):
    midpoint = [(a + b) / 2 for a, b in zip(left, right)]

    def kl_divergence(source, target):
        return sum(
            value * math.log(value / max(other, 1e-12))
            for value, other in zip(source, target)
            if value > 0
        )

    return 0.5 * kl_divergence(left, midpoint) + 0.5 * kl_divergence(right, midpoint)


def build_batch_features(probabilities, calibration_probabilities, base_sets, calibration_sets):
    """Build the fixed 11-dimensional unlabeled batch feature vector."""
    width = _validate_probabilities(probabilities, "probabilities")
    calibration_width = _validate_probabilities(calibration_probabilities, "calibration_probabilities")
    if width != calibration_width:
        raise ValueError("probability vectors must have the same class width")
    if len(probabilities) != len(base_sets) or len(calibration_probabilities) != len(calibration_sets):
        raise ValueError("probabilities and prediction sets must have matching lengths")

    entropies = [_normalized_entropy(row) for row in probabilities]
    calibration_entropies = [_normalized_entropy(row) for row in calibration_probabilities]
    maxima = [max(row) / sum(row) for row in probabilities]
    margins = []
    for row in probabilities:
        ordered = sorted((value / sum(row) for value in row), reverse=True)
        margins.append(ordered[0] - ordered[1])
    set_sizes = [len(row) for row in base_sets]
    calibration_set_sizes = [len(row) for row in calibration_sets]
    target_distribution = _class_distribution(probabilities)
    calibration_distribution = _class_distribution(calibration_probabilities)

    return [
        sum(entropies) / len(entropies),
        math.sqrt(sum((value - sum(entropies) / len(entropies)) ** 2 for value in entropies) / len(entropies)),
        sum(maxima) / len(maxima),
        _quantile(maxima, 0.25),
        _quantile(maxima, 0.75),
        _jensen_shannon(target_distribution, calibration_distribution),
        sum(set_sizes) / len(set_sizes),
        _quantile(set_sizes, 0.25),
        _quantile(set_sizes, 0.75),
        sum(margins) / len(margins),
        math.sqrt(sum((value - sum(margins) / len(margins)) ** 2 for value in margins) / len(margins)),
    ]


class CoverageGapModel:
    """A per-budget regressor with a conformalized residual upper bound."""

    def __init__(self, k, alpha=0.10, seed=5):
        if k < 1:
            raise ValueError("k must be positive")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.k = k
        self.alpha = alpha
        self.seed = seed
        self._regressor = None
        self.residual_quantile = None

    def fit(self, features, coverage_gap_labels, calibration_features, calibration_labels):
        if not features or not calibration_features:
            raise ValueError("fit and calibration data must not be empty")
        if len(features) != len(coverage_gap_labels):
            raise ValueError("features and coverage_gap_labels must have the same length")
        if len(calibration_features) != len(calibration_labels):
            raise ValueError("calibration_features and calibration_labels must have the same length")
        width = len(features[0])
        if width == 0 or any(len(row) != width for row in features + calibration_features):
            raise ValueError("all feature rows must have the same non-zero width")
        self._regressor = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=2,
            l2_regularization=1.0,
            random_state=self.seed,
        )
        self._regressor.fit(features, coverage_gap_labels)
        calibration_predictions = self._regressor.predict(calibration_features).tolist()
        residuals = sorted(
            abs(prediction - label)
            for prediction, label in zip(calibration_predictions, calibration_labels)
        )
        quantile_index = min(len(residuals) - 1, math.ceil((len(residuals) + 1) * (1 - self.alpha)) - 1)
        self.residual_quantile = residuals[quantile_index]
        return self

    def _require_fitted(self):
        if self._regressor is None or self.residual_quantile is None:
            raise RuntimeError("CoverageGapModel must be fitted before prediction")

    def predict(self, features):
        self._require_fitted()
        return self._regressor.predict(features).tolist()

    def predict_upper(self, features):
        point_predictions = self.predict(features)
        return [max(0.0, prediction + self.residual_quantile) for prediction in point_predictions]

    def metadata(self):
        """Return JSON-safe audit metadata; model weights remain an explicit artifact."""
        self._require_fitted()
        return {
            "model": "HistGradientBoostingRegressor",
            "k": self.k,
            "alpha": self.alpha,
            "seed": self.seed,
            "feature_dim": int(self._regressor.n_features_in_),
            "residual_quantile": float(self.residual_quantile),
            "params": {
                "max_iter": 200,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 2,
                "l2_regularization": 1.0,
            },
        }
