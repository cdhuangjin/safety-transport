"""Direct, auditable event-risk control for candidate prediction-set budgets."""


_DIRECTIONS = (1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0)


def _validate_delta(delta):
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be between 0 and 1")


def coverage_gap_event(nominal_coverage, empirical_coverage, risk_budget):
    if not 0.0 < nominal_coverage <= 1.0:
        raise ValueError("nominal_coverage must be in (0, 1]")
    if not 0.0 <= empirical_coverage <= 1.0:
        raise ValueError("empirical_coverage must be in [0, 1]")
    if risk_budget < 0.0:
        raise ValueError("risk_budget must be non-negative")
    return int(nominal_coverage - empirical_coverage > risk_budget)


def prefix_upper_risk(event_count, prefix_size):
    if prefix_size < 1 or not 0 <= event_count <= prefix_size:
        raise ValueError("event_count must be between 0 and prefix_size")
    return (event_count + 1.0) / (prefix_size + 1.0)


def fit_feature_scaler(feature_rows):
    if not feature_rows:
        raise ValueError("feature_rows must not be empty")
    width = len(feature_rows[0])
    if width != len(_DIRECTIONS) or any(len(row) != width for row in feature_rows):
        raise ValueError("feature rows must have exactly 11 columns")
    means = [sum(row[index] for row in feature_rows) / len(feature_rows) for index in range(width)]
    scales = []
    for index in range(width):
        variance = sum((row[index] - means[index]) ** 2 for row in feature_rows) / len(feature_rows)
        scales.append(max(variance ** 0.5, 1e-8))
    return {"means": means, "scales": scales, "directions": list(_DIRECTIONS), "feature_version": "event-risk-v1"}


def risk_score(features, scaler, k, base_set_size_mean):
    if k < 1:
        raise ValueError("k must be positive")
    if len(features) != len(_DIRECTIONS):
        raise ValueError("features must have exactly 11 columns")
    if base_set_size_mean < 0:
        raise ValueError("base_set_size_mean must be non-negative")
    standardized = [
        (value - mean) / scale * direction
        for value, mean, scale, direction in zip(
            features, scaler["means"], scaler["scales"], scaler["directions"]
        )
    ]
    excess = max(0.0, base_set_size_mean - k) / k
    return sum(standardized) / len(standardized) + excess


def calibrate_event_threshold(scores, events, delta):
    return calibrate_event_threshold_details(scores, events, delta)["threshold"]


def calibrate_event_threshold_details(scores, events, delta):
    _validate_delta(delta)
    if not scores or len(scores) != len(events):
        raise ValueError("scores and events must be non-empty and aligned")
    if any(event not in (0, 1) for event in events):
        raise ValueError("events must contain only 0 or 1")
    ordered = sorted(zip(scores, events), key=lambda pair: (pair[0], pair[1]))
    threshold = None
    upper_risk = None
    prefix_size_at_threshold = None
    event_count = 0
    for prefix_size, (score, event) in enumerate(ordered, start=1):
        event_count += event
        if prefix_upper_risk(event_count, prefix_size) <= delta:
            threshold = score
            upper_risk = prefix_upper_risk(event_count, prefix_size)
            prefix_size_at_threshold = prefix_size
    return {"threshold": threshold, "upper_risk": upper_risk, "prefix_size": prefix_size_at_threshold}


def choose_event_budget(score_threshold_by_k, delta):
    _validate_delta(delta)
    for k in sorted(score_threshold_by_k):
        if k < 1:
            raise ValueError("K must be positive")
        score, threshold = score_threshold_by_k[k]
        if threshold is not None and score <= threshold:
            return k
    return None
