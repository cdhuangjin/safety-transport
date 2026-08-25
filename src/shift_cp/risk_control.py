"""Risk-triggered, budget-constrained prediction-set decisions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskDecision:
    prediction_set: list[int]
    abstained: bool
    triggered: bool
    selected_budget: int | None = None
    upper_gap: float | None = None


def choose_budget_from_gap(upper_gap_by_k, risk_budget, allowed_budgets):
    """Return the smallest allowed K whose calibrated gap is within budget."""
    if risk_budget < 0:
        raise ValueError("risk_budget must be non-negative")
    budgets = sorted(set(allowed_budgets))
    if not budgets or any(budget < 1 for budget in budgets):
        raise ValueError("allowed_budgets must contain positive values")
    for budget in budgets:
        if budget not in upper_gap_by_k:
            raise ValueError(f"missing upper gap for K={budget}")
        if upper_gap_by_k[budget] <= risk_budget:
            return budget
    return None


def decide_risk_budgeted_set(base_set, expanded_set, drift_score, tau, max_set_size):
    """Return the base set, a budgeted expansion, or an abstention decision."""
    if max_set_size < 1:
        raise ValueError("max_set_size must be positive")
    if drift_score <= tau:
        return RiskDecision(list(base_set), False, False)
    if len(expanded_set) > max_set_size:
        return RiskDecision([], True, True)
    return RiskDecision(list(expanded_set), False, True)
