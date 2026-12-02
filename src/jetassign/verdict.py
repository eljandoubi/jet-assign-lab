"""Verdict rules for the pre-registered hypotheses."""

REGISTERED_SEEDS = (0, 1, 2)
# the thresholds written in docs/hypotheses.md: differences, an error and a band
THRESHOLDS = {"H1": 0.10, "H2": 0.03, "H3": 0.10, "H4": 0.05, "H5": 0.03}


def at_least(low: float, high: float, threshold: float) -> str:
    """Supported when the interval reaches the threshold, contradicted below it."""
    if low >= threshold:
        return "supported"
    if high < threshold:
        return "contradicted"
    return "inconclusive"


def at_most(low: float, high: float, threshold: float) -> str:
    """Supported when the interval stays under the threshold, contradicted above."""
    if high <= threshold:
        return "supported"
    if low > threshold:
        return "contradicted"
    return "inconclusive"


def within(low: float, high: float, bound: float) -> str:
    """Supported when the interval lies in [-bound, bound], contradicted outside."""
    if -bound <= low and high <= bound:
        return "supported"
    if low > bound or high < -bound:
        return "contradicted"
    return "inconclusive"


def improvement(cells: list[tuple[float, float, float]], threshold: float) -> str:
    """Supported if a cell reaches the threshold with its interval above zero."""
    # a cell is (estimate, low, high); contradicted when every high is below it
    if any(est >= threshold and low > 0 for est, low, _ in cells):
        return "supported"
    if all(high < threshold for _, _, high in cells):
        return "contradicted"
    return "inconclusive"
