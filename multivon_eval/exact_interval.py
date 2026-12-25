"""Clopper-Pearson exact confidence interval for a binomial proportion.

Clopper and Pearson (1934), Biometrika 26(4):404-413. The bounds are Beta
quantiles: lower = Beta(a; k, n - k + 1), upper = Beta(1 - a; k + 1, n - k),
with a = alpha / 2 for a two-sided interval and a = alpha for a one-sided
bound. Coverage is at least the nominal level for every true rate, which is
why it suits rates near 0 (attack success, leaks) where Wilson can undercover.

It assumes the n trials are independent with one common rate. Cases built
from the same attack template or prompt are correlated; then this interval is
too narrow even though it is called exact. Template-clustered bounds come in a
later change.
"""
from __future__ import annotations

from .beta_quantile import beta_ppf

_ALTERNATIVES = ("two-sided", "upper", "lower")


def clopper_pearson_interval(
    pass_count: int,
    n: int,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval on a pass, hit or leak rate.

    Args:
        pass_count:  Number of successes (passes, hits, leaks).
        n:           Total trials.
        confidence:  Confidence level, strictly between 0 and 1.
        alternative: "two-sided" (default); "upper" for a one-sided upper
                     bound, returned as (0.0, upper); "lower" for a one-sided
                     lower bound, returned as (lower, 1.0). "upper" matches
                     SciPy's binomtest(alternative="less") interval and
                     "lower" its alternative="greater".

    Returns:
        (lower, upper) in [0, 1]. With n = 0 nothing is known: (0.0, 1.0).

    Example:
        clopper_pearson_interval(0, 100, alternative="upper")  # (0.0, 0.0295...)
        clopper_pearson_interval(0, 100)                       # (0.0, 0.0362...)
    """
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")
    if n < 0 or not 0 <= pass_count <= n:
        raise ValueError(f"need 0 <= pass_count <= n, got pass_count={pass_count}, n={n}")
    if n == 0:
        return (0.0, 1.0)
    alpha = 1.0 - confidence
    tail = alpha / 2 if alternative == "two-sided" else alpha
    k = pass_count
    lower = 0.0
    upper = 1.0
    if alternative != "upper" and k > 0:
        lower = beta_ppf(tail, k, n - k + 1)
    if alternative != "lower" and k < n:
        upper = beta_ppf(1.0 - tail, k + 1, n - k)
    return (lower, upper)
