"""Smallest per-run n at which a pass-rate change can be detected at all.

The power figures in the terminal report come from a normal approximation
(``experiments.min_detectable_effect``). At very small n that figure is not
meaningful: with 3 cases per run it prints about 100pp, yet no outcome of two
3-case runs is significant at 0.05 by Fisher's exact test.

For two runs of n cases each, the most extreme outcome is all pass against
all fail. Its 2x2 table has margins (n, n) both ways; that table and its
mirror each have hypergeometric probability 1 / C(2n, n) and are the only
tables at least as extreme, so the two-sided Fisher p-value is 2 / C(2n, n).
No other outcome has a smaller p-value. It is 1.0 at n = 1, 0.33 at n = 2,
0.10 at n = 3 and 0.029 at n = 4, so at alpha 0.05 nothing is detectable
by Fisher's exact test below n = 4.

This treats the two runs as independent samples, as the normal-approximation
figure it replaces does. Other tests draw the line elsewhere: Boschloo's
exact unconditional test gives p = 0.031 for 3/3 against 0/3, and exact
McNemar, which ``multivon-eval compare`` uses for two runs over the same
cases, has best case 2 / 2^n and first goes below 0.05 at n = 6.
"""
from __future__ import annotations

import math


def best_case_fisher_p(n: int) -> float:
    """Two-sided Fisher exact p for n/n passing against 0/n passing."""
    if n < 1:
        return 1.0
    return min(1.0, 2 / math.comb(2 * n, n))


def any_change_detectable(n: int, alpha: float = 0.05) -> bool:
    """True when some outcome of two n-case runs has Fisher p below alpha."""
    return best_case_fisher_p(n) < alpha
