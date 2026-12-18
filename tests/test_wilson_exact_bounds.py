"""Wilson interval at the boundaries k = 0 and k = n.

With p_hat = 0 the Wilson centre and margin are both (z^2 / 2n) / (1 + z^2 / n),
so the lower bound is exactly 0; by symmetry, with p_hat = 1 the upper bound
is exactly 1 (Wilson 1927; Newcombe 1998, Stat Med
17:857, method 3). The other bound has the closed form z^2 / (n + z^2) and
n / (n + z^2). Expected values below use statistics.NormalDist, not the
module's own quantile function.
"""
from statistics import NormalDist

import pytest

from multivon_eval.experiments import wilson_interval

LEVELS = [0.8, 0.9, 0.95, 0.99, 0.999]
SIZES = list(range(1, 201)) + [500, 999, 1000, 10_000]


@pytest.mark.parametrize("confidence", LEVELS)
def test_zero_passes_gives_lower_bound_exactly_zero(confidence):
    z2 = NormalDist().inv_cdf(1 - (1 - confidence) / 2) ** 2
    for n in SIZES:
        lo, hi = wilson_interval(0, n, confidence)
        assert lo == 0.0, (n, lo)
        assert hi == pytest.approx(z2 / (n + z2), rel=1e-9), n


@pytest.mark.parametrize("confidence", LEVELS)
def test_all_passes_gives_upper_bound_exactly_one(confidence):
    z2 = NormalDist().inv_cdf(1 - (1 - confidence) / 2) ** 2
    for n in SIZES:
        lo, hi = wilson_interval(n, n, confidence)
        assert hi == 1.0, (n, hi)
        assert lo == pytest.approx(n / (n + z2), rel=1e-9), n


def test_boundary_intervals_contain_the_estimate():
    for n in SIZES:
        assert wilson_interval(0, n)[0] <= 0.0
        assert wilson_interval(n, n)[1] >= 1.0


def test_interior_counts_unchanged():
    # Newcombe 1998 Table I, method 3: 81/263 gives 0.2553 to 0.3662.
    lo, hi = wilson_interval(81, 263)
    assert lo == pytest.approx(0.2553, abs=5e-5)
    assert hi == pytest.approx(0.3662, abs=5e-5)
