"""Frozen reference suite for the statistics helpers.

APPEND-ONLY. Never edit or delete a test or an expected value here. If an
expected value turns out to be wrong, that is a correction with its own PR,
a changelog entry and a /track-record note.

Every expected value comes from outside the code under test: a published
table, a closed form computed in the test with the standard library, a
brute-force enumeration, or SciPy 1.17.1 (run once by hand, recorded as a
literal to 10 significant digits, because scipy is not a test dependency). The source is named next
to each value.
"""

import itertools
import math
from statistics import NormalDist

import pytest

from multivon_eval.experiments import (
    benjamini_hochberg,
    cohens_h,
    mcnemar_test,
    wilson_interval,
)
from multivon_eval.passk import pass_at_k, pass_hat_k


# ---------------------------------------------------------------- Wilson

# Newcombe (1998), "Two-sided confidence intervals for the single
# proportion", Stat Med 17:857-872, Table I, method 3 (score, no
# continuity correction), 95%.
@pytest.mark.parametrize("k,n,lo,hi", [
    (81, 263, 0.2553, 0.3662),
    (15, 148, 0.0624, 0.1605),
    (0, 20, 0.0, 0.1611),
    (1, 29, 0.0061, 0.1718),
])
def test_wilson_matches_newcombe_table(k, n, lo, hi):
    got = wilson_interval(k, n)
    assert got[0] == pytest.approx(lo, abs=5e-5)
    assert got[1] == pytest.approx(hi, abs=5e-5)


def _wilson_closed_form(k: int, n: int, confidence: float) -> tuple[float, float]:
    # Wilson (1927); z from the standard library, not the module's own ppf.
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


_WILSON_GRID = [
    (k, n, conf)
    for n in (1, 5, 30, 1000)
    for k in sorted({0, 1, n // 2, n - 1, n})
    for conf in (0.8, 0.95, 0.999)
]


@pytest.mark.parametrize("k,n,conf", _WILSON_GRID)
def test_wilson_matches_closed_form(k, n, conf):
    got = wilson_interval(k, n, conf)
    want = _wilson_closed_form(k, n, conf)
    assert got[0] == pytest.approx(want[0], abs=1e-9)
    assert got[1] == pytest.approx(want[1], abs=1e-9)


@pytest.mark.parametrize("k,n,conf", _WILSON_GRID)
def test_wilson_contains_estimate_and_stays_in_unit_interval(k, n, conf):
    # Tolerance: at k = 0 or k = n the bound can miss 0 or 1 by ~1e-16
    # (centre - half in floating point); tracked as its own backlog item.
    lo, hi = wilson_interval(k, n, conf)
    assert 0.0 <= lo <= k / n + 1e-12
    assert k / n - 1e-12 <= hi <= 1.0


@pytest.mark.parametrize("n", [1, 5, 30, 1000])
def test_wilson_is_symmetric_under_relabelling(n):
    for k in range(0, n + 1, max(1, n // 10)):
        lo, hi = wilson_interval(k, n)
        lo2, hi2 = wilson_interval(n - k, n)
        assert lo == pytest.approx(1 - hi2, abs=1e-12)
        assert hi == pytest.approx(1 - lo2, abs=1e-12)


def test_wilson_widens_with_confidence():
    widths = [wilson_interval(7, 30, c) for c in (0.8, 0.9, 0.95, 0.99, 0.999)]
    widths = [hi - lo for lo, hi in widths]
    assert widths == sorted(widths)


def test_wilson_with_no_cases_is_the_whole_unit_interval():
    assert wilson_interval(0, 0) == (0.0, 1.0)


# ---------------------------------------------------------------- McNemar

def _paired(b: int, c: int) -> tuple[list[bool], list[bool]]:
    # b pairs pass only under A, c pairs pass only under B.
    return [True] * b + [False] * c, [False] * b + [True] * c


# Exact two-sided binomial, scipy.stats.binomtest(min(b, c), b + c, 0.5).
@pytest.mark.parametrize("b,c,p", [
    (0, 5, 0.0625),
    (1, 9, 0.021484375),
    (3, 12, 0.03515625),
    (2, 7, 0.1796875),
    (4, 16, 0.01181793213),
    (20, 35, 0.05806414679),
    (30, 45, 0.1053422689),
    (40, 60, 0.05688793364),
    (0, 100, 1.57772181e-30),
])
def test_mcnemar_exact_matches_scipy_binomtest(b, c, p):
    assert mcnemar_test(*_paired(b, c)) == pytest.approx(p, rel=1e-9)


# More than 100 discordant pairs: continuity-corrected chi-square,
# scipy.stats.chi2.sf(max(0, |b - c| - 1)**2 / (b + c), df=1).
@pytest.mark.parametrize("b,c,p", [
    (45, 56, 0.3197181768),
    (60, 90, 0.01789226761),
    (0, 150, 4.72796018e-34),
    (70, 31, 1.561110183e-04),
])
def test_mcnemar_large_sample_matches_scipy_chi2(b, c, p):
    assert mcnemar_test(*_paired(b, c)) == pytest.approx(p, rel=1e-9)


@pytest.mark.parametrize("b,c", [(0, 0), (1, 1), (7, 7), (50, 50), (51, 51)])
def test_mcnemar_equal_directions_give_one(b, c):
    assert mcnemar_test(*_paired(b, c)) == 1.0


def test_mcnemar_ignores_concordant_pairs():
    a, b = _paired(3, 12)
    assert mcnemar_test(a + [True] * 40 + [False] * 9,
                        b + [True] * 40 + [False] * 9) == mcnemar_test(a, b)


@pytest.mark.parametrize("b,c", [(0, 5), (3, 12), (20, 35), (45, 56)])
def test_mcnemar_is_symmetric(b, c):
    assert mcnemar_test(*_paired(b, c)) == mcnemar_test(*_paired(c, b))


def test_mcnemar_p_never_exceeds_one():
    for b in range(0, 15):
        for c in range(0, 15):
            assert 0.0 < mcnemar_test(*_paired(b, c)) <= 1.0


# ---------------------------------------------------------------- pass@k

def _brute_force(n: int, c: int, k: int) -> tuple[float, float]:
    # Enumerate every size-k subset of n trials, the first c of which pass.
    subsets = list(itertools.combinations(range(n), k))
    any_pass = sum(1 for s in subsets if any(i < c for i in s))
    all_pass = sum(1 for s in subsets if all(i < c for i in s))
    return any_pass / len(subsets), all_pass / len(subsets)


_PASSK_GRID = [(n, c, k) for n in range(1, 9) for c in range(n + 1) for k in range(1, n + 1)]


@pytest.mark.parametrize("n,c,k", _PASSK_GRID)
def test_pass_at_k_and_pass_hat_k_match_enumeration(n, c, k):
    want_at, want_hat = _brute_force(n, c, k)
    assert pass_at_k(n, c, k) == pytest.approx(want_at, abs=1e-12)
    assert pass_hat_k(n, c, k) == pytest.approx(want_hat, abs=1e-12)


@pytest.mark.parametrize("n,c", [(n, c) for n in range(1, 9) for c in range(n + 1)])
def test_pass_k_at_k_one_is_the_pass_rate(n, c):
    assert pass_at_k(n, c, 1) == pytest.approx(c / n, abs=1e-12)
    assert pass_hat_k(n, c, 1) == pytest.approx(c / n, abs=1e-12)


def test_pass_k_refuses_to_extrapolate():
    with pytest.raises(ValueError):
        pass_at_k(5, 3, 6)
    with pytest.raises(ValueError):
        pass_hat_k(5, 3, 6)


# ---------------------------------------------------------------- BH

# scipy.stats.false_discovery_control(p) (method "bh").
@pytest.mark.parametrize("raw,adjusted", [
    ([0.001, 0.040, 0.030, 0.200, 0.800],
     [0.005, 0.06666666667, 0.06666666667, 0.25, 0.8]),
    ([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216],
     [0.01, 0.04, 0.084, 0.084, 0.084, 0.1, 0.1057142857,
      0.216, 0.216, 0.216]),
])
def test_bh_matches_scipy(raw, adjusted):
    assert benjamini_hochberg(raw) == pytest.approx(adjusted, abs=1e-9)


def test_bh_edges():
    assert benjamini_hochberg([]) == []
    assert benjamini_hochberg([0.03]) == [0.03]
    assert benjamini_hochberg([1.0, 1.0]) == [1.0, 1.0]


def test_bh_never_lowers_a_p_value_and_keeps_order():
    raw = [0.2, 0.01, 0.04, 0.5, 0.03, 0.9, 0.0001]
    adj = benjamini_hochberg(raw)
    assert all(a >= r for a, r in zip(adj, raw))
    assert all(a <= 1.0 for a in adj)
    order = sorted(range(len(raw)), key=raw.__getitem__)
    assert [adj[i] for i in order] == sorted(adj)


# ---------------------------------------------------------------- Cohen's h

# Cohen (1988), section 6.2: h = 2 asin(sqrt p2) - 2 asin(sqrt p1).
@pytest.mark.parametrize("p1,p2", [
    (0.5, 0.6), (0.1, 0.2), (0.0, 1.0), (0.9, 0.95), (0.7, 0.7), (0.8, 0.5),
])
def test_cohens_h_matches_closed_form(p1, p2):
    want = 2 * math.asin(math.sqrt(p2)) - 2 * math.asin(math.sqrt(p1))
    assert cohens_h(p1, p2) == pytest.approx(want, abs=5e-5)


def test_cohens_h_full_range_is_pi():
    assert cohens_h(0.0, 1.0) == pytest.approx(math.pi, abs=5e-5)


# ---------------------------------------------------------------- size

def _exact_size(n: int, alpha: float) -> float:
    # P(reject | H0) for n discordant pairs, summed over every split b + c = n
    # under Binomial(n, 1/2). Exact, no simulation.
    return sum(
        math.comb(n, b) / 2 ** n
        for b in range(n + 1)
        if mcnemar_test(*_paired(b, n - b)) <= alpha
    )


@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_mcnemar_type_one_error_never_exceeds_alpha(alpha):
    # Holds for the exact path by construction and, over this range, for the
    # continuity-corrected path too (worst at alpha 0.05: 0.0498).
    for n in range(1, 151):
        assert _exact_size(n, alpha) <= alpha, n


def _size_from_definition(n: int) -> float:
    # Size at alpha 0.05 from the textbook rejection regions, without calling
    # mcnemar_test. n <= 100: exact two-sided binomial test, rejecting
    # min(b, c) = k when 2 * P(X <= k) <= 0.05 for X ~ Binomial(n, 1/2)
    # (Conover, Practical Nonparametric Statistics, 3rd ed., 1999, sec. 3.5).
    # n > 100: continuity-corrected chi-square, rejecting when
    # (|b - c| - 1)^2 / n >= z^2 with z the 0.975 normal quantile
    # (Edwards 1948, Psychometrika 13:185).
    if n <= 100:
        def cdf(k):
            return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        k = -1
        while k + 1 <= n // 2 and min(1.0, 2 * cdf(k + 1)) <= 0.05:
            k += 1
        return 0.0 if k < 0 else 2 * cdf(k)
    z2 = NormalDist().inv_cdf(0.975) ** 2
    return sum(
        math.comb(n, b) / 2 ** n
        for b in range(n + 1)
        if (abs(2 * b - n) - 1) ** 2 / n >= z2
    )


# Values recomputable by hand from the definition above: at n = 20 the exact
# test rejects b <= 5 or b >= 15, so size = 2 * 21700 / 2**20 = 0.04139.
@pytest.mark.parametrize("n,size", [(20, 0.041), (100, 0.035), (101, 0.046), (150, 0.041)])
def test_mcnemar_size_matches_definition(n, size):
    assert _size_from_definition(n) == pytest.approx(size, abs=5e-4)
    assert _exact_size(n, 0.05) == pytest.approx(_size_from_definition(n), abs=1e-12)


def test_mcnemar_rejection_region_matches_definition_up_to_150():
    for n in range(1, 151):
        assert _exact_size(n, 0.05) == pytest.approx(_size_from_definition(n), abs=1e-12), n



# --- bootstrap_interval docstring (E16, first part) -------------------------
# The percentile bootstrap of n identical scores resamples only that value, so
# the interval has zero width. The docstring states this and the Wilson
# interval for 5 of 5; the probability 0.9**n is a closed form.
def test_bootstrap_docstring_zero_width_claim():
    from multivon_eval.experiments import bootstrap_interval, wilson_interval

    assert bootstrap_interval([1.0] * 5) == (1.0, 1.0)
    assert bootstrap_interval([1.0] * 10) == (1.0, 1.0)
    lo, hi = wilson_interval(5, 5)
    # z = 1.96: lower = n / (n + z**2) = 5 / 8.8415 = 0.5655
    assert lo == pytest.approx(5 / (5 + NormalDist().inv_cdf(0.975) ** 2), abs=1e-12)
    assert hi == 1.0
    assert round(0.9 ** 5, 2) == 0.59 and round(0.9 ** 10, 2) == 0.35



# --- Bayesian credible interval above n = 100 (E17) -------------------------
# bayesian_interval uses the Beta(k + 1, n - k + 1) posterior. At k = 0 the
# posterior is Beta(1, n + 1) with CDF 1 - (1 - x)**(n + 1), and at k = n it is
# Beta(n + 1, 1) with CDF x**(n + 1), so both quantiles have closed forms.
def _beta_q_k0(q, n):
    return 1 - (1 - q) ** (1 / (n + 1))


def _beta_q_kn(q, n):
    return q ** (1 / (n + 1))


@pytest.mark.parametrize("n", [1, 5, 30, 101, 1000, 100000])
@pytest.mark.parametrize("q", [0.005, 0.025, 0.5, 0.975, 0.995])
def test_beta_ppf_matches_closed_form_at_zero_and_all_passes(n, q):
    from multivon_eval.beta_quantile import beta_ppf

    assert beta_ppf(q, 1, n + 1) == pytest.approx(_beta_q_k0(q, n), abs=1e-12)
    assert beta_ppf(q, n + 1, 1) == pytest.approx(_beta_q_kn(q, n), abs=1e-12)


@pytest.mark.parametrize("n", [101, 150, 1000])
def test_bayesian_interval_above_100_at_zero_and_all_passes(n):
    from multivon_eval.experiments import bayesian_interval

    lo, hi = bayesian_interval(0, n)
    assert lo == pytest.approx(_beta_q_k0(0.025, n), abs=6e-5)
    assert hi == pytest.approx(_beta_q_k0(0.975, n), abs=6e-5)
    lo, hi = bayesian_interval(n, n)
    assert lo == pytest.approx(_beta_q_kn(0.025, n), abs=6e-5)
    assert hi == pytest.approx(_beta_q_kn(0.975, n), abs=6e-5)


def test_bayesian_interval_101_matches_backlog_reference():
    # E17 done-when: 0/101 upper within 1e-3 of 0.0355 and 101/101 lower within
    # 1e-3 of 0.9645. The normal approximation gave 0.0286 and 0.9714.
    from multivon_eval.experiments import bayesian_interval

    assert bayesian_interval(0, 101)[1] == pytest.approx(0.0355, abs=1e-3)
    assert bayesian_interval(101, 101)[0] == pytest.approx(0.9645, abs=1e-3)


# SciPy 1.17.1 scipy.stats.beta.ppf(q, k + 1, n - k + 1), q = 0.025 and 0.975.
@pytest.mark.parametrize(
    "k,n,lo,hi",
    [
        (50, 101, 0.3993449352, 0.5911249708),
        (1, 150, 0.001608079229, 0.03634455463),
        (3, 200, 0.005448193288, 0.0429964052),
        (500, 1000, 0.4690631399, 0.5309368601),
        (990, 1000, 0.981704975, 0.9945019164),
    ],
)
def test_bayesian_interval_above_100_matches_scipy(k, n, lo, hi):
    from multivon_eval.beta_quantile import beta_ppf
    from multivon_eval.experiments import bayesian_interval

    assert beta_ppf(0.025, k + 1, n - k + 1) == pytest.approx(lo, rel=1e-8)
    assert beta_ppf(0.975, k + 1, n - k + 1) == pytest.approx(hi, rel=1e-8)
    got = bayesian_interval(k, n)
    assert got[0] == pytest.approx(lo, abs=6e-5)
    assert got[1] == pytest.approx(hi, abs=6e-5)


def test_bayesian_interval_above_100_is_mirror_symmetric():
    # Beta(a, b) and Beta(b, a) are mirror images, so the interval for k
    # passes is 1 minus the interval for n - k passes, reversed.
    from multivon_eval.experiments import bayesian_interval

    for n in (101, 257, 1000):
        for k in range(0, n + 1, max(1, n // 20)):
            lo, hi = bayesian_interval(k, n)
            mlo, mhi = bayesian_interval(n - k, n)
            assert lo == pytest.approx(1 - mhi, abs=1.01e-4)
            assert hi == pytest.approx(1 - mlo, abs=1.01e-4)
