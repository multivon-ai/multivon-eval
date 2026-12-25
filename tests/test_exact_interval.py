"""Clopper-Pearson exact interval: reference values from closed forms, the
defining binomial tail equations (summed with math.comb), and exact coverage
by enumeration. No expected value comes from the code under test."""
from __future__ import annotations

import math
import numbers

import pytest

from multivon_eval import clopper_pearson_interval


def _binom_tail_ge(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), summed term by term."""
    return math.fsum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def _binom_tail_le(k: int, n: int, p: float) -> float:
    return math.fsum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


# --- closed forms at 0 and n passes -----------------------------------------

@pytest.mark.parametrize("n", [1, 5, 30, 100, 1000])
def test_zero_hits_one_sided_upper_is_closed_form(n):
    # P(X = 0) = (1 - p)^n = alpha  =>  p = 1 - alpha^(1/n)
    lo, hi = clopper_pearson_interval(0, n, alternative="upper")
    assert lo == 0.0
    assert hi == pytest.approx(1 - 0.05 ** (1 / n), abs=1e-12)


def test_zero_of_100_upper_bound_is_2_95_percent():
    # The SEC1 acceptance figure: 0 hits in 100 is an upper bound of 2.95%,
    # never [0, 0] and never the two-sided 3.6%.
    lo, hi = clopper_pearson_interval(0, 100, alternative="upper")
    assert (lo, round(hi, 4)) == (0.0, 0.0295)
    assert round(clopper_pearson_interval(0, 100)[1], 4) == 0.0362


@pytest.mark.parametrize("n", [1, 5, 30, 100, 1000])
def test_two_sided_ends_are_closed_form(n):
    lo, hi = clopper_pearson_interval(0, n)
    assert lo == 0.0
    assert hi == pytest.approx(1 - 0.025 ** (1 / n), abs=1e-12)
    lo, hi = clopper_pearson_interval(n, n)
    assert lo == pytest.approx(0.025 ** (1 / n), abs=1e-12)
    assert hi == 1.0


def test_all_hits_one_sided_lower_is_closed_form():
    lo, hi = clopper_pearson_interval(20, 20, alternative="lower")
    assert lo == pytest.approx(0.05 ** (1 / 20), abs=1e-12)
    assert hi == 1.0


# --- the defining equations in the interior ---------------------------------

@pytest.mark.parametrize("k,n", [(1, 1), (1, 5), (3, 10), (5, 10), (15, 30), (1, 100), (50, 100), (99, 100)])
def test_bounds_solve_the_binomial_tail_equations(k, n):
    lo, hi = clopper_pearson_interval(k, n)
    if k > 0:
        assert _binom_tail_ge(k, n, lo) == pytest.approx(0.025, abs=1e-9)
    if k < n:
        assert _binom_tail_le(k, n, hi) == pytest.approx(0.025, abs=1e-9)


@pytest.mark.parametrize("k,n", [(2, 50), (7, 200)])
def test_one_sided_upper_solves_its_tail_equation(k, n):
    lo, hi = clopper_pearson_interval(k, n, alternative="upper", confidence=0.95)
    assert lo == 0.0
    assert _binom_tail_le(k, n, hi) == pytest.approx(0.05, abs=1e-9)


@pytest.mark.parametrize("k,n", [(1, 5), (3, 10), (48, 50), (193, 200)])
def test_one_sided_lower_solves_its_tail_equation(k, n):
    lo, hi = clopper_pearson_interval(k, n, alternative="lower")
    assert hi == 1.0
    assert _binom_tail_ge(k, n, lo) == pytest.approx(0.05, abs=1e-9)


# --- non-default confidence --------------------------------------------------

@pytest.mark.parametrize("confidence", [0.80, 0.90, 0.99])
@pytest.mark.parametrize("n", [1, 10, 100])
def test_confidence_reaches_the_closed_forms(confidence, n):
    alpha = 1 - confidence
    assert clopper_pearson_interval(0, n, confidence, "upper")[1] == pytest.approx(1 - alpha ** (1 / n), abs=1e-12)
    assert clopper_pearson_interval(n, n, confidence, "lower")[0] == pytest.approx(alpha ** (1 / n), abs=1e-12)
    assert clopper_pearson_interval(0, n, confidence)[1] == pytest.approx(1 - (alpha / 2) ** (1 / n), abs=1e-12)


@pytest.mark.parametrize("confidence", [0.90, 0.99])
@pytest.mark.parametrize("k,n", [(1, 5), (3, 10), (15, 30), (2, 100)])
def test_confidence_reaches_the_tail_equations(confidence, k, n):
    alpha = 1 - confidence
    lo, hi = clopper_pearson_interval(k, n, confidence)
    assert _binom_tail_ge(k, n, lo) == pytest.approx(alpha / 2, abs=1e-9)
    assert _binom_tail_le(k, n, hi) == pytest.approx(alpha / 2, abs=1e-9)
    lo1 = clopper_pearson_interval(k, n, confidence, "lower")[0]
    hi1 = clopper_pearson_interval(k, n, confidence, "upper")[1]
    assert _binom_tail_ge(k, n, lo1) == pytest.approx(alpha, abs=1e-9)
    assert _binom_tail_le(k, n, hi1) == pytest.approx(alpha, abs=1e-9)


def test_matches_recorded_scipy_values():
    # scipy 1.15.3: binomtest(k, n).proportion_ci(0.95, method="exact"),
    # printed with 10 significant digits.
    recorded = {
        (3, 10): (0.06673951118, 0.6524528501),
        (1, 100): (0.0002531460327, 0.05445938539),
        (0, 100): (0.0, 0.03621669265),
    }
    for (k, n), (lo_ref, hi_ref) in recorded.items():
        lo, hi = clopper_pearson_interval(k, n)
        assert lo == pytest.approx(lo_ref, rel=1e-8)
        assert hi == pytest.approx(hi_ref, rel=1e-8)
    # binomtest(0, 100, alternative="less").proportion_ci(0.95, method="exact")
    assert clopper_pearson_interval(0, 100, alternative="upper")[1] == pytest.approx(0.02951304961, rel=1e-8)


# --- coverage, computed exactly ---------------------------------------------

@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
@pytest.mark.parametrize("n", [5, 20, 60])
@pytest.mark.parametrize("alternative", ["two-sided", "upper", "lower"])
def test_exact_coverage_is_at_least_nominal(n, alternative, confidence):
    intervals = [clopper_pearson_interval(k, n, confidence, alternative) for k in range(n + 1)]
    for p in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
        cover = math.fsum(
            math.comb(n, k) * p**k * (1 - p) ** (n - k)
            for k, (lo, hi) in enumerate(intervals)
            if lo <= p <= hi
        )
        assert cover >= confidence - 1e-12, (n, alternative, confidence, p, cover)


# --- edges and input checks -------------------------------------------------

def test_no_cases_is_the_whole_range():
    assert clopper_pearson_interval(0, 0) == (0.0, 1.0)
    assert clopper_pearson_interval(0, 0, alternative="upper") == (0.0, 1.0)


def test_one_sided_bound_is_tighter_than_two_sided():
    assert clopper_pearson_interval(2, 40, alternative="upper")[1] < clopper_pearson_interval(2, 40)[1]
    assert clopper_pearson_interval(38, 40, alternative="lower")[0] > clopper_pearson_interval(38, 40)[0]


@pytest.mark.parametrize("args", [(-1, 5), (6, 5), (1, -1)])
def test_counts_outside_range_raise(args):
    with pytest.raises(ValueError):
        clopper_pearson_interval(*args)


@pytest.mark.parametrize("kwargs", [{"confidence": 0.0}, {"confidence": 1.0}, {"alternative": "greater"}])
def test_bad_options_raise(kwargs):
    with pytest.raises(ValueError):
        clopper_pearson_interval(1, 5, **kwargs)


# --- input types and extreme confidence (review round 2) --------------------

@pytest.mark.parametrize("args", [(0.05, 100), (True, 5), (1, 5.0), (1, True), ("1", 5)])
def test_non_integer_counts_raise(args):
    # 0.05 is a rate passed where a count belongs; it used to return (8.7e-19, 0.0372).
    with pytest.raises(TypeError):
        clopper_pearson_interval(*args)


class _Int8:
    """A numbers.Integral that is not an int and wraps at 8 bits, the way a
    NumPy int8 scalar does: _Int8(127) + 1 == -128."""

    def __init__(self, value):
        self.v = ((int(value) + 128) % 256) - 128

    def __int__(self):
        return self.v

    __index__ = __int__

    def __float__(self):
        return float(self.v)

    def __repr__(self):
        return f"_Int8({self.v})"

    def _wrap(self, other, op):
        return _Int8(op(self.v, int(other)))

    def __add__(self, o): return self._wrap(o, lambda a, b: a + b)
    def __radd__(self, o): return self._wrap(o, lambda a, b: b + a)
    def __sub__(self, o): return self._wrap(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._wrap(o, lambda a, b: b - a)
    def __mul__(self, o): return self._wrap(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._wrap(o, lambda a, b: b * a)
    def __truediv__(self, o): return self.v / float(o)
    def __rtruediv__(self, o): return float(o) / self.v
    def __neg__(self): return _Int8(-self.v)
    def __eq__(self, o): return self.v == int(o)
    def __lt__(self, o): return self.v < o
    def __le__(self, o): return self.v <= o
    def __gt__(self, o): return self.v > o
    def __ge__(self, o): return self.v >= o
    def __hash__(self): return hash(self.v)


numbers.Integral.register(_Int8)


def test_wrapping_integral_fixture_really_wraps():
    assert isinstance(_Int8(1), numbers.Integral) and not isinstance(_Int8(1), int)
    assert int(_Int8(127) + 1) == -128


@pytest.mark.parametrize("k,n", [(0, 127), (5, 127), (127, 127), (3, 100)])
@pytest.mark.parametrize("alternative", ["two-sided", "upper", "lower"])
def test_non_int_integral_counts_match_plain_ints(k, n, alternative):
    # Before int() normalisation, (0, 127) raised "math domain error":
    # n - k + 1 wrapped to -128 inside the Beta quantile.
    expected = clopper_pearson_interval(k, n, alternative=alternative)
    got = clopper_pearson_interval(_Int8(k), _Int8(n), alternative=alternative)
    assert got == expected
    assert all(type(x) is float for x in got)


@pytest.mark.parametrize("confidence", [1e-17, 1e-300])
def test_confidence_lost_to_rounding_raises(confidence):
    # 1 - 1e-17 == 1.0 in floating point; this used to return (0.0, 0.0) at 500/1000.
    with pytest.raises(ValueError):
        clopper_pearson_interval(500, 1000, confidence, alternative="upper")


def test_confidence_next_to_one_zero_hits_matches_closed_form():
    confidence = 1 - 2**-53
    alpha = 1.0 - confidence  # exactly 2**-53, so the expected values use the same alpha
    lo, hi = clopper_pearson_interval(0, 1000, confidence)
    assert lo == 0.0
    # (1 - p)^n = alpha / 2  =>  p = 1 - (alpha/2)^(1/n), via expm1 for accuracy
    assert hi == pytest.approx(-math.expm1(math.log(alpha / 2) / 1000), rel=1e-9)
    assert hi < 0.04  # it used to return 1.0
    _, hi1 = clopper_pearson_interval(0, 1000, confidence, alternative="upper")
    assert hi1 == pytest.approx(-math.expm1(math.log(alpha) / 1000), rel=1e-9)


def test_confidence_next_to_one_interior_satisfies_tail_equation():
    confidence = 1 - 2**-53
    alpha = 1.0 - confidence
    lo, hi = clopper_pearson_interval(500, 1000, confidence)
    assert 0.0 < lo < 0.5 < hi < 1.0  # the upper bound used to be 1.0
    assert _binom_tail_le(500, 1000, hi) == pytest.approx(alpha / 2, rel=1e-6)
    assert _binom_tail_ge(500, 1000, lo) == pytest.approx(alpha / 2, rel=1e-6)
