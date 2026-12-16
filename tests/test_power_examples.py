"""Power helpers: documented examples and closed-form values.

Expected values come from the two-proportion sample size formula evaluated with
the standard library's NormalDist, not from multivon_eval's own normal quantile.
"""
import doctest
import math
from statistics import NormalDist

import pytest

from multivon_eval import experiments
from multivon_eval.experiments import min_detectable_effect, runs_needed


def _z(p: float) -> float:
    return NormalDist().inv_cdf(p)


def _closed_form_n(delta, alpha=0.05, power=0.80, baseline=0.70):
    p2 = baseline + delta
    var = baseline * (1 - baseline) + p2 * (1 - p2)
    return math.ceil((_z(1 - alpha / 2) + _z(power)) ** 2 * var / delta ** 2)


def _closed_form_mde(n, alpha=0.05, power=0.80, baseline=0.70):
    var = 2 * baseline * (1 - baseline)
    return math.sqrt((_z(1 - alpha / 2) + _z(power)) ** 2 * var / n)


@pytest.mark.parametrize("func", [runs_needed, min_detectable_effect])
def test_docstring_examples_run(func):
    tests = doctest.DocTestFinder().find(func, globs=vars(experiments))
    assert any(t.examples for t in tests), f"{func.__name__} has no runnable examples"
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    for t in tests:
        runner.run(t)
    assert runner.failures == 0


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"delta": 0.05}, 1248),
        ({"delta": 0.10}, 291),
        ({"delta": 0.10, "power": 0.90}, 389),
        ({"delta": 0.10, "baseline": 0.85}, 138),
        ({"delta": 0.30, "baseline": 0.70}, None),  # target pass rate exactly 1.0
    ],
)
def test_runs_needed_matches_closed_form(kwargs, expected):
    closed = _closed_form_n(**kwargs)
    if expected is not None:
        assert closed == expected
    assert runs_needed(**kwargs) == closed


@pytest.mark.parametrize("n, expected", [(50, 0.2568), (200, 0.1284), (500, 0.0812)])
def test_min_detectable_effect_matches_closed_form(n, expected):
    assert round(_closed_form_mde(n), 4) == expected
    assert min_detectable_effect(n) == expected


def test_runs_needed_rejects_target_above_one():
    # baseline 0.9 + delta 0.35 asks for a pass rate of 1.25. Clamping the target
    # to 1.0 while still dividing by 0.35 squared used to return 6.
    with pytest.raises(ValueError, match=r"baseline \+ delta"):
        runs_needed(delta=0.35, baseline=0.9)
