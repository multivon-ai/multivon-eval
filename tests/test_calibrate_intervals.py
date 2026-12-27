"""suite.calibrate() reports n and a Wilson interval per evaluator.

Expected bounds are closed forms, not values taken from the library:
- 8 of 10: Wilson 95% is (0.4902, 0.9433), the textbook value
  (centre (p + z^2/2n) / (1 + z^2/n), z = 1.959964).
- 10 of 10: the lower bound is n / (n + z^2) and the upper bound is 1.
- 0 of 4: the lower bound is 0 and the upper bound is z^2 / (n + z^2).
"""
from __future__ import annotations

from statistics import NormalDist

import pytest

from multivon_eval import EvalCase, EvalSuite
from multivon_eval.evaluators.base import Evaluator
from multivon_eval.evaluators.deterministic import Contains, NotEmpty
from multivon_eval.result import CalibrationResult, EvalResult

# Standard library quantile, independent of the package's own _norm_ppf.
Z = NormalDist().inv_cdf(0.975)


def _pairs(agree: int, disagree: int):
    # NotEmpty passes non-empty output; the human label matches it `agree`
    # times and contradicts it `disagree` times.
    pairs = [(EvalCase(f"a{i}"), "text", True) for i in range(agree)]
    pairs += [(EvalCase(f"d{i}"), "text", False) for i in range(disagree)]
    return pairs


def test_evaluator_row_has_n_and_wilson_interval():
    suite = EvalSuite("cal").add_evaluator(NotEmpty())
    result = suite.calibrate(_pairs(8, 2))
    row = result.by_evaluator["not_empty"]
    assert row["n"] == 10
    assert row["agreement"] == 0.8
    assert row["agreement_low"] == pytest.approx(0.4902, abs=1e-4)
    assert row["agreement_high"] == pytest.approx(0.9433, abs=1e-4)


def test_full_agreement_bounds():
    suite = EvalSuite("cal").add_evaluator(NotEmpty())
    row = suite.calibrate(_pairs(10, 0)).by_evaluator["not_empty"]
    assert row["agreement_low"] == pytest.approx(10 / (10 + Z * Z), abs=1e-4)
    assert row["agreement_high"] == 1.0


def test_zero_agreement_bounds():
    suite = EvalSuite("cal").add_evaluator(NotEmpty())
    row = suite.calibrate(_pairs(0, 4)).by_evaluator["not_empty"]
    assert row["n"] == 4
    assert row["agreement_low"] == 0.0
    assert row["agreement_high"] == pytest.approx(Z * Z / (4 + Z * Z), abs=1e-4)


class _SkipOdd(Evaluator):
    name = "skip_odd"

    def evaluate(self, case, output):
        skipped = case.input.endswith(("1", "3", "5", "7", "9"))
        return EvalResult(
            evaluator=self.name, score=1.0, passed=True, reason="",
            metadata={"skipped": True} if skipped else {},
        )


def test_skipped_decisions_are_not_counted_in_n():
    suite = EvalSuite("cal").add_evaluators(NotEmpty(), _SkipOdd())
    result = suite.calibrate(_pairs(10, 0))
    assert result.by_evaluator["not_empty"]["n"] == 10
    assert result.by_evaluator["skip_odd"]["n"] == 5


def test_str_prints_interval_and_n_per_evaluator():
    suite = EvalSuite("cal").add_evaluator(NotEmpty())
    text = str(suite.calibrate(_pairs(8, 2)))
    assert "not_empty: agreement=80.0% (95% CI 49.0%-94.3%, n=10)" in text


def test_same_name_evaluators_share_a_row_without_an_interval():
    # Both are named "contains", so they land in one row and judge each
    # labeled pair twice. Pair 1 ("a", human pass): first agrees, second
    # disagrees. Pair 2 ("b", human fail): first agrees, second disagrees.
    suite = EvalSuite("cal").add_evaluators(Contains(["a"]), Contains(["b"]))
    result = suite.calibrate([(EvalCase("q"), "a", True), (EvalCase("r"), "b", False)])
    row = result.by_evaluator["contains"]
    assert row["n"] == 4
    assert row["pairs"] == 2
    assert row["agreement"] == 0.5
    assert "agreement_low" not in row and "agreement_high" not in row
    assert "contains: agreement=50.0% (n=4 decisions on 2 pairs, no interval)" in str(result)


def test_distinct_names_keep_their_intervals_and_have_no_pairs_key():
    suite = EvalSuite("cal").add_evaluators(NotEmpty(), Contains(["text"]))
    result = suite.calibrate(_pairs(8, 2))
    for row in result.by_evaluator.values():
        assert row["n"] == 10
        assert "pairs" not in row
        assert row["agreement_low"] == pytest.approx(0.4902, abs=1e-4)


class _SkipAll(Evaluator):
    name = "skip_all"

    def evaluate(self, case, output):
        return EvalResult(
            evaluator=self.name, score=1.0, passed=True, reason="",
            metadata={"skipped": True},
        )


def test_evaluator_that_skips_every_pair_has_no_row():
    suite = EvalSuite("cal").add_evaluators(NotEmpty(), _SkipAll())
    result = suite.calibrate(_pairs(3, 0))
    assert "skip_all" not in result.by_evaluator
    assert result.by_evaluator["not_empty"]["n"] == 3


def _hand_built(row):
    return str(CalibrationResult(
        n=5, agreement=0.8, precision=0.8, recall=1.0, f1=0.8889,
        by_evaluator={"x": row},
    ))


def test_str_prints_n_without_an_interval():
    text = _hand_built({"n": 5, "agreement": 0.8, "f1": 0.8889})
    assert "x: agreement=80.0% (n=5)  F1=88.9%" in text


def test_str_prints_interval_without_n():
    text = _hand_built({"agreement": 0.8, "agreement_low": 0.3755,
                        "agreement_high": 0.9638, "f1": 0.8889})
    assert "x: agreement=80.0% (95% CI 37.5%-96.4%)  F1=88.9%" in text


def test_str_without_n_or_interval_prints_the_old_line():
    text = _hand_built({"agreement": 0.8, "f1": 0.8889})
    assert "x: agreement=80.0%  F1=88.9%" in text
