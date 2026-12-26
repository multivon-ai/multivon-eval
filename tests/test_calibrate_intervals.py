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
from multivon_eval.evaluators.deterministic import NotEmpty
from multivon_eval.result import EvalResult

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
