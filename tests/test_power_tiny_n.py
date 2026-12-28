"""Below 4 cases per run no pass-rate change is detectable at alpha 0.05.

The power and saturation lines printed a normal-approximation figure at any
n: at n = 3, "~100pp" and "~50pp". By Fisher's exact test, even 3/3 passing
against 0/3 gives two-sided p = 0.10, so no change of any size is
detectable. Those lines now say so instead of printing a figure.

Expected values come from a brute-force Fisher exact test written here
(enumerate every 2x2 outcome, sum the hypergeometric probabilities no larger
than the observed one), not from ``multivon_eval._detectable``, which uses
the closed form 2 / C(2n, n).
"""
from __future__ import annotations

import math
import re

import pytest

from multivon_eval._detectable import any_change_detectable, best_case_fisher_p
from multivon_eval.reporters.terminal import print_report
from multivon_eval.result import CaseResult, EvalReport, EvalResult


def _fisher_two_sided(a: int, b: int, n: int) -> float:
    """p for a/n passing in run 1 against b/n passing in run 2."""
    k = a + b
    total = math.comb(2 * n, k)
    probs = {
        x: math.comb(n, x) * math.comb(n, k - x) / total
        for x in range(max(0, k - n), min(k, n) + 1)
    }
    observed = probs[a]
    return min(1.0, sum(p for p in probs.values() if p <= observed * (1 + 1e-9)))


def _min_p_over_outcomes(n: int) -> float:
    return min(_fisher_two_sided(a, b, n) for a in range(n + 1) for b in range(n + 1))


@pytest.mark.parametrize("n", range(1, 11))
def test_closed_form_is_the_smallest_p_of_any_outcome(n):
    assert best_case_fisher_p(n) == pytest.approx(_min_p_over_outcomes(n), rel=1e-12)


@pytest.mark.parametrize("n,expected", [(1, 1.0), (2, 1 / 3), (3, 0.1), (4, 2 / 70)])
def test_known_values(n, expected):
    assert best_case_fisher_p(n) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("n", range(0, 12))
def test_detectable_threshold_matches_enumeration(n):
    expected = n >= 1 and _min_p_over_outcomes(n) < 0.05
    assert any_change_detectable(n) is expected
    assert any_change_detectable(n) is (n >= 4)


def test_stricter_alpha_moves_the_threshold():
    # 2 / C(10, 5) = 0.0079 and 2 / C(8, 4) = 0.029: at alpha 0.01 n = 5 is the first.
    assert [n for n in range(1, 8) if any_change_detectable(n, alpha=0.01)][0] == 5


def _report(passed: int, failed: int = 0, model_errors: int = 0) -> EvalReport:
    def case(i, ok):
        return CaseResult(
            case_input=f"q{i}",
            actual_output="out",
            results=[EvalResult(evaluator="ev", score=float(ok), passed=ok)],
        )

    cases = [case(i, True) for i in range(passed)]
    cases += [case(passed + i, False) for i in range(failed)]
    cases += [
        CaseResult(case_input=f"e{i}", actual_output="", results=[], model_error="boom")
        for i in range(model_errors)
    ]
    return EvalReport(suite_name="s", case_results=cases)


def _printed(report: EvalReport, capsys) -> str:
    print_report(report)
    return " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("passed,failed", [(1, 0), (1, 1), (2, 1), (3, 0)])
def test_power_warning_prints_no_figure_below_four_cases(passed, failed, capsys):
    n = passed + failed
    out = _printed(_report(passed, failed), capsys)
    assert "minimum detectable change" not in out, out
    p = f"{_min_p_over_outcomes(n):.2f}"
    assert f"Power warning: {n} case(s)" in out, out
    assert (
        f"too few cases for Fisher's exact test to detect any change: even {n}/{n} passing against 0/{n} "
        f"gives p = {p} (two-sided)."
    ) in out, out


def test_power_warning_keeps_its_figure_at_four_cases(capsys):
    out = _printed(_report(4), capsys)
    assert re.search(r"Power warning: 4 case\(s\) . minimum detectable change", out), out
    assert "to detect any change" not in out


def test_saturation_line_at_three_cases_names_no_figure(capsys):
    out = _printed(_report(3), capsys)
    assert "Saturated: 3/3 trials passed" in out, out
    assert "the smallest regression this suite can detect" not in out
    assert (
        "At n=3, no regression is detectable by Fisher's exact test: even 3/3 passing against 0/3 "
        "gives p = 0.10 (two-sided)"
    ) in out, out
    assert "Graduate" in out


def test_saturation_line_at_four_cases_keeps_its_figure(capsys):
    out = _printed(_report(4), capsys)
    assert "At n=4, the smallest regression this suite can detect" in out, out


def test_errored_cases_each_line_uses_its_own_n(capsys):
    # 3 evaluated + 1 model error: the power warning counts all 4 cases (as
    # before) and keeps a figure; the saturation line counts the 3 evaluated
    # and says nothing is detectable.
    out = _printed(_report(3, model_errors=1), capsys)
    assert re.search(r"Power warning: 4 case\(s\) . minimum detectable change", out), out
    assert "At n=3, no regression is detectable" in out, out
