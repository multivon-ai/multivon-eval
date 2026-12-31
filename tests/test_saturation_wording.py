"""The saturation line counts cases, and claims a 5pp drop is noise only when it is.

The line printed "3/3 trials passed" although ``report.passed`` and
``report.evaluated`` count cases, and it always ended with "a real 5pp
quality drop would look like noise", even when the figure it had just
printed was below 5pp.

Expected boundary from the closed form for a two-sided two-sample test of
proportions at baseline 0.95 (stdlib NormalDist, not the library):
delta = (z_0.975 + z_0.80) * sqrt(2 * 0.95 * 0.05 / n). delta <= 0.05 needs
n >= 298.3, so n = 297 gives 0.05010 (the clause stays) and n = 299 gives
0.04994 (it goes). n = 298 (0.05002) is left out: the library rounds the
figure to 4 places, and either side of 5pp is defensible there.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import pytest

from multivon_eval.reporters.terminal import print_report
from multivon_eval.result import CaseResult, EvalReport, EvalResult

_Z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.80)
_NOISE = "a real 5pp quality drop would look like noise"


def _delta(n: int) -> float:
    return _Z * math.sqrt(2 * 0.95 * 0.05 / n)


def _printed(n: int, capsys) -> str:
    cases = [
        CaseResult(case_input=f"q{i}", actual_output="out",
                   results=[EvalResult(evaluator="ev", score=1.0, passed=True)])
        for i in range(n)
    ]
    print_report(EvalReport(suite_name="s", case_results=cases))
    return " ".join(capsys.readouterr().out.split())


def test_boundary_from_the_closed_form():
    assert _delta(297) > 0.0501 and _delta(299) < 0.0500


@pytest.mark.parametrize("n", [3, 5, 50, 297])
def test_noise_clause_kept_while_5pp_is_undetectable(n, capsys):
    out = _printed(n, capsys)
    assert f"Saturated: {n}/{n} cases passed" in out, out
    assert _NOISE in out, out


@pytest.mark.parametrize("n", [299, 400, 1000])
def test_noise_clause_dropped_once_5pp_is_detectable(n, capsys):
    out = _printed(n, capsys)
    assert f"Saturated: {n}/{n} cases passed" in out, out
    assert _NOISE not in out, out
    assert "Graduate" in out
