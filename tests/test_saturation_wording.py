"""The saturation line counts cases, and claims a 5pp drop is noise only when it is.

The line printed "3/3 trials passed" although ``report.passed`` and
``report.evaluated`` count cases, and it always ended with "a real 5pp
quality drop would look like noise", even when the figure it had just
printed was 5pp or less.

The decision uses the printed (whole-pp) figure, so the clause goes once the
line shows "~5pp". Expected boundary from the library's formula at baseline
0.95, recomputed independently with stdlib NormalDist:
delta = (z_0.975 + z_0.80) * sqrt(2 * 0.95 * 0.05 / n). This pools the
variance at the baseline; it is what ``min_detectable_effect`` computes, not
an exact two-sample power derivation. The printed figure rounds to 5 once
delta < 0.055, which needs n >= 246.5: n = 246 gives 0.05506 ("~6pp", the
clause stays) and n = 247 gives 0.05494 ("~5pp", it goes).
"""
from __future__ import annotations

import math
import re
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


def _figure(out: str) -> int | None:
    m = re.search(r"can detect at 80% power is ~(\d+)pp", out)
    return int(m.group(1)) if m else None


def test_boundary_from_the_closed_form():
    assert _delta(246) > 0.0550 and _delta(247) < 0.0550


@pytest.mark.parametrize("n", [3, 5, 50, 246])
def test_noise_clause_kept_while_5pp_is_undetectable(n, capsys):
    out = _printed(n, capsys)
    assert f"Saturated: {n}/{n} cases passed" in out, out
    assert _NOISE in out, out


@pytest.mark.parametrize("n", [247, 260, 297, 299, 400, 1000])
def test_noise_clause_dropped_once_5pp_is_detectable(n, capsys):
    out = _printed(n, capsys)
    assert f"Saturated: {n}/{n} cases passed" in out, out
    assert _NOISE not in out, out
    assert "Graduate" in out


@pytest.mark.parametrize("n", [50, 200, 246, 247, 260, 297, 298, 299, 400])
def test_printed_figure_and_clause_agree(n, capsys):
    out = _printed(n, capsys)
    figure = _figure(out)
    assert figure is not None, out
    assert figure == round(_delta(n) * 100), out
    assert (_NOISE in out) == (figure > 5), out
