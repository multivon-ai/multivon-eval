"""A small saturated suite gets the power warning and the saturation warning.

They used to quote two different minimum detectable changes for the same n
(n = 3: "~100%" from baseline 0.70 and "~50%" from baseline 0.95), which
reads as a contradiction. When the power warning has printed its figure, the
saturation warning must not print a second one.
"""
from __future__ import annotations

import re

import pytest

from multivon_eval.result import CaseResult, EvalReport, EvalResult
from multivon_eval.reporters.terminal import print_report


def _saturated(n: int) -> EvalReport:
    cases = [
        CaseResult(
            case_input=f"q{i}",
            actual_output="out",
            results=[EvalResult(evaluator="ev", score=1.0, passed=True)],
        )
        for i in range(n)
    ]
    return EvalReport(suite_name="s", case_results=cases)


def _printed(report: EvalReport, capsys) -> str:
    print_report(report)
    return " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("n", [3, 5, 30, 81])
def test_one_detectable_change_figure_when_both_warnings_fire(n, capsys):
    out = _printed(_saturated(n), capsys)
    assert "Power warning" in out
    assert "Saturated" in out
    assert "Graduate" in out
    figures = re.findall(r"at 80% power is ~(\d+)%", out)
    assert len(figures) == 1, out


def test_large_saturated_suite_keeps_its_own_figure(capsys):
    # n = 100: the power warning stays quiet (MDE 0.18 at baseline 0.70),
    # so the saturation warning is the only place the figure appears.
    out = _printed(_saturated(100), capsys)
    assert "Power warning" not in out
    assert "Saturated" in out
    assert len(re.findall(r"at 80% power is ~(\d+)%", out)) == 1
