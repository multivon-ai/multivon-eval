"""A small saturated suite gets the power warning and the saturation warning.

They quote two different minimum detectable changes for the same n
(n = 3: "~100%" from baseline 0.70 and "~50%" from baseline 0.95), which
read as a contradiction while neither said which baseline it used. Each
figure now names its baseline and is printed in percentage points ("pp"),
the unit of the "10pp shift" and "5pp quality drop" in the same sentences:
the figure is an absolute difference of pass rates, not a relative change.
Each moves smoothly with n: one more case never makes a figure disappear or
jump.

Expected figures come from the closed form for a two-sided two-sample test
of proportions with equal variance at baseline p (stdlib NormalDist), not
from the library: delta = (z_0.975 + z_0.80) * sqrt(2 p (1 - p) / n),
capped at 1.
"""
from __future__ import annotations

import math
import re
from statistics import NormalDist

import pytest

from multivon_eval.result import CaseResult, EvalReport, EvalResult
from multivon_eval.reporters.terminal import print_report

_Z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.80)


def _mde_pct(n: int, p: float) -> int:
    return round(100 * min(_Z * math.sqrt(2 * p * (1 - p) / n), 1.0))


def _saturated(n: int, model_errors: int = 0) -> EvalReport:
    cases = [
        CaseResult(
            case_input=f"q{i}",
            actual_output="out",
            results=[EvalResult(evaluator="ev", score=1.0, passed=True)],
        )
        for i in range(n)
    ]
    cases += [
        CaseResult(case_input=f"e{i}", actual_output="", results=[], model_error="boom")
        for i in range(model_errors)
    ]
    return EvalReport(suite_name="s", case_results=cases)


def _printed(report: EvalReport, capsys) -> str:
    print_report(report)
    return " ".join(capsys.readouterr().out.split())


_POWER = re.compile(
    r"Power warning: (\d+) case\(s\) . minimum detectable change at 80% power "
    r"is ~(\d+)pp \(assuming a 70% baseline pass rate\)"
)
_SAT = re.compile(
    r"At n=(\d+), the smallest regression this suite can detect at 80% power "
    r"is ~(\d+)pp \(from the observed pass rate, capped at 95%\)"
)


@pytest.mark.parametrize("n", [4, 5, 30, 81, 82])
def test_both_figures_name_their_baseline(n, capsys):
    out = _printed(_saturated(n), capsys)
    power = _POWER.search(out)
    sat = _SAT.search(out)
    assert power and sat, out
    assert (int(power.group(1)), int(power.group(2))) == (n, _mde_pct(n, 0.70))
    assert (int(sat.group(1)), int(sat.group(2))) == (n, _mde_pct(n, 0.95))
    assert "Graduate" in out


def test_quickstart_size_figures(capsys):
    # n = 3 printed "~100pp" and "~50pp" until P16; by Fisher's exact test no
    # change is detectable below 4 cases per run, so neither line prints a
    # figure there now (tests/test_power_tiny_n.py). n = 4 keeps both:
    # 0.70 baseline gives 0.9078, 0.95 baseline gives 0.4318.
    out = _printed(_saturated(3), capsys)
    assert _POWER.search(out) is None and _SAT.search(out) is None, out
    out = _printed(_saturated(4), capsys)
    assert _POWER.search(out).group(2) == "91" == str(_mde_pct(4, 0.70))
    assert _SAT.search(out).group(2) == "43" == str(_mde_pct(4, 0.95))


@pytest.mark.parametrize("n,power_pct,sat_pct", [(82, 20, 10), (83, None, 9)])
def test_no_jump_at_the_power_warning_boundary(n, power_pct, sat_pct, capsys):
    # 0.70 baseline: 0.2005 at n = 82, 0.1993 at n = 83, so the power warning
    # (threshold 0.20) stops at 82. The saturation figure goes 0.0954 to
    # 0.0948 and is printed at both sizes.
    out = _printed(_saturated(n), capsys)
    power = _POWER.search(out)
    if power_pct is None:
        assert power is None, out
    else:
        assert int(power.group(2)) == power_pct == _mde_pct(n, 0.70)
    assert int(_SAT.search(out).group(2)) == sat_pct == _mde_pct(n, 0.95)


def test_large_saturated_suite_keeps_its_own_figure(capsys):
    out = _printed(_saturated(100), capsys)
    assert "Power warning" not in out
    assert int(_SAT.search(out).group(2)) == _mde_pct(100, 0.95)


@pytest.mark.parametrize("passed,errors", [(4, 1), (4, 47)])
def test_errored_cases_each_figure_states_its_n(passed, errors, capsys):
    # Pins current behaviour, not an endorsement: the power warning computes
    # its figure from report.total, which counts cases with a model error,
    # while the saturation line uses only evaluated cases. Each prints its own
    # n next to its figure so a reader can see the difference.
    report = _saturated(passed, model_errors=errors)
    out = _printed(report, capsys)
    power = _POWER.search(out)
    sat = _SAT.search(out)
    total = passed + errors
    assert (int(power.group(1)), int(power.group(2))) == (total, _mde_pct(total, 0.70))
    assert (int(sat.group(1)), int(sat.group(2))) == (passed, _mde_pct(passed, 0.95))
