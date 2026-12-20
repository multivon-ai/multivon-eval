"""PairwiseReport must not name a winner without evidence.

Expected p-values are the exact two-sided sign test, written as fractions
worked by hand: p = 2 * sum_{k<=min} C(n, k) / 2**n, capped at 1.
They agree with scipy.stats.binomtest(min, n, 0.5).pvalue.
"""

import pytest

from multivon_eval.result import PairwiseReport, PairwiseResult


def _report(wins_a: int, wins_b: int, ties: int = 0) -> PairwiseReport:
    winners = ["A"] * wins_a + ["B"] * wins_b + ["Tie"] * ties
    return PairwiseReport(
        suite_name="s",
        model_a_id="alpha",
        model_b_id="beta",
        results=[
            PairwiseResult(case_input=str(i), output_a="", output_b="",
                           winner=w, reason="")
            for i, w in enumerate(winners)
        ],
    )


def _verdict_line(report: PairwiseReport) -> str:
    return str(report).splitlines()[-1]


@pytest.mark.parametrize("wins_a,wins_b,expected", [
    (3, 1, 10 / 16),            # C(4,0)+C(4,1) = 5; 2*5/16
    (1, 3, 10 / 16),
    (6, 4, 772 / 1024),         # 1+10+45+120+210 = 386; 2*386/1024
    (15, 2, 308 / 131072),      # 1+17+136 = 154; 2*154/2**17
    (5, 0, 2 / 32),             # one-sided tail 1/32, doubled
    (6, 0, 2 / 64),
    (2, 2, 1.0),                # doubled tail exceeds 1, capped
    (1, 0, 1.0),
])
def test_p_value_is_exact_sign_test(wins_a, wins_b, expected):
    assert _report(wins_a, wins_b, ties=3).p_value() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("wins_a,wins_b", [(3, 1), (6, 4), (1, 3), (5, 0), (4, 4)])
def test_not_significant_names_no_winner(wins_a, wins_b):
    line = _verdict_line(_report(wins_a, wins_b))
    assert "No significant difference" in line
    assert "alpha" not in line and "beta" not in line


def test_significant_names_the_winner():
    line = _verdict_line(_report(15, 2))
    assert line.strip().startswith("Verdict: alpha")
    assert "significant" in line and "not significant" not in line
    assert "beta" in _verdict_line(_report(2, 15))


def test_six_to_nothing_is_significant():
    # 2/64 = 0.03125 < 0.05: the smallest all-one-way count that is.
    assert "Verdict: alpha" in _verdict_line(_report(6, 0))


def test_no_decided_pairs_reports_no_evidence_not_p_one():
    report = _report(0, 0, ties=5)
    assert report.p_value() is None
    line = _verdict_line(report)
    assert "p=1" not in line
    assert "no decided pairs" in line.lower()


def test_empty_report_reports_no_evidence():
    report = _report(0, 0)
    assert report.p_value() is None
    assert "no decided pairs" in _verdict_line(report).lower()
