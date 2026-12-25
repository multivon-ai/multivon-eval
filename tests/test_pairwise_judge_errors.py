"""run_pairwise must not count judge failures as ties or as wins.

A tie is a judge verdict ("neither is better"). A judge that raised, or a
reply whose first line is not A, B or Tie, is no verdict at all; counting it
as a tie hides it, and reading "ANSWER: B" as a win for A is worse.
"""
from __future__ import annotations

import pytest

import multivon_eval.evaluators.llm_judge as llm_judge
import multivon_eval.judge as judge_mod
from multivon_eval import EvalCase, EvalSuite


def _run(monkeypatch, replies):
    replies = list(replies)

    def fake_call(prompt, resolved, max_tokens=200):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm_judge, "_call", fake_call)
    monkeypatch.setattr(judge_mod, "resolve_judge", lambda judge=None: object())
    suite = EvalSuite("pw")
    for i in range(len(replies)):
        suite.add_case(EvalCase(f"q{i}"))
    return suite.run_pairwise(lambda s: "a", lambda s: "b", verbose=False)


def test_judge_exception_is_an_error_not_a_tie(monkeypatch):
    report = _run(monkeypatch, ["A\nbetter", RuntimeError("rate limited"), "Tie\nsame"])
    assert [r.winner for r in report.results] == ["A", "Error", "Tie"]
    assert report.wins_a == 1 and report.wins_b == 0
    assert report.ties == 1
    assert report.errors == 1
    assert "rate limited" in report.results[1].reason


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("A\nbecause", "A"),
        ("B", "B"),
        ("Tie\nequal", "Tie"),
        ("tie", "Tie"),
        ("A.", "A"),
        ("**B**\nclearer", "B"),
        ("'A'", "A"),
        ("Response B\nmore complete", "B"),
        ("Tie - both equal", "Tie"),
        ("Response 'B'", "B"),
        ("Response **B**", "B"),
        ("**Response B**", "B"),
        ("B - a clearer answer", "B"),  # lowercase article is not option A
        # "ß" upper-cases to "SS"; the tail must still be read as written.
        ("B - straße is a fine answer", "B"),
        ("b - größer, klar", "B"),
        ("Tie - A and B are equal", "Error"),  # any option letter: no verdict
        # A separator tail that names the other option is a comparison.
        ("A, B are equal", "Error"),
        ("A: weak; B: strong", "Error"),
        ("A) flawed, B) correct", "Error"),
        ("A - but B is close", "Error"),
        ("A-B", "Error"),
        ("A - not a tie", "Error"),
        ("Tie, though A is better", "Error"),
        ("A and B are equal", "Error"),
        ("B is better", "Error"),  # verdict must stand alone or before a separator
        # Not a verdict: these used to become A, B or Tie by first letter.
        ("ANSWER: B", "Error"),
        ("As both are wrong, neither.", "Error"),
        ("Both are fine", "Error"),
        ("I cannot decide", "Error"),
        ("", "Error"),
    ],
)
def test_first_line_must_be_a_verdict(monkeypatch, reply, expected):
    report = _run(monkeypatch, [reply])
    assert report.results[0].winner == expected


def test_errors_excluded_from_sign_test_counts(monkeypatch):
    # 3 A wins, 1 B win, 2 errors: the sign test sees 4 decided pairs, the
    # report still has 6 results.
    replies = ["A", "A", "A", "B", RuntimeError("x"), "maybe"]
    report = _run(monkeypatch, replies)
    assert report.total == 6
    assert report.wins_a + report.wins_b == 4
    assert report.ties == 0
    assert report.errors == 2


def test_verbose_run_prints_the_error_count(monkeypatch, capsys):
    monkeypatch.setattr(llm_judge, "_call", lambda p, r, max_tokens=200: "nonsense")
    monkeypatch.setattr(judge_mod, "resolve_judge", lambda judge=None: object())
    suite = EvalSuite("pw").add_case(EvalCase("q"))
    with pytest.warns(RuntimeWarning):
        suite.run_pairwise(lambda s: "a", lambda s: "b", verbose=True)
    out = capsys.readouterr().out
    assert out.count("Judge errors: 1 of 1") == 1


def test_str_shows_errors_only_when_there_are_some(monkeypatch):
    with_errors = _run(monkeypatch, ["A", "B", RuntimeError("x")])
    assert "Judge errors: 1 of 3" in str(with_errors)
    clean = _run(monkeypatch, ["A", "B"])
    assert "Judge errors" not in str(clean)


def test_every_judge_call_failing_warns(monkeypatch):
    with pytest.warns(RuntimeWarning, match="all 2 judge calls failed"):
        report = _run(monkeypatch, [RuntimeError("no key"), RuntimeError("no key")])
    assert report.errors == 2 and report.p_value() is None


def test_some_judge_calls_failing_does_not_warn(monkeypatch, recwarn):
    _run(monkeypatch, ["A", RuntimeError("x")])
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_errors_do_not_change_the_sign_test(monkeypatch):
    # Exact two-sided sign test on 3 wins to 1: 2 * (C(4,0) + C(4,1)) / 2**4
    # = 2 * 5 / 16 = 0.625. Two errors on top must give the same p-value.
    without = _run(monkeypatch, ["A", "A", "A", "B"])
    with_errors = _run(monkeypatch, ["A", "A", "A", "B", RuntimeError("x"), "maybe"])
    assert without.p_value() == pytest.approx(10 / 16, abs=1e-12)
    assert with_errors.p_value() == without.p_value()


def test_errors_and_ties_only_give_no_p_value(monkeypatch):
    report = _run(monkeypatch, ["Tie", RuntimeError("x"), "Tie"])
    assert report.wins_a + report.wins_b == 0
    assert report.p_value() is None
    assert "No decided pairs" in str(report)
