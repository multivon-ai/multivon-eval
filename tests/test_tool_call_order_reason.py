"""ToolCallAccuracy(require_order=True) names an expected tool that was
called, but out of order, as "called out of order", not as missing.

Before, calls [lookup_order, refund_order] against expected
[refund_order, lookup_order] said "Missing tools: ['lookup_order']",
though lookup_order was called. Scores are unchanged.
"""
from __future__ import annotations

from multivon_eval import AgentStep, EvalCase, ToolCall
from multivon_eval.evaluators.agent import ToolCallAccuracy


def _run(called, expected, **kwargs):
    case = EvalCase(
        input="refund my order",
        agent_trace=[AgentStep(tool_calls=[ToolCall(name=n) for n in called])],
        expected_tool_calls=expected,
    )
    return ToolCallAccuracy(require_order=True, **kwargs).evaluate(case, "done")


def _lines(result):
    return result.reason.split("\n")


def test_reordered_tool_is_out_of_order_not_missing():
    result = _run(["lookup_order", "refund_order"], ["refund_order", "lookup_order"])
    assert result.score == 0.5
    assert _lines(result) == [
        "Called: ['lookup_order', 'refund_order']",
        "Expected: ['refund_order', 'lookup_order']",
        "Called out of order: ['lookup_order']",
    ]


def test_tool_never_called_is_still_missing():
    result = _run(["lookup_order"], ["lookup_order", "refund_order"])
    assert result.score == 0.5
    assert "Missing tools: ['refund_order']" in _lines(result)
    assert not any(line.startswith("Called out of order") for line in _lines(result))


def test_missing_and_out_of_order_reported_separately():
    result = _run(
        ["notify", "lookup_order"], ["lookup_order", "refund_order", "notify"]
    )
    # Subsequence match: lookup_order only; notify came before it.
    assert result.score == 1 / 3
    lines = _lines(result)
    assert "Missing tools: ['refund_order']" in lines
    assert "Called out of order: ['notify']" in lines


def test_repeated_tool_counts_each_occurrence():
    # Expected two searches; one was called, after summarize. Subsequence
    # matching consumes it for the first expected search, so the second
    # was never called at all.
    result = _run(["summarize", "search"], ["search", "summarize", "search"])
    assert result.score == 1 / 3
    lines = _lines(result)
    assert "Called out of order: ['summarize']" in lines
    assert "Missing tools: ['search']" in lines


def test_strict_mode_score_unchanged():
    result = _run(
        ["lookup_order", "refund_order", "email"],
        ["refund_order", "lookup_order"],
        penalize_unexpected=True,
    )
    # matches=1 over expected 2 + unexpected 1, as before.
    assert result.score == 1 / 3
    lines = _lines(result)
    assert "Called out of order: ['lookup_order']" in lines
    assert "Unexpected tools: ['email']" in lines
