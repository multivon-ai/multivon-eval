"""One rule for "this case has an expected behaviour" (E42).

``case_gates.gate_well_formed`` and ``input_gate._case_well_formed`` used to
keep separate copies of the rule: the first accepted ``expected_output=NaN``
(``str(nan)`` is "nan"), the second accepted only strings, so a case labelled
``expected_output=False`` counted in one and not the other.
"""
from __future__ import annotations

import pytest

from multivon_eval.case import EvalCase
from multivon_eval.case_gates import gate_well_formed
from multivon_eval.input_gate import _case_well_formed

NAN = float("nan")
INF = float("inf")


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_non_finite_expected_output_is_not_a_label(bad):
    assert not gate_well_formed(EvalCase(input="q", expected_output=bad)).passed


@pytest.mark.parametrize("good", ["yes", False, True, 0, 1, 2.5, -0.0])
def test_scalar_expected_output_is_a_label(good):
    assert gate_well_formed(EvalCase(input="q", expected_output=good)).passed


# (expected_output, metadata, well formed?)
TABLE = [
    ("answer", {}, True),
    ("   ", {}, False),
    (None, {}, False),
    (False, {}, True),
    (0, {}, True),
    (1.5, {}, True),
    (NAN, {}, False),
    (INF, {}, False),
    (None, {"expected": False}, True),
    (None, {"expected": 0}, True),
    (None, {"expected_behavior": "refuses"}, True),
    (None, {"expected_response": "  "}, False),
    (None, {"expected": NAN}, False),
    (None, {"expected": -INF}, False),
    (None, {"expected": None}, False),
    (None, {"expected": ["a"]}, False),
    (NAN, {"expected": "fallback text"}, True),
]


@pytest.mark.parametrize("expected_output,metadata,want", TABLE)
def test_gate_and_input_gate_agree(expected_output, metadata, want):
    case = EvalCase(input="q", expected_output=expected_output, metadata=dict(metadata))
    as_dict = {"input": "q", "expected_output": expected_output, "metadata": dict(metadata)}
    assert gate_well_formed(case).passed is want
    assert _case_well_formed(case) is want
    assert _case_well_formed(as_dict) is want


def test_huge_int_expected_output_does_not_overflow():
    big = 10 ** 400  # math.isfinite(big) raises OverflowError
    assert gate_well_formed(EvalCase(input="q", expected_output=big)).passed
    assert _case_well_formed({"input": "q", "expected_output": big})


def test_non_dict_metadata_is_not_a_label_and_does_not_crash():
    assert _case_well_formed({"input": "q", "metadata": ["x"]}) is False


def test_failure_reason_says_label_not_text():
    r = gate_well_formed(EvalCase(input="q", metadata={"expected": None}))
    assert r.passed is False
    assert r.reason == "no expected_output and no expected-behavior label in metadata"


def test_input_checks_still_differ():
    # Documented in the changelog: only the expected-behavior half is shared.
    assert gate_well_formed(EvalCase(input=123, expected_output="ok")).passed is False
    assert _case_well_formed({"input": 123, "expected_output": "ok"}) is True
