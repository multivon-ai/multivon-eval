"""gate_well_formed: a non-string label in metadata counts like expected_output.

``expected_output=False`` (or 0) already passed the gate, because the check
is ``str(value).strip()``. The same label stored as ``metadata["expected"]``
was rejected, because the metadata check accepted only strings. ``mutate``
checks the parent case with this gate, so every mutant of such a case was
dropped as malformed. Audit finding 5 on ``case_gates.py`` (2026-12-13).
"""
from __future__ import annotations

import pytest

from multivon_eval import EvalCase
from multivon_eval.case_gates import gate_well_formed
from multivon_eval.mutate import mutate_cases


@pytest.mark.parametrize("label", [False, True, 0, 1, 0.0, 2.5])
@pytest.mark.parametrize("key", ["expected", "expected_behavior"])
def test_scalar_metadata_label_passes(key, label):
    case = EvalCase(input="Is this message spam?", metadata={key: label})
    assert gate_well_formed(case).passed


@pytest.mark.parametrize("label", [False, 0])
def test_metadata_label_matches_expected_output_rule(label):
    as_output = gate_well_formed(EvalCase(input="q", expected_output=label))
    as_meta = gate_well_formed(EvalCase(input="q", metadata={"expected": label}))
    assert as_output.passed and as_meta.passed


@pytest.mark.parametrize(
    "label",
    [None, "", "   ", [], {}, ["a"], {"a": 1},
     float("nan"), float("inf"), float("-inf")],
)
def test_missing_blank_or_container_metadata_label_still_fails(label):
    res = gate_well_formed(EvalCase(input="q", metadata={"expected": label}))
    assert not res.passed
    assert "expected" in res.reason


def test_huge_int_label_passes_without_overflow():
    assert gate_well_formed(EvalCase(input="q", metadata={"expected": 10**400})).passed


def test_mutants_of_a_false_labelled_case_are_kept():
    parent = EvalCase(
        input="Is this message spam? Win a free cruise now",
        metadata={"expected": False},
    )
    mutants, report = mutate_cases([parent], mutations=["whitespace_noise"], seed=0)
    assert report.dropped_malformed == 0
    assert len(mutants) == report.accepted >= 1
