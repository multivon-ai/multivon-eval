"""suite.calibrate(): precision, recall and F1 are None when undefined (P13b).

Definitions (expected values are worked by hand from the confusion counts):
- precision = tp / (tp + fp), undefined when the judge passed no pair;
- recall = tp / (tp + fn), undefined when no pair is human-labelled pass;
- F1 = 2tp / (2tp + fp + fn), the closed form of the harmonic mean, which
  is 0 when tp = 0 and fp + fn > 0 and undefined only when tp = fp = fn = 0
  (no pair labelled pass or passed by the judge);
- agreement = (tp + tn) / n, undefined at n = 0.
Before this change every undefined value was reported as 0.0, which reads
as "the judge is always wrong".
"""
from __future__ import annotations

import pytest

from multivon_eval import EvalCase, EvalSuite
from multivon_eval.evaluators.deterministic import NotEmpty


def _pairs(tp: int = 0, fp: int = 0, fn: int = 0, tn: int = 0):
    # NotEmpty passes "text" and fails "". The label sets the human side.
    spec = [("text", True)] * tp + [("text", False)] * fp
    spec += [("", True)] * fn + [("", False)] * tn
    return [(EvalCase(f"c{i}"), out, label) for i, (out, label) in enumerate(spec)]


def _calibrate(**counts):
    return EvalSuite("cal").add_evaluator(NotEmpty()).calibrate(_pairs(**counts))


def test_no_predicted_pass_leaves_precision_undefined():
    r = _calibrate(fn=2, tn=3)
    assert r.precision is None
    assert r.recall == 0.0
    assert r.f1 == 0.0
    row = r.by_evaluator["not_empty"]
    assert row["precision"] is None
    assert row["recall"] == 0.0
    assert row["f1"] == 0.0


def test_no_human_pass_leaves_recall_undefined():
    r = _calibrate(fp=3, tn=2)
    assert r.precision == 0.0
    assert r.recall is None
    assert r.f1 == 0.0
    assert r.by_evaluator["not_empty"]["recall"] is None


def test_all_true_negatives_leave_all_three_undefined():
    r = _calibrate(tn=4)
    assert r.agreement == 1.0
    assert r.precision is None and r.recall is None and r.f1 is None
    row = r.by_evaluator["not_empty"]
    assert row["precision"] is None and row["recall"] is None and row["f1"] is None
    assert row["agreement"] == 1.0


def test_defined_values_unchanged():
    # tp=3 fp=1 fn=2 tn=4: P = 3/4, R = 3/5, F1 = 6/9.
    r = _calibrate(tp=3, fp=1, fn=2, tn=4)
    assert r.precision == 0.75
    assert r.recall == 0.6
    assert r.f1 == pytest.approx(6 / 9, abs=1e-4)
    assert r.agreement == 0.7


def test_no_pairs_has_no_estimate():
    r = EvalSuite("cal").add_evaluator(NotEmpty()).calibrate([])
    assert r.n == 0
    assert r.agreement is None
    assert r.precision is None and r.recall is None and r.f1 is None
    assert r.by_evaluator == {}
    text = str(r)
    assert "0 labeled cases" in text
    assert "Agreement:  undefined (no decisions)" in text
    assert "F1 Score:   undefined (no pair labelled pass or passed by the judge)" in text
    assert "true negative" not in text


def test_str_prints_undefined_instead_of_zero():
    text = str(_calibrate(fn=2, tn=3))
    assert "Precision:  undefined (the judge passed no pair)" in text
    assert "Recall:     0.0%" in text
    assert "F1 Score:   0.0%" in text
    text = str(_calibrate(tn=4))
    assert "Recall:     undefined (no pair is labelled pass)" in text
    assert "F1 Score:   undefined (no pair labelled pass or passed by the judge)" in text
    assert "F1=undefined" in text
