"""at_grid_edge and perfect_in_sample_f1 on calibration rows (E30, slice 1).

Expected values are read off `_calibration_data/v2.json` by hand: the sweep
is 0.30..0.90 (its methodology string), so a row is at the edge when its
threshold is 0.3 or 0.9, and perfect_in_sample_f1 is set when its F1 is
1.0. Counts: 13 of the 20 v2 rows sit at an edge, 6 rows have F1 1.0
(all relevance rows except claude-haiku-4-5-20251001, F1 0.976).
"""
from __future__ import annotations

import json
from importlib import resources

import pytest

from multivon_eval import CalibrationEntry, JudgeConfig, calibration_provenance, load_calibration
from multivon_eval.calibration import SWEEP_MAX, SWEEP_MIN


def _entry(threshold: float, f1: float | None) -> CalibrationEntry:
    return CalibrationEntry(
        evaluator="x", judge_model="m", threshold=threshold,
        dataset="d", dataset_hash="h", n=10, f1=f1,
    )


def _methodology(name: str) -> str:
    data = resources.files("multivon_eval._calibration_data")
    return json.loads(data.joinpath(name).read_text(encoding="utf-8"))["methodology"]


def test_sweep_bounds_match_every_shipped_table():
    # SWEEP_MIN/SWEEP_MAX hold for v1 and v2 only. A new table fails here
    # until its sweep range is checked and at_grid_edge learns its bounds.
    data = resources.files("multivon_eval._calibration_data")
    tables = {p.name for p in data.iterdir() if p.name.endswith(".json")}
    assert tables == {"v1.json", "v2.json"}
    assert "[0.30..0.90]" in _methodology("v2.json")
    # v1 names the script whose THRESHOLD_RANGE is 0.30..0.90 in 0.05 steps.
    v1 = _methodology("v1.json")
    assert "run_threshold_calibration.py" in v1 and "0.05" in v1
    assert (SWEEP_MIN, SWEEP_MAX) == (0.30, 0.90)


def test_v1_counts():
    # Read off v1.json by hand: 15 rows, 6 without F1 (claude-opus-4-7 and
    # gpt-4o for each of the three evaluators), 8 at 0.3 or 0.9, 2 with F1 1.0.
    entries = load_calibration(version="v1").entries
    assert len(entries) == 15
    assert sum(e.f1 is None for e in entries) == 6
    assert sum(e.at_grid_edge is None for e in entries) == 6
    assert sum(e.at_grid_edge is True for e in entries) == 8
    assert sum(e.perfect_in_sample_f1 is True for e in entries) == 2


def test_dataset_hash_is_a_label_in_shipped_tables():
    for version in ("v1", "v2"):
        for e in load_calibration(version=version).entries:
            assert e.dataset_hash.endswith("c"), e.dataset_hash
            assert len(e.dataset_hash) < 64


def test_v2_counts():
    entries = load_calibration(version="v2").entries
    assert len(entries) == 20
    assert sum(e.at_grid_edge is True for e in entries) == 13
    assert sum(e.perfect_in_sample_f1 is True for e in entries) == 6
    assert all(e.perfect_in_sample_f1 is not None for e in entries)


@pytest.mark.parametrize("evaluator, model, edge, perfect", [
    ("faithfulness", "claude-haiku-4-5-20251001", True, False),   # 0.9, F1 0.783
    ("faithfulness", "gpt-4o", False, False),                      # 0.85
    ("hallucination", "claude-haiku-4-5-20251001", False, False),  # 0.55, F1 0.812
    ("hallucination", "gemma-4-31b-it", False, False),             # 0.35, one step in
    ("hallucination", "gpt-4o-mini", True, False),                 # 0.3, F1 0.756
    ("relevance", "claude-haiku-4-5-20251001", True, False),       # 0.3, F1 0.976
    ("relevance", "claude-sonnet-4-6", True, True),                # 0.3, F1 1.0
    ("relevance", "gpt-5.5", False, True),                         # 0.55, F1 1.0
])
def test_v2_rows(evaluator, model, edge, perfect):
    prov = calibration_provenance(evaluator, JudgeConfig(model=model), version="v2")
    assert prov is not None
    assert prov.at_grid_edge is edge
    assert prov.perfect_in_sample_f1 is perfect


def test_v1_row_without_f1_is_unknown():
    prov = calibration_provenance("hallucination", JudgeConfig(model="claude-opus-4-7"), version="v1")
    assert prov is not None and prov.f1 is None
    assert prov.perfect_in_sample_f1 is None
    assert prov.at_grid_edge is None  # 0.7, and no sweep result on the row


@pytest.mark.parametrize("threshold, edge", [
    (0.30, True), (0.3, True), (0.9, True), (0.90, True),
    (0.1 + 0.2, True),  # 0.30000000000000004 still counts as the edge
    (0.35, False), (0.85, False), (0.29, False), (0.95, False), (0.7, False),
])
def test_edge_rule(threshold, edge):
    assert _entry(threshold, 0.8).at_grid_edge is edge


@pytest.mark.parametrize("f1, perfect", [
    (1.0, True), (1, True), (0.999, False), (0.0, False), (None, None),
])
def test_perfect_rule(f1, perfect):
    assert _entry(0.5, f1).perfect_in_sample_f1 is perfect


def test_edge_is_unknown_without_f1():
    assert _entry(0.3, None).at_grid_edge is None


def test_flags_are_not_dataclass_fields():
    # Derived, so the JSON tables and anything built from dataclass fields
    # (lockfile fingerprints, audit packages) are unchanged.
    from dataclasses import fields
    names = {f.name for f in fields(CalibrationEntry)}
    assert "at_grid_edge" not in names and "perfect_in_sample_f1" not in names
