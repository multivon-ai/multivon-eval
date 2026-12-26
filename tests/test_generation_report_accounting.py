"""GenerationReport.summary_line() says when the run fell short of the
request and when generated cases land in no bucket.

The docstring promises generated == accepted + every dropped bucket. A
summary that hides a shortfall or a gap in that sum is a silent cap.
"""
from __future__ import annotations

from multivon_eval.case_gates import GenerationReport


def test_shortfall_against_request_is_shown():
    report = GenerationReport(
        requested=50, generated=40, accepted=37,
        dropped_malformed=1, dropped_duplicate=2,
    )
    assert report.summary_line() == (
        "requested 50, generated 40, accepted 37 — dropped 2 duplicates, "
        "1 malformed"
    )


def test_request_met_keeps_the_existing_line():
    report = GenerationReport(
        requested=30, generated=30, accepted=27,
        dropped_malformed=1, dropped_duplicate=2,
    )
    assert report.summary_line() == (
        "generated 30, accepted 27 — dropped 2 duplicates, 1 malformed"
    )


def test_unaccounted_cases_are_counted_and_shown():
    report = GenerationReport(
        requested=10, generated=10, accepted=6, dropped_duplicate=1,
    )
    assert report.unaccounted == 3
    assert report.summary_line() == (
        "generated 10, accepted 6 — dropped 1 duplicates, 0 malformed, "
        "3 not accounted for"
    )


def test_every_bucket_counts_toward_the_invariant():
    report = GenerationReport(
        requested=20, generated=20, accepted=10, dropped_malformed=2,
        dropped_duplicate=3, dropped_hardness=4, dropped_unverified=1,
        hardness_skipped=False,
    )
    assert report.unaccounted == 0
    assert "not accounted for" not in report.summary_line()
