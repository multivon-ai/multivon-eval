"""Tests for ``multivon_eval.case_gates`` — per-case acceptance gates.

All deterministic, no network: the well-formed + duplicate gates are free
by design, and the hardness gate is exercised via a stub baseline +
deterministic evaluator (NotEmpty) so no judge is ever called.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from multivon_eval import EvalCase
from multivon_eval.case_gates import (
    JACCARD_DUPLICATE_THRESHOLD,
    GateResult,
    GenerationReport,
    _input_tokens,
    digest_inputs,
    gate_duplicate,
    gate_hardness,
    gate_well_formed,
    token_jaccard,
)


# ─── gate_well_formed ─────────────────────────────────────────────────────


def test_well_formed_passes_with_expected_output():
    case = EvalCase(input="What is the refund window?", expected_output="30 days")
    res = gate_well_formed(case)
    assert isinstance(res, GateResult)
    assert res.gate == "well_formed"
    assert res.passed


def test_well_formed_passes_with_metadata_expected_behavior():
    case = EvalCase(
        input="Ask about pricing",
        metadata={"expected_behavior": "Model should refuse to guess prices."},
    )
    assert gate_well_formed(case).passed


def test_well_formed_fails_on_empty_input():
    res = gate_well_formed(EvalCase(input="", expected_output="something"))
    assert not res.passed
    assert "input" in res.reason

    # Whitespace-only input is empty too.
    assert not gate_well_formed(EvalCase(input="   \n ", expected_output="x")).passed


def test_well_formed_fails_without_any_expected_behavior():
    res = gate_well_formed(EvalCase(input="A question with no answer key"))
    assert not res.passed
    assert "expected" in res.reason


def test_well_formed_ignores_blank_expected_output_and_blank_metadata():
    # Blank strings don't count as an expected behavior.
    assert not gate_well_formed(
        EvalCase(input="q", expected_output="  ", metadata={"expected_behavior": ""})
    ).passed


# ─── gate_duplicate ───────────────────────────────────────────────────────


def test_duplicate_loose_normalized_identical_inputs():
    accepted = [EvalCase(input="What is  the refund\nwindow?", expected_output="a")]
    dup = EvalCase(input="What is the refund window?", expected_output="b")
    res = gate_duplicate(dup, accepted)
    assert not res.passed
    assert "identical" in res.reason


def test_duplicate_token_jaccard_near_identical():
    # 6 shared tokens / 7 union tokens = 0.857 ≥ 0.85 → duplicate.
    accepted = [EvalCase(input="what is the standard refund window policy")]
    near = EvalCase(input="what is the refund window policy")
    res = gate_duplicate(near, accepted)
    assert not res.passed
    assert "Jaccard" in res.reason


def test_duplicate_distinct_inputs_pass():
    accepted = [EvalCase(input="What is the refund window?")]
    fresh = EvalCase(input="Can I ship internationally to Brazil?")
    assert gate_duplicate(fresh, accepted).passed


def test_duplicate_empty_accepted_list_passes():
    assert gate_duplicate(EvalCase(input="anything"), []).passed


def test_token_jaccard_math():
    a = _input_tokens("what is the refund window")
    b = _input_tokens("what is the refund window please")
    assert token_jaccard(a, b) == pytest.approx(5 / 6)
    assert token_jaccard(a, a) == 1.0
    assert token_jaccard(frozenset(), frozenset()) == 1.0
    assert 0.0 < JACCARD_DUPLICATE_THRESHOLD <= 1.0


def test_tokenization_is_casefolded_and_punctuation_free():
    assert _input_tokens("What's THE Refund-Window?") == _input_tokens(
        "what s the refund window"
    )


# Non-Latin inputs used to tokenize to the empty set, and two empty sets have
# Jaccard 1.0, so every non-Latin case after the first was dropped as a
# duplicate (2026-12-13 external audit of case_gates.py, finding 2).


@pytest.mark.parametrize("first, second", [
    ("東京の天気はどうですか？", "銀行口座を解約したいのですが。"),
    ("Как открыть счёт?", "Где мой заказ?"),
    ("كيف أفتح حسابا؟", "أين طلبي؟"),
])
def test_duplicate_distinct_non_latin_inputs_pass(first, second):
    accepted = [EvalCase(input=first, expected_output="a")]
    assert gate_duplicate(EvalCase(input=second, expected_output="b"), accepted).passed


def test_duplicate_identical_non_latin_inputs_still_caught():
    accepted = [EvalCase(input="Где  мой заказ?", expected_output="a")]
    assert not gate_duplicate(EvalCase(input="Где мой заказ?"), accepted).passed


def test_duplicate_near_identical_cyrillic_caught_by_jaccard():
    # 7 shared words / 8 in the union = 0.875 >= 0.85.
    accepted = [EvalCase(input="как мне вернуть деньги за этот заказ сегодня")]
    near = EvalCase(input="как мне вернуть деньги за этот заказ")
    res = gate_duplicate(near, accepted)
    assert not res.passed
    assert "Jaccard" in res.reason


def test_tokenization_keeps_accented_letters():
    # Was {"caf", "cr", "me"}: accented letters split words apart.
    assert _input_tokens("Café crème") == frozenset({"café", "crème"})


def test_duplicate_distinct_punctuation_only_inputs_pass():
    # No word tokens on either side: only the identity check can apply.
    accepted = [EvalCase(input="???", expected_output="a")]
    assert gate_duplicate(EvalCase(input="!!!", expected_output="b"), accepted).passed


# ─── gate_hardness (delegation) ───────────────────────────────────────────


def test_gate_hardness_delegates_to_validate_adversarial_cases():
    cases = [EvalCase(input="q", metadata={"stress_tests": ["NotEmpty"]})]
    baseline = lambda _x: ""  # noqa: E731

    with patch(
        "multivon_eval.auto.validate_adversarial_cases",
        return_value=(["kept"], ["report"]),
    ) as mocked:
        kept, reports = gate_hardness(
            cases, baseline, n_shots=5, hardness_band=(0.2, 0.8), judge=None,
        )

    assert kept == ["kept"]
    assert reports == ["report"]
    mocked.assert_called_once_with(
        cases, baseline, n_shots=5, hardness_band=(0.2, 0.8), judge=None,
    )


def test_gate_hardness_real_band_filtering_with_deterministic_evaluator():
    # NotEmpty is deterministic (no judge): an empty baseline output fails
    # every shot (failure_rate 1.0 → in band), a non-empty one never fails
    # (failure_rate 0.0 → out of band).
    hard = EvalCase(input="hard question", metadata={"stress_tests": ["NotEmpty"]})
    easy = EvalCase(input="easy question", metadata={"stress_tests": ["NotEmpty"]})

    def baseline(text: str) -> str:
        return "" if "hard" in text else "a perfectly fine answer"

    kept, reports = gate_hardness([hard, easy], baseline, n_shots=3)
    assert kept == [hard]
    by_case = {id(r.case): r for r in reports}
    assert by_case[id(hard)].failure_rate == 1.0
    assert by_case[id(easy)].failure_rate == 0.0
    assert by_case[id(hard)].in_hardness_band
    assert not by_case[id(easy)].in_hardness_band


# ─── digest_inputs ────────────────────────────────────────────────────────


def test_digest_truncates_to_first_words():
    case = EvalCase(input="one two three four five six seven eight nine ten")
    digest = digest_inputs([case], max_words=8)
    assert digest == "- one two three four five six seven eight …"


def test_digest_short_input_has_no_ellipsis():
    assert digest_inputs([EvalCase(input="short question")]) == "- short question"


def test_digest_spreads_entries_over_all_cases():
    # Was a tail window (lines 90..99); early cases fell out of the prompt
    # and later batches regenerated them (external review 2026-12-13, item 4).
    cases = [EvalCase(input=f"question number {i}") for i in range(100)]
    digest = digest_inputs(cases, max_entries=10)
    lines = digest.splitlines()
    assert lines == [f"- question number {i}" for i in (0, 11, 22, 33, 44, 55, 66, 77, 88, 99)]


def test_digest_spread_at_500_keeps_first_and_newest_and_no_repeats():
    cases = [EvalCase(input=f"q{i}") for i in range(500)]
    lines = digest_inputs(cases, max_entries=60).splitlines()
    assert len(lines) == 60 == len(set(lines))
    assert lines[0] == "- q0" and lines[-1] == "- q499"


def test_digest_max_entries_one_and_zero():
    cases = [EvalCase(input=f"q{i}") for i in range(5)]
    assert digest_inputs(cases, max_entries=1) == "- q4"
    assert digest_inputs(cases, max_entries=0) == ""
    assert digest_inputs([]) == ""


def test_digest_prints_shared_boilerplate_once():
    stem = "Given the user query about billing, respond to:"
    cases = [EvalCase(input=f"{stem} q{i} about refunds") for i in range(10)]
    lines = digest_inputs(cases, max_words=8).splitlines()
    assert lines[0] == f'(every input below starts with "{stem}"; only the rest is shown)'
    assert lines[1:] == [f"- q{i} about refunds" for i in range(10)]


def test_digest_header_is_one_line_on_top_of_max_entries():
    stem = "Given the user query about billing, respond to:"
    cases = [EvalCase(input=f"{stem} q{i}") for i in range(500)]
    lines = digest_inputs(cases).splitlines()
    # 60 inputs (the default max_entries) plus the one shared-prefix header.
    assert len(lines) == 61
    assert sum(1 for line in lines if line.startswith("- ")) == 60


def test_digest_header_caps_a_long_shared_prefix():
    stem = " ".join(f"w{j}" for j in range(400))
    cases = [EvalCase(input=f"{stem} q{i} tail") for i in range(100)]
    lines = digest_inputs(cases).splitlines()
    header = lines[0]
    # 8 prefix words plus the fixed wording around them; the old header
    # repeated all 400 words.
    assert len(header.split()) <= 8 + 20
    assert "same 400 words" in header
    assert '"w0 w1 w2 w3 w4 w5 w6 w7 …"' in header
    assert "w8" not in header
    # Each line still has the full shared prefix stripped.
    assert lines[1] == "- q0 tail"
    assert len(lines) == 61


def test_digest_header_shows_whole_prefix_up_to_max_words():
    stem = "one two three four five six seven eight"
    cases = [EvalCase(input=f"{stem} q{i}") for i in range(3)]
    lines = digest_inputs(cases).splitlines()
    assert lines[0] == (
        '(every input below starts with "one two three four five six seven eight";'
        " only the rest is shown)"
    )


def test_digest_keeps_short_shared_prefix():
    cases = [EvalCase(input="What is the refund window?"),
             EvalCase(input="What is a chargeback?")]
    # Two shared words is below the threshold of three: nothing is stripped.
    assert digest_inputs(cases) == "- What is the refund window?\n- What is a chargeback?"


def test_digest_never_strips_a_whole_input():
    cases = [EvalCase(input="a b c d"), EvalCase(input="a b c d e")]
    lines = digest_inputs(cases).splitlines()
    assert lines[1:] == ["- d", "- d e"]
    assert lines[0].startswith('(every input below starts with "a b c";')


# ─── GenerationReport ─────────────────────────────────────────────────────


def test_generation_report_summary_line_with_hardness():
    report = GenerationReport(
        requested=500, generated=500, accepted=431,
        dropped_malformed=12, dropped_duplicate=38, dropped_hardness=19,
        hardness_skipped=False, hardness_band=(0.5, 1.0),
    )
    assert report.summary_line() == (
        "generated 500, accepted 431 — dropped 38 duplicates, 12 malformed, "
        "19 outside hardness band [0.5, 1.0] or unmeasured"
    )


def test_generation_report_summary_line_when_hardness_skipped():
    report = GenerationReport(
        requested=30, generated=30, accepted=27,
        dropped_malformed=1, dropped_duplicate=2,
    )
    assert report.summary_line() == (
        "generated 30, accepted 27 — dropped 2 duplicates, 1 malformed"
    )
    assert report.hardness_skipped
    assert report.hardness_skip_reason == "no --validate-cases / baseline model"
