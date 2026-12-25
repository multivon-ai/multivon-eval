"""parse_pairwise_verdict must not favour A over B (E29).

The rejected #31 read "B. A clearer answer." as an error (the article "A"
looked like option A) but "A. A clearer answer." as a win for A, so judge
explanations that start with the article dropped B wins only. The next
attempt guessed the article from a word list and gave B wins for "B, A
clearly wins". The rule now: any option letter after the separator makes
the line an error, whatever the verdict. Each test builds the same line
with the options swapped and requires the swapped verdict.
"""
from __future__ import annotations

import pytest

from multivon_eval.pairwise_verdict import parse_pairwise_verdict as parse

SEPARATORS = [". ", " - ", ": ", ", ", " \u2014 ", "; ", "-"]

# Tails with no option letter in the verdict's case.
PROSE_TAILS = [
    "a clearer answer",
    "it cites the policy.",
    "Clearer and better grounded.",
    "",
]

# Tails with a capital article "A": an error for both verdicts.
ARTICLE_TAILS = [
    "A clearer answer.",
    "A more complete reply, with sources.",
    "Clearer. A better structure too.",
    "A *much* clearer answer.",
    "A JSON example helps.",
    "A 3-step plan.",
    "A made-up citation is avoided.",
]

# Tails naming option {o}. The verbs are deliberately ones no word list
# would hold, plus contractions and adverbs.
OPTION_TAILS = [
    "{o} clearly wins",
    "{o} would fail",
    "{o} doesn't answer",
    "{o} hallucinates the date.",
    "{o} is better",
    "but {o} is close",
    "{o}: strong",
    "weak; {o} strong",
    "not {o}",
    "though {o} clearly wins",
    "{o} omits X, {s} omits Y",
    "both {o} and {s} are fine",
]

SWAP = {"A": "B", "B": "A", "Tie": "Tie", "Error": "Error"}


@pytest.mark.parametrize("sep", SEPARATORS)
@pytest.mark.parametrize("tail", PROSE_TAILS)
def test_prose_tail_gives_the_same_reading_for_both_options(sep, tail):
    a, b = parse(f"A{sep}{tail}"), parse(f"B{sep}{tail}")
    assert (a, b) == ("A", "B"), (sep, tail, a, b)


@pytest.mark.parametrize("sep", SEPARATORS)
@pytest.mark.parametrize("tail", ARTICLE_TAILS)
def test_capital_article_is_an_error_for_both_options(sep, tail):
    a, b = parse(f"A{sep}{tail}"), parse(f"B{sep}{tail}")
    assert (a, b) == ("Error", "Error"), (sep, tail, a, b)


@pytest.mark.parametrize("sep", SEPARATORS)
@pytest.mark.parametrize("tail", OPTION_TAILS)
@pytest.mark.parametrize("verdict", ["A", "B"])
def test_option_letter_in_tail_is_an_error_for_both_verdicts(sep, tail, verdict):
    for o, s in (("A", "B"), ("B", "A")):
        line = verdict + sep + tail.format(o=o, s=s)
        assert parse(line) == "Error", line


@pytest.mark.parametrize("sep", SEPARATORS)
@pytest.mark.parametrize("tail", OPTION_TAILS)
def test_tie_with_an_option_letter_is_an_error_either_way(sep, tail):
    for o, s in (("A", "B"), ("B", "A")):
        line = "Tie" + sep + tail.format(o=o, s=s)
        assert parse(line) == "Error", line


@pytest.mark.parametrize("sep", SEPARATORS)
@pytest.mark.parametrize("tail", OPTION_TAILS + PROSE_TAILS)
def test_lowercase_lines_are_symmetric_and_never_a_win_against_the_tail(sep, tail):
    for o, s in (("a", "b"), ("b", "a")):
        t = tail.format(o=o, s=s)
        ra, rb = parse("a" + sep + t), parse("b" + sep + t)
        assert rb == SWAP[ra], (sep, t, ra, rb)


@pytest.mark.parametrize("sep", SEPARATORS)
@pytest.mark.parametrize("tail", OPTION_TAILS)
def test_lowercase_option_tails_are_errors_for_both_verdicts(sep, tail):
    for o, s in (("a", "b"), ("b", "a")):
        t = tail.format(o=o, s=s)
        assert (parse("a" + sep + t), parse("b" + sep + t)) == ("Error", "Error"), (sep, t)


@pytest.mark.parametrize("line", [
    "a, b are equal", "a: weak; b: strong", "a) flawed, b) correct",
    "a - but b is close", "a-b", "b, a clearly wins", "b - a would fail",
    "tie, a clearly wins", "tie - b doesn't work",
])
def test_lowercase_comparisons_are_errors(line):
    assert parse(line) == "Error"


@pytest.mark.parametrize("line,expected", [
    ("B - a clearer answer", "B"),   # lowercase article after a capital verdict
    ("A - a clearer answer", "A"),
    ("Tie - a fair split", "Tie"),
    ("Tie - both equal", "Tie"),
    ("B, A clearly wins", "Error"),
    ("Tie, A clearly wins", "Error"),
    ("B. A clearer answer.", "Error"),
    ("A. A clearer answer.", "Error"),
    ("B - a tie on tone", "Error"),
])
def test_reviewer_examples(line, expected):
    assert parse(line) == expected


# A capital at the start of a word whose next letter is not ASCII is a word,
# not an option letter: judges that explain in German, Spanish, Portuguese or
# French must not lose valid verdicts.
@pytest.mark.parametrize("line,expected", [
    ("A - Büro ist besser", "A"),
    ("B - Büro ist besser", "B"),
    ("B - Básico y claro", "B"),
    ("A - Básico y claro", "A"),
    ("A - Ação correta", "A"),
    ("B - Ação correta", "B"),
    ("b - España", "B"),
    ("a - España", "A"),
    ("B - Klar besser", "B"),
    ("A - Klar besser", "A"),
    ("É - A", "Error"),
    ("A - était B", "Error"),
    ("B - était A", "Error"),
])
def test_non_ascii_words_are_not_option_letters(line, expected):
    assert parse(line) == expected
