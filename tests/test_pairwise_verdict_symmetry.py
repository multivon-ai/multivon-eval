"""parse_pairwise_verdict must not favour A over B (E29).

The rejected #31 read "B. A clearer answer." as an error (the article "A"
looked like option A) but "A. A clearer answer." as a win for A, so judge
explanations that start with the article dropped B wins only. Each test
here builds the same line with the options swapped and requires the
swapped verdict, so a rule that treats the letters differently fails.
"""
from __future__ import annotations

import pytest

from multivon_eval.pairwise_verdict import parse_pairwise_verdict as parse

SEPARATORS = [". ", " - ", ": ", ", ", " \u2014 ", "; "]

# Tails with no option name. Some start a sentence with the article "A".
PROSE_TAILS = [
    "A clearer answer.",
    "A more complete reply, with sources.",
    "Clearer. A better structure too.",
    "a clearer answer",
    "it cites the policy.",
    "Better grounded! A tighter summary as well.",
    "",
]

# Tails that name the other option {o}: a comparison, never a verdict.
COMPARISON_TAILS = [
    "{o} is better",
    "{o} is close",
    "but {o} is close",
    "{o} wins on tone",
    "{o}: strong",
    "weak; {o} strong",
    "{o} has more detail",
    "not {o}",
    "though {o} clearly wins",
]

SWAP = {"A": "B", "B": "A", "Tie": "Tie", "Error": "Error"}


@pytest.mark.parametrize("sep", SEPARATORS)
@pytest.mark.parametrize("tail", PROSE_TAILS)
def test_prose_tail_gives_the_same_reading_for_both_options(sep, tail):
    a, b = parse(f"A{sep}{tail}"), parse(f"B{sep}{tail}")
    assert (a, b) == ("A", "B"), (sep, tail, a, b)


@pytest.mark.parametrize("sep", SEPARATORS)
@pytest.mark.parametrize("tail", COMPARISON_TAILS)
def test_comparison_tail_is_an_error_for_both_options(sep, tail):
    a = parse("A" + sep + tail.format(o="B"))
    b = parse("B" + sep + tail.format(o="A"))
    assert (a, b) == ("Error", "Error"), (sep, tail, a, b)


@pytest.mark.parametrize("tail", COMPARISON_TAILS)
def test_tie_naming_one_option_is_an_error_either_way(tail):
    assert parse("Tie, " + tail.format(o="A")) == "Error"
    assert parse("Tie, " + tail.format(o="B")) == "Error"


@pytest.mark.parametrize("line", [
    "A. A clearer answer.", "B. A clearer answer.",
    "A - A tighter summary", "B - A tighter summary",
    "Tie - A fair split", "B, but A is close", "A, but B is close",
    "A - B is close", "B - A is close", "B. A is better", "A. B is better",
    "Tie, though A is better", "Tie, though B is better",
])
def test_swapping_every_option_letter_swaps_the_verdict(line):
    # Swap option letters only; the article "A" before a lowercase noun
    # phrase at a sentence start stays as written.
    article = {"A clearer", "A tighter", "A fair"}
    out, i = [], 0
    while i < len(line):
        if any(line.startswith(p, i) for p in article):
            out.append("A")
        elif line[i] in "AB" and (i == 0 or not line[i - 1].isalpha()) and \
                (i + 1 == len(line) or not line[i + 1].isalpha()):
            out.append("B" if line[i] == "A" else "A")
        else:
            out.append(line[i])
        i += 1
    swapped = "".join(out)
    assert parse(swapped) == SWAP[parse(line)], (line, swapped)


@pytest.mark.parametrize("line,expected", [
    ("B. A clearer answer.", "B"),
    ("B - A more careful reply", "B"),
    ("B. Shorter. A clearer structure.", "B"),
    ("B - A is close", "Error"),       # "A is": option A, not the article
    ("B, A has more detail", "Error"),
    ("Tie, though A clearly wins", "Error"),  # mid-sentence capital A is the option
    ("Tie - A fair split", "Tie"),
    ("B - A or B, hard to say", "Error"),  # conjunction: A is a name
])
def test_article_rule(line, expected):
    assert parse(line) == expected
