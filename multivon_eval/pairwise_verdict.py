"""Read the pairwise judge's verdict from its reply."""
from __future__ import annotations

import re

# The prompt asks for 'A', 'B' or 'Tie' alone on the first line. Allow the
# decoration judges add (quotes, markdown bold, a trailing full stop, the word
# "Response", text after a separator such as "Tie - both equal"), and nothing
# else: the old first-letter rule read "ANSWER: B" as a win for A and "Both
# are fine" as a win for B.
_DECOR = r"[*_'\"`]*"
_VERDICT = re.compile(
    rf"^{_DECOR}(?:RESPONSE\s+{_DECOR})?(A|B|TIE){_DECOR}\s*"
    r"(?:[.:!),;\-\u2013\u2014](?P<tail>.*))?$",
    re.IGNORECASE,
)
# Text after the separator that contains a standalone option letter ("A, B
# are equal", "A: weak; B: strong", "A-B", "B, A clearly wins") makes the
# line an error, whichever letter it is, so A and B are treated the same by
# construction. Letters are matched in the case the judge used for its
# verdict, so the lowercase article in "B - a clearer answer" does not count;
# after a lowercase verdict both cases count. The price: "B. A clearer
# answer." is an error, and so is "A. A clearer answer."; the prompt asks
# for the letter alone. "Letter" means any Unicode letter, so the A in
# "Ação" or the B in "Büro" is part of a word. An earlier rule that
# guessed the article from the next word gave wrong winners for any verb
# missing from its word list.
_UPPER = re.compile(r"(?<![^\W\d_])[AB](?![^\W\d_])")
_ANY_CASE = re.compile(r"(?<![^\W\d_])[ABab](?![^\W\d_])")
_TIE = re.compile(r"\btie\b", re.IGNORECASE)


def _has_option_letter(tail: str, verdict_token: str) -> bool:
    pattern = _UPPER if verdict_token[0].isupper() else _ANY_CASE
    return pattern.search(tail) is not None


def parse_pairwise_verdict(raw: str) -> str:
    """Return "A", "B" or "Tie", or "Error" when the first line is not a verdict.

    A line whose text after the separator contains an option letter (A or
    B, in the case of the verdict token; both cases after a lowercase
    verdict) is an error, for every verdict. An A or B verdict whose text
    mentions a tie is an error too.
    """
    lines = raw.strip().splitlines()
    original = lines[0].strip() if lines else ""
    # Match the judge's own text: upper-casing first shifts offsets when a
    # character expands ("ß" -> "SS") and leaves the tail upper-cased.
    m = _VERDICT.match(original)
    if not m:
        return "Error"
    token = m.group(1)
    tail = m.group("tail") or ""
    if _has_option_letter(tail, token):
        return "Error"
    verdict = token.upper()
    if verdict == "TIE":
        return "Tie"
    if _TIE.search(tail):
        return "Error"
    return verdict
