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
# Text after the separator that names another option ("A, B are equal",
# "A: weak; B: strong", "A-B") makes the line a comparison, not a verdict.
# Letters are matched in the judge's own case so the article "a" in
# "B - a clearer answer" does not count.
_OPTION = {opt: re.compile(rf"(?<![A-Za-z]){opt}(?![A-Za-z])") for opt in ("A", "B")}
# A capital "A" that starts the tail or a sentence and is followed by a
# lowercase word is the article ("B. A clearer answer."), unless that word is
# a verb or conjunction that makes "A" a name ("B - A is close", "A and
# B"). Without this rule a B verdict explained with the article read as an
# error while the same line with an A verdict counted, so decided pairs
# leaned towards A.
_SENTENCE_START = re.compile(r"^[\s*_'\"`]*$|[.!?][\s*_'\"`]*$")
_ARTICLE_NEXT = re.compile(r"\s+([a-z]+)")
_NAME_NEXT = frozenset(
    "is was are were has had have does did wins won beats beat seems looks "
    "gives gave provides provided answers answered gets got makes made "
    "fails failed lacks lacked misses missed and or nor vs versus".split()
)


def _is_article(tail: str, start: int) -> bool:
    nxt = _ARTICLE_NEXT.match(tail, start + 1)
    if not nxt or nxt.group(1) in _NAME_NEXT:
        return False
    return _SENTENCE_START.search(tail[:start]) is not None


def _names(tail: str, option: str) -> bool:
    if option == "TIE":
        return re.search(r"\btie\b", tail, re.IGNORECASE) is not None
    return any(
        not (option == "A" and _is_article(tail, m.start()))
        for m in _OPTION[option].finditer(tail)
    )


def parse_pairwise_verdict(raw: str) -> str:
    """Return "A", "B" or "Tie", or "Error" when the first line is not a verdict.

    A line whose text after the separator names a different option is an
    error. For "Tie", naming only one of A or B ("Tie, though A is better")
    is an error; naming both or neither is a tie.
    """
    lines = raw.strip().splitlines()
    original = lines[0].strip() if lines else ""
    # Match the judge's own text: upper-casing first shifts offsets when a
    # character expands ("ß" -> "SS") and leaves the tail upper-cased.
    m = _VERDICT.match(original)
    if not m:
        return "Error"
    verdict = m.group(1).upper()
    tail = m.group("tail") or ""
    if verdict == "TIE":
        if _names(tail, "A") != _names(tail, "B"):
            return "Error"
        return "Tie"
    other = "B" if verdict == "A" else "A"
    if _names(tail, other) or _names(tail, "TIE"):
        return "Error"
    return verdict
