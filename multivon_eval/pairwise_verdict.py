"""Read the pairwise judge's verdict from its reply."""
from __future__ import annotations

import re

# The prompt asks for 'A', 'B' or 'Tie' alone on the first line. Allow the
# decoration judges add (quotes, markdown bold, a trailing full stop, the word
# "Response", text after a separator such as "Tie - both equal"), and nothing
# else: the old first-letter rule read "ANSWER: B" as a win for A and "Both
# are fine" as a win for B.
_VERDICT = re.compile(
    r"^[*_'\"`]*(?:RESPONSE\s+)?(A|B|TIE)[*_'\"`]*\s*(?:[.:!),;\-\u2013\u2014].*)?$"
)


def parse_pairwise_verdict(raw: str) -> str:
    """Return "A", "B" or "Tie", or "Error" when the first line is not a verdict."""
    lines = raw.strip().splitlines()
    first = lines[0].strip().upper() if lines else ""
    m = _VERDICT.match(first)
    if not m:
        return "Error"
    return "Tie" if m.group(1) == "TIE" else m.group(1)
