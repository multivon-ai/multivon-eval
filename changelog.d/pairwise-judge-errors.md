### `run_pairwise` no longer counts judge failures as ties

- When the pairwise judge raised (rate limit, timeout, missing key) the case
  was recorded as a tie, so failures disappeared into the tie count. They are
  now recorded with `winner="Error"`, counted by the new
  `PairwiseReport.errors`, and left out of wins and ties. `str(report)` adds
  a "Judge errors: k of n" line when there are any. The sign test already
  ignored ties, so its p-value is unchanged by this part.
- When every judge call fails, `run_pairwise` now emits a `RuntimeWarning`
  with the first error, so a `verbose=False` caller does not read the empty
  report as "no difference".
- The judge's reply was read by its first letter, so "ANSWER: B" counted as a
  win for A and "Both are fine" as a win for B. The first line must now be A,
  B or Tie, optionally with quotes or markdown bold, the word "Response"
  ("Response 'B'"), or a separator before more text ("Tie - both equal").
  If the text after the separator names the other option ("A, B are
  equal", "A: weak; B: strong"), the line is a comparison and counts as an
  error. Anything else is an error, not a verdict. Replies such as "B is
  better" that the old rule read correctly now count as errors; the prompt
  asks for the letter alone.
- A capital "A" that starts the text after the separator, or a sentence in
  it, and is followed by a lowercase word is read as the article, so
  "B. A clearer answer." is a win for B, the same reading "A. A clearer
  answer." gets for A. When the next word is a verb or a conjunction
  ("B - A is close", "A and B"), "A" is the option and the line is a
  comparison.
