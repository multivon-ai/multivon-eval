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
  If the text after the separator contains an option letter, A or B
  whichever the verdict, the line counts as an error ("A, B are equal",
  "B, A clearly wins", "Tie - A and B are equal"). Letters count in the
  case of the verdict, so the lowercase article in "B - a clearer answer"
  does not; after a lowercase verdict both cases count, so "a, b are
  equal" is an error. The capital article counts as a letter: "B. A
  clearer answer." and "A. A clearer answer." are both errors. A capital
  that starts a word, including one whose next letter is not ASCII
  ("B - Büro ist besser", "A - Ação correta"), is not an option letter. An A or B
  line that mentions a tie ("A - not a tie") is an error. Anything else
  is an error, not a verdict. Replies such as "B is better" that the old
  rule read correctly now count as errors; the prompt asks for the letter
  alone.
