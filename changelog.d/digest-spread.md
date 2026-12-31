### generate_seed_cases: the duplicate-steering digest spans all accepted cases

- `case_gates.digest_inputs`, which lists already-accepted inputs in each
  later batch prompt, showed only the newest 60 cases. At 500 cases, a
  later batch never saw the first batches and could regenerate them, which
  the duplicate gate then dropped. The 60 lines are now spread evenly over
  all accepted cases, first and newest included.
- When every listed input starts with the same three or more words, the
  digest prints that prefix once and each line shows the words after it,
  so shared boilerplate no longer turns every line into the same 8 words.
  The header shows at most 8 words of the prefix and says how many words
  it has, so a long shared context does not enter every batch prompt.
- `max_entries=0` now gives an empty digest; it used to list every case.
  Tests: `tests/test_case_gates.py`.
