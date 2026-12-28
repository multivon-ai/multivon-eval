### The well-formed gate accepts a bool, int or finite float label in metadata

- `case_gates.gate_well_formed` accepted `expected_output=False` or `0` but
  rejected the same label stored as `metadata["expected"]` (or another
  expected-behavior key), because the metadata check took only strings.
  `mutate_cases` runs that gate on each parent case, so every mutant of a
  case labelled `{"expected": False}` with no `expected_output` was dropped
  as malformed. A bool, int or finite float in those keys now counts; None,
  blank text, NaN, inf, lists and dicts still do not. Tests:
  `tests/test_case_gates_labels.py`.
