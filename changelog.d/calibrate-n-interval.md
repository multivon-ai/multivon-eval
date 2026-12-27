### `calibrate()` reports n and an interval per evaluator

- Each `CalibrationResult.by_evaluator` row now has `n` (labeled pairs the
  evaluator did not skip) and a 95% Wilson interval on agreement
  (`agreement_low`, `agreement_high`), and `print(result)` shows them:
  `faithfulness: agreement=80.0% (95% CI 49.0%-94.3%, n=10)`. Before, a
  per-evaluator agreement came with no sample size, so 4 of 5 and 80 of 100
  looked the same. Existing keys and values are unchanged. The overall
  figures pool every evaluator's decisions on the same pairs, which are not
  independent, so they still have no interval. For the same reason, a row
  shared by two evaluators with the same name (rows are keyed by name)
  gets no interval: its `n` counts every decision and a new `pairs` key
  gives the labeled pairs, printed as `n=4 decisions on 2 pairs, no
  interval`. Precision, recall and F1
  are unchanged and still read 0.0 when undefined.
  Tests: `tests/test_calibrate_intervals.py`.
