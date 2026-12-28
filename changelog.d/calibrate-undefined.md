### calibrate(): an undefined agreement, precision, recall or F1 is None, not 0.0

- `EvalSuite.calibrate()` reported 0.0 for a rate whose denominator was
  zero: precision when the judge passed no pair, recall when no judged
  pair was labeled pass (pairs an evaluator skipped are not judged), F1
  when both were undefined, and agreement when no
  decisions were recorded (an empty list of pairs, or every evaluator
  skipped every pair). 0.0 reads as "always wrong" when there was nothing
  to measure. These are now `None` in `CalibrationResult` and in each
  `by_evaluator` row, and `print(result)` shows `undefined` with the reason.
  F1 is computed as 2tp / (2tp + fp + fn); where precision and recall are
  both defined this equals their harmonic mean, as before. Code that does
  arithmetic, comparisons or `:.1%` formatting on these fields should
  check for `None`. Tests:
  `tests/test_calibrate_undefined.py`.
