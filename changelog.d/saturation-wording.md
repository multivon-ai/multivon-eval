### The saturation warning counts cases and drops the 5pp claim on large suites

- Correction: the saturation line said "40/40 trials passed" when the
  numbers are cases (`report.passed` and `report.evaluated`); it now says
  "cases".
- Correction: the line always ended with "a real 5pp quality drop would
  look like noise", even when the figure it had just printed was 5pp or
  less. At a 0.95 baseline that happens from 298 cases up (closed form:
  n >= 298.3; the library rounds the figure to 4 places). The clause is now
  printed only while the figure is above 5pp. The figure itself,
  `min_detectable_regression` and the JSON report are unchanged.
  Tests: `tests/test_saturation_wording.py`.
