### Exact (Clopper-Pearson) interval with one-sided bounds

- Added `clopper_pearson_interval(pass_count, n, confidence=0.95,
  alternative="two-sided")`. `alternative="upper"` gives a one-sided upper
  bound, the figure to report for a leak or attack success rate: 0 hits in
  100 gives an upper bound of 0.0295 at 95%, where the two-sided interval
  gives 0.0362. Coverage is at least the nominal level for every true rate.
  Checked against closed forms at 0 and n hits, the binomial tail equations,
  exact coverage by enumeration, and SciPy 1.15.3 `binomtest` in
  `tests/test_exact_interval.py`. Uses the existing `beta_quantile`
  module; no new dependency.
- The interval assumes the n cases are independent trials with one common
  rate. Cases built from the same attack template or prompt are correlated,
  and then this interval is too narrow even though it is called exact.
  Bounds that account for template clustering come in a later change.
- Counts must be integers: a rate such as 0.05, or a bool, raises
  `TypeError`. A confidence so close to 0 that `1 - confidence` rounds to
  1.0 raises `ValueError`. Confidence levels next to 1 (such as
  `1 - 2**-53`) return the correct upper bound instead of 1.0.
