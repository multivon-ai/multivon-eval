### Below 4 cases, the small-suite warnings print no detectable change

- Correction: with 1 to 3 cases, the power warning printed a minimum
  detectable change from a normal approximation ("~100pp" at n = 3), and a
  saturated 3-case suite added "~50pp". Neither figure was meaningful. For
  two runs of n cases, the most extreme outcome (n/n passing against 0/n)
  has two-sided Fisher exact p = 2 / C(2n, n): 1.0 at n = 1, 0.33 at n = 2,
  0.10 at n = 3 and 0.029 at n = 4. Below 4 cases no change of any size is
  significant at 0.05 by Fisher's exact test. Both lines now say "too few
  cases for Fisher's exact test to detect any change" or "no regression is
  detectable by Fisher's exact test" there and quote that p-value. From 4
  cases up the output is unchanged. `min_detectable_effect`,
  `min_detectable_regression` and the JSON report are unchanged.
  Tests: `tests/test_power_tiny_n.py` (reference values from a brute-force
  Fisher test over every outcome).
- The threshold treats the two runs as independent, like the figure it
  replaces. `multivon-eval compare` pairs two runs over the same cases and
  uses exact McNemar, whose best case is p = 2 / 2^n: it first goes below
  0.05 at 6 cases, so at 4 and 5 cases `compare` cannot report a
  significant change even though the power warning prints a figure.
