### One rule for expected behaviour

- `case_gates.gate_well_formed` accepted `expected_output=NaN` or `inf`,
  because `str(nan)` is "nan". It no longer does; a NaN or inf
  `expected_output` with a label in metadata still passes on the metadata.
- `assess_input`'s `well_formed_rate` kept its own copy of the
  expected-behaviour check that counted only string labels, so a case with
  `expected_output=False` or `metadata={"expected": 0}` was well-formed for
  the gate and malformed for the rate. Both now call
  `case_gates.has_expected_behavior`, and the rate counts bool, int and
  finite float labels too. The input checks still differ: the gate wants a
  non-blank `str` input, `well_formed_rate` stringifies it, so `input=123`
  is malformed for the gate and well-formed for the rate. Tests:
  `tests/test_well_formed_rule.py`.
