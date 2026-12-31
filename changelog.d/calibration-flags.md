### Calibration rows say when the threshold is at the sweep edge or not identified

- `CalibrationEntry` has two read-only properties. `at_grid_edge` is true
  when the threshold is 0.30 or 0.90, the lowest or highest value the sweep
  tried, so the best threshold may lie beyond it; 13 of the 20 rows in the
  v2 table are at an edge. `threshold_identified` is false when the row's
  F1 is 1.0, where a range of thresholds ties and the shipped one is a point
  in that range (6 of the 20 v2 rows), and `None` when the row has no F1.
  Neither is stored in the JSON tables; thresholds and data are unchanged.
- Correction: the module docstring called `dataset_hash` a "dataset content
  hash". Every row in the shipped v1 and v2 tables holds a short label such
  as `halueval-qa-2024-100c`. The docstrings now say so, and say that a row's
  F1 is the in-sample maximum on the data the threshold was chosen on, not
  an accuracy to expect on new data.
  Tests: `tests/test_calibration_flags.py`.
