### Calibration rows flag a threshold at the sweep edge or a perfect in-sample F1

- `CalibrationEntry` has two read-only properties. `at_grid_edge` is true
  when the threshold is 0.30 or 0.90, the lowest or highest value the sweep
  tried, so the best threshold may lie beyond it; 13 of the 20 rows in the
  v2 table are at an edge. `perfect_in_sample_f1` is true when the row's F1
  is 1.0 (6 of the 20 v2 rows): the judge separated the labels completely
  on the calibration data, so any other separating threshold scores the
  same and the data cannot prefer the shipped one. Both are `None` when the
  row has no F1. Both flags being false does not mean the threshold is
  pinned down: the table records no ties or plateaus. Neither is stored in the JSON tables; thresholds and data are
  unchanged.
- Correction: the module docstring called `dataset_hash` a "dataset content
  hash". Every row in the shipped v1 and v2 tables holds a short label such
  as `halueval-qa-2024-100c`. The docstrings now say so, and say that a row's
  F1 is the in-sample maximum on the data the threshold was chosen on, not
  an accuracy to expect on new data.
