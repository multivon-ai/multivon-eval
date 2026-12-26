### Generation summaries say when a run fell short of the request

- `GenerationReport.summary_line()`, which the CLI prints after generating,
  mutating or exporting cases and in the bootstrap seed-case step, and which
  `discover` writes into its report, now starts with `requested N` when the run
  generated a different number of cases than it asked for, for example
  when the judge returned fewer items or a batch failed to parse. Before,
  asking for 50 and getting 40 printed only `generated 40`.
- New `GenerationReport.unaccounted`: generated cases that land in no
  bucket. It is 0 when the documented invariant holds (generated = accepted
  plus every dropped bucket), which every generator in this release keeps.
  If it is not 0, the summary ends with `N not accounted for` instead of
  hiding the gap.
  Tests: `tests/test_generation_report_accounting.py`.
