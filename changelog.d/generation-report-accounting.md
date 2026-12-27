### Generation summaries say when a run produced a different number of cases than requested

- `GenerationReport.summary_line()`, which the CLI prints after generating,
  mutating or exporting cases and in the bootstrap seed-case step, and which
  `discover` writes into its report, now starts with `requested N` when the run
  generated a different number of cases than it asked for, for example
  when the judge returned fewer items or a batch failed to parse. Before,
  asking for 50 and getting 40 printed only `generated 40`.
- New `GenerationReport.unaccounted`: `generated` minus accepted and every
  dropped bucket. It is 0 when the documented invariant holds, which every
  generator in this release keeps. If it is not 0, the summary ends with
  `; N not accounted for` (cases in no bucket) or
  `; N counted in more than one bucket` (a negative gap) instead of hiding it.
  Tests: `tests/test_generation_report_accounting.py`.
