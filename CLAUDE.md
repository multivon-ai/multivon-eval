# multivon-eval — Claude Code instructions

Apache-2.0 Python eval framework. The package is `multivon_eval/` at the repo
root; tests live in `tests/`; docs guides in `docs/`; benchmark evidence in
`benchmarks/`. There is exactly one package — anything else at root claiming
to be one is local clutter, not code.

## Running tests

Never run bare `pytest` — the working tree accumulates untracked local test
files that must not be collected. Run tracked tests only:

```bash
python3 -m pytest $(git ls-files 'tests/test_*.py') -q -p no:cacheprovider
```

CI equivalent: `python3 -m pytest tests/ --ignore=tests/test_integrations_live.py`
(the live file needs real API keys; skip it locally too).

## Rules

- Python 3.10 is the floor. The dev machine runs 3.14 — before release, check
  any new syntax against 3.10/3.11 (PEP 701 f-strings have bitten us before).
- Keep files under 500 lines.
- Comments only for non-obvious WHY, never restating the code.
- Honesty rules apply to code, docs, and commit messages alike: no
  unverifiable claims; prefer an honest `UNKNOWN` over a confident wrong
  answer.
- Every reported measurement carries its n and a confidence interval. A
  measurement is an aggregate estimate (a rate, mean, percentile or
  difference between runs) over evaluation cases or repeated trials. A single
  case's score is an observation and a plain count is the n; neither needs an
  interval. A proportion over independent cases, such as a pass rate, has a
  Wilson interval even at n = 1. Trials of the same case are correlated, so
  resample cases, not trials (the cluster bootstrap in `passk.py`). If no
  interval can be computed (for example the mean of a continuous score from
  one case), report the value, its n, and the interval as `UNKNOWN`. At
  n = 0, report n = 0 and no estimate.
- Commit identity: `Multivon <hello@multivon.ai>`. No `Co-Authored-By`
  trailers.
- For a behavior change, add a fragment `changelog.d/<topic>.md` (see
  `changelog.d/README.md`). Do not edit CHANGELOG.md; the release PR folds
  the fragments in.
