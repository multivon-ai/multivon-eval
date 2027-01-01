# Changelog

All notable changes to `multivon-eval`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html) as of 0.7.0.

## [Unreleased]

## [0.22.0] — 2027-01-02

### `calibrate()` reports n and an interval per evaluator

- Each `CalibrationResult.by_evaluator` row now has `n` (labeled pairs the
  evaluator did not skip) and a 95% Wilson interval on agreement
  (`agreement_low`, `agreement_high`), and `print(result)` shows them:
  `faithfulness: agreement=80.0% (95% CI 49.0%-94.3%, n=10)`. Before, a
  per-evaluator agreement came with no sample size, so 4 of 5 and 80 of 100
  looked the same. Existing keys are kept. The overall
  figures pool every evaluator's decisions on the same pairs, which are not
  independent, so they still have no interval. For the same reason, a row
  shared by two evaluators with the same name (rows are keyed by name)
  gets no interval: its `n` counts every decision and a new `pairs` key
  gives the labeled pairs, printed as `n=4 decisions on 2 pairs, no
  interval`. An undefined agreement, precision, recall or F1 is now
  `None`; see the next entry. Tests: `tests/test_calibrate_intervals.py`.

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

### Cost estimates for Claude Opus 5.5, Sonnet 5.5 and Fable 5.2

- The basic-text price catalog had no Claude 5.x entries, so `report.costs`
  and pdfhell's usage block showed an unknown cost for judges and models on
  them. Added `claude-opus-5-5` ($4 / $20 per million input / output
  tokens), `claude-sonnet-5-5` ($2 / $10) and `claude-fable-5-2` ($8 / $40),
  read from Anthropic's pricing page on 2026-12-26. Like the other catalog
  rows, these are base rates for uncached text, with no batch, cache or
  regional pricing.
- `claude-haiku-5-5` stays unpriced: its rate depends on whether the prompt
  is up to or over 100,000 tokens, and one flat rate would be wrong for one
  of the two. Use `register_pricing` for it.

### Cost estimates for Claude Opus 5.6 and Sonnet 5.6

- Added `claude-opus-5-6` ($4 / $20 per million input / output tokens) and
  `claude-sonnet-5-6` ($2 / $10) to the basic-text price catalog, so
  `report.costs` and pdfhell's usage block no longer show an unknown cost for
  the current Opus and Sonnet. Id and price come from the "Latest models"
  table of Anthropic's models overview page, read on 2027-01-01. Base rates
  for uncached text only, like the other rows.
- The `multivon_eval.vision` module docstring listed Claude 3 and 4 models
  as the supported set. It now states the rule the code applies: known
  text-only names are refused, every other model name is sent to the
  provider.

### generate_seed_cases: the duplicate-steering digest spans all accepted cases

- `case_gates.digest_inputs`, which lists already-accepted inputs in each
  later batch prompt, showed only the newest 60 cases. At 500 cases, a
  later batch never saw the first batches and could regenerate them, which
  the duplicate gate then dropped. The 60 lines are now spread evenly over
  all accepted cases, first and newest included.
- When every listed input starts with the same three or more words, the
  digest prints that prefix once and each line shows the words after it,
  so shared boilerplate no longer turns every line into the same 8 words.
  The header shows at most 8 words of the prefix and says how many words
  it has, so a long shared context does not enter every batch prompt.
- `max_entries=0` now gives an empty digest; it used to list every case.
  Tests: `tests/test_case_gates.py`.

### The well-formed gate accepts a bool, int or finite float label in metadata

- `case_gates.gate_well_formed` accepted `expected_output=False` or `0` but
  rejected the same label stored as `metadata["expected"]` (or another
  expected-behavior key), because the metadata check took only strings.
  `mutate_cases` runs that gate on each parent case, so every mutant of a
  case labelled `{"expected": False}` with no `expected_output` was dropped
  as malformed. A bool, int or finite float in those keys now counts; None,
  blank text, NaN, inf, lists and dicts still do not. Tests:
  `tests/test_case_gates_labels.py`.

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
  `; bucket counts exceed generated by N` (the buckets add up to more than
  `generated`, for example when a case is counted twice) instead of hiding it.
  Tests: `tests/test_generation_report_accounting.py`.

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

### ToolCallAccuracy says "called out of order" instead of "missing"

- With `require_order=True`, an expected tool that the agent called, but in
  the wrong order, was listed under `Missing tools`. For calls
  `[lookup_order, refund_order]` against expected
  `[refund_order, lookup_order]` the reason said
  `Missing tools: ['lookup_order']`. It now says
  `Called out of order: ['lookup_order']`, and `Missing tools` lists only
  expected tools with no unused call in the trace (repeated tools are counted
  per occurrence). Scores are unchanged.
  Tests: `tests/test_tool_call_order_reason.py`.

## [0.21.0] — 2026-12-27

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

### Anthropic judges failed on the current `anthropic` SDK

- Correction: since the `anthropic` SDK 2.0.0 (2026-10-21), every Anthropic
  judge call failed with `400 temperature: Extra inputs are not permitted`, on
  every Claude model, old and new: SDK 2.x sends API version 2026-10-21, which
  rejects `temperature` everywhere, and Claude 4.7 and later models accept only
  the default on any version. `multivon-eval` requires `anthropic>=0.40.0`, so a
  fresh install got SDK 2.x and an LLM judge that could not run. Anthropic judges
  (text and vision) now send no sampling parameters and sample with the provider
  default, so a case can get a different verdict on another run; the judge docs
  say how to measure that. Found by the 2026-12-20 pdfhell model-refresh pilot:
  every `claude-sonnet-5-5` call errored, and pdfhell reported an API error rate
  of 1.0 rather than a score.
- Anthropic replies are read from their `text` blocks. The old code read
  `content[0].text`, which raised when a model thought before answering, so such
  calls failed as judge errors. A judge reply with no text (cut off by
  `max_tokens`, a refusal, or any other stop reason) is now a judge error that
  names the stop reason, not an empty verdict, in the text and vision judges, case
  generation and `discover`.
- The Anthropic model adapter, case generation and `discover` send `temperature`
  only where the API still accepts it (an older model on SDK 0.x or 1.x; on 1.x it
  travels in `extra_body`, because 1.x has no keyword for it), and never when the
  SDK version cannot be read. They and `doctor` read replies from their text
  blocks; `doctor` sends no `temperature` and now allows 64 tokens.

### Case generation honours an explicit judge temperature of 0

- `generate_adversarial_cases` sampled at 0.7 even when the judge was
  configured with `temperature=0.0`: the Anthropic path used
  `temperature or 0.7`, and the OpenAI chat path always sent 0.7. It now
  sends the temperature set on the `judge` argument, or else on the global
  judge from `configure(...)`, including 0.0. It falls back to 0.7, as
  before, only when neither sets one. Models that accept no temperature
  (OpenAI reasoning models, Claude models that reject it) still get none.
  Google, ollama and litellm generation calls are unchanged.
  Tests: `tests/test_generation_temperature.py`.

### Bedrock model ids get the same temperature rule as first-party ids

- On the `anthropic` SDK 0.x and 1.x, the check that keeps `temperature` off
  Claude 4.7 and later models read only first-party ids such as
  `claude-sonnet-5-5`. A Bedrock id (`anthropic.claude-opus-4-7`,
  `us.anthropic.claude-sonnet-5-5`, or an inference-profile ARN ending in
  one) did not match, so `AnthropicAdapter`, case generation and `discover`
  sent `temperature` for those models and got a 400. (Anthropic judges send
  no sampling parameters on any SDK, so they were not affected.) The
  `anthropic.` prefix, a cross-region group before it (`us.`, `global.`)
  and an ARN up to its last `/` are now removed before the check. Older
  models on Bedrock (`anthropic.claude-sonnet-4-5-20250929-v1:0`) still get
  `temperature` on SDK 0.x and 1.x. SDK 2.x sends it for no model, as
  before. Tests: `tests/test_anthropic_model_prefixes.py`.

### Case generation and `discover` use the judge's `base_url`

- With a judge set as `JudgeConfig(provider="openai", base_url=...)`, the
  way a local Ollama, LM Studio or vLLM judge is configured (and what the
  `init` templates set up for Ollama), judging went to that server but
  `generate_adversarial_cases` and `discover` built a plain `openai.OpenAI()`
  and sent their calls to api.openai.com. They now use the judge's
  `base_url`, and the same placeholder key judging uses when
  `OPENAI_API_KEY` is not set. They keep the SDK's own timeout rather than
  the judge's 30 s, because a generation reply can run to 4000 tokens.
  Without a `base_url` the client is built as before.
  Tests: `tests/test_openai_base_url_generation.py`.

### Small-suite warnings name their baseline and print points, not percent

- A saturated suite of 3 to 82 cases prints the power warning and the
  saturation warning with two different minimum detectable changes for the
  same n (the README quickstart at n = 3: "~100%", then "~50%"), and
  neither said why. The power warning computes at a baseline pass rate of
  0.70; the saturation warning at the observed rate capped at 0.95. Each
  line now names its baseline: "(assuming a 70% baseline pass rate)" and
  "(from the observed pass rate, capped at 95%)".
- Changed: both figures are now printed in percentage points ("~100pp",
  "~50pp") instead of "%". The figure is an absolute difference of pass
  rates, the same unit as the "10pp shift" and "5pp quality drop" in the
  same lines; "~50%" could be read as a relative drop. The values,
  `min_detectable_effect`, `min_detectable_regression` and the JSON report
  are unchanged.

### `bayesian_interval` above n = 100 uses exact Beta quantiles

- Correction: for n > 100, `bayesian_interval` used a normal approximation
  to the Beta(k + 1, n - k + 1) posterior. Near 0 and 1 that interval was
  too narrow and was cut off at the bound: 0 passes out of 101 gave
  (0.0, 0.0286) where the exact 95% interval is (0.0002, 0.0355), and
  101 of 101 gave (0.9714, 1.0) instead of (0.9645, 0.9998). It now computes
  the exact quantiles with a continued-fraction incomplete beta function and
  bisection (new `multivon_eval/beta_quantile.py`, no new dependency). For
  pass rates between 10% and 90% and n from 101 to 1000, bounds move by up to
  0.0077 (10 of 101: (0.0474, 0.1662) became (0.0551, 0.1729)); at 50 of 101
  the lower bound moves from 0.3991 to 0.3993. The n <= 100 path (seeded
  Monte Carlo) is unchanged.
  Checked against closed forms at 0 and n passes and against SciPy 1.17.1 in
  `tests/test_stats_invariants.py`.

### Pairwise reports named a winner without significant evidence

- Correction: `PairwiseReport` (returned by `suite.run_pairwise()`) printed
  the model with more wins as the verdict even when the sign test was not
  significant. 3 wins to 1 printed "Verdict: A (p=0.617, not significant)".
  The verdict is now "No significant difference" unless p < 0.05.
- `PairwiseReport.p_value()` now uses the exact two-sided sign test for up to
  100 decided pairs (3 to 1 gives 0.625, not 0.617) and the same
  continuity-corrected approximation as `mcnemar_test` above that.
- `PairwiseReport.p_value()` returns `None` when no pair was decided (all
  ties, or no cases) instead of 1.0, matching `ReportDiff.mcnemar_p`. Code
  that compares the result with a number must handle `None`.

### `bootstrap_interval` docstring no longer recommends it for small n

- Correction: the docstring said the bootstrap interval is "preferred over
  Wilson for continuous scores or when N < 30". The percentile bootstrap is
  too narrow with few cases: when every score is the same it returns a
  zero-width interval, so five passing 0/1 scores give (1.0, 1.0) where
  `wilson_interval(5, 5)` gives about (0.57, 1.0). With a true pass rate of
  0.9 that happens in 59% of runs at n = 5 and 35% at n = 10. The docstring
  now says to use it for continuous scores with a few dozen cases or more,
  and `wilson_interval` for pass/fail scores. The function is unchanged.

### Wilson interval bounds at 0 and n passes are exact

- For some n, `wilson_interval(0, n)` returned a lower bound slightly above
  0 (2.8e-17 for n = 5), and `wilson_interval(n, n)` an upper bound of
  0.9999999999999999, so the interval did not contain the observed rate. The
  closed form gives exactly 0 and 1; floating point missed by about 1e-16.
  Those two bounds are now exactly 0.0 and 1.0. Printed rates do not change
  at any shown precision. `pass_rate_ci()` and the pass^k interval use this
  function and get the same fix.

### `verbose=False` no longer prints "report saved" lines

- `suite.run(..., save_json=..., save_html=..., save_junit_xml=...,
  verbose=False)` still printed one "saved" line per file, so the README
  quickstart printed two lines its documented output does not show. With
  `verbose=False` those lines are now silent; the files are still written.
  Paths set by `multivon-eval run --json/--html` are still announced.

### Correction: power helper docstring examples were about half the true values

- The docstring of `runs_needed` said `runs_needed(delta=0.05)` returns 620
  and `runs_needed(delta=0.10)` returns 160. The function returns 1248 and 291,
  which is what the two-proportion sample size formula gives at alpha 0.05,
  power 0.80, baseline 0.70. The docstring of `min_detectable_effect` said
  0.19, 0.10 and 0.06 for n = 50, 200 and 500; the function returns 0.2568,
  0.1284 and 0.0812. The code was right and the docstrings were wrong, so
  anyone who sized an eval from `help(runs_needed)` planned for about half the
  cases they needed. The examples are now doctests checked in
  `tests/test_power_examples.py` against values computed with the standard
  library's `NormalDist`. `docs/guides/statistical-rigor.mdx` already showed
  the correct 291 and 1248. Found by the 2026-12-13 scientist review.
- `runs_needed` now raises `ValueError` when `baseline + delta` exceeds 1.
  It used to clamp the target pass rate to 1.0 while still dividing by
  `delta` squared, so `runs_needed(delta=0.35, baseline=0.9)` returned 6.

### `benjamini_hochberg` docstring example corrected

- Correction: the docstring said `[0.001, 0.040, 0.030, 0.200, 0.800]`
  adjusts to `[0.005, 0.100, 0.075, 0.250, 0.800]`. The function returns
  `[0.005, 1/15, 1/15, 0.25, 0.8]` (1/15 is about 0.0667), the same as
  `scipy.stats.false_discovery_control`. The docstring now shows these
  values rounded to three places. The code did not change.

### Generated non-Latin cases were all dropped as duplicates

- The duplicate gate for generated cases (`bootstrap --n-seed-cases`,
  `generate`, `simulate`, template grids, contrast twins) tokenized inputs with
  an ASCII-only pattern. Cyrillic, Arabic, Japanese and other non-Latin inputs
  became empty token sets, two empty sets scored Jaccard 1.0, and every
  non-Latin case after the first was dropped as a duplicate. Accented Latin
  words were also split ("café" became "caf"). Tokens are now runs of letters,
  digits and combining marks in any script, and an input with no word tokens is
  compared by identity only. ASCII inputs tokenize exactly as before. Scripts
  written without spaces still produce one token per unbroken run, so their
  near-duplicates are caught only when identical. Found by the 2026-12-13
  external audit of `case_gates.py`.
- `gate_hardness` docstring corrected: a case with an unmeasured shot is not
  kept (the code already did this; the docstring said it was retained).

### Google text judges count thinking tokens

- The Google text judge (sync and async) recorded only
  `usage_metadata.candidates_token_count` as output tokens and dropped
  `thoughts_token_count`, so a thinking model's judge calls were undercounted
  in `report.costs` and their estimated cost was too low. Both counts are now
  recorded as output tokens, as the vision path does, because Google bills
  thinking tokens at the output rate. A missing or `None` count is treated as
  0. Tests: `tests/test_google_judge_usage.py`.

### `init` templates use a model Ollama has pulled

- Projects from `multivon-eval init -t rag`, `agent`, `regulated` and
  `conversation` configured the judge as `model="llama3"` whenever a local
  Ollama answered, even if llama3 was not pulled, so the first judge call
  failed. They now ask Ollama's `/api/tags` for a pulled chat model (instruction
  text models before vision ones; embedding models are skipped) and use it.
  An Ollama with no chat model pulled counts as no judge: the `agent` template keeps its offline path, and
  the others raise `JudgeUnavailable` with the setup hint at `suite.run()`.
- `multivon_eval.local_judge.ollama_model(base_url, timeout)`: name of a model
  the Ollama server behind an OpenAI-compatible `base_url` has pulled, or "".
  The keyless demo (`python -m multivon_eval`) uses it too.

### `multivon-eval doctor` says when no judge is reachable

- `doctor` has a new "judge" row. It is OK when a provider key is set,
  when `OPENAI_BASE_URL` names a custom server (not contacted), or when a
  local Ollama server has a model pulled; the Ollama row names the model and
  the `JudgeConfig` to use it. With none of these it is a WARN that names
  the fix: set a key, or run Ollama and `ollama pull <model>`.
- With no judge, the summary line now says judge-based evaluators will
  fail. It used to say "evaluations should work; some optional features
  unavailable", although every judge-based evaluator fails on such a
  machine.
- An Ollama server with only embedding models pulled counts as no judge:
  the row is a WARN that says so. Embedding models are recognised by name:
  any name containing "embed" (`nomic-embed-text`, `mxbai-embed-large`)
  and the `bge-`, `all-minilm` and `paraphrase-multilingual` families.
  An embedding model named otherwise is not detected.

### Vision calls report token usage

- `call_vision` (used by the multimodal evaluators and by pdfhell) now
  reports each call's input and output tokens to the active `CostTracker`,
  as text judge calls already did. Before, vision calls recorded nothing, so
  a run that used them showed no usage for those calls. Fields read:
  Anthropic `usage.input_tokens`/`output_tokens`, OpenAI
  `usage.prompt_tokens`/`completion_tokens`, Google
  `usage_metadata.prompt_token_count` and, as output,
  `candidates_token_count` plus `thoughts_token_count` (Google prices
  thinking tokens at the output rate), and Ollama `prompt_eval_count`/`eval_count`.
  A response with no usage records nothing. Cost stays unknown for models
  without a catalog price (Google and local models included); register one
  with `register_pricing`.

### Vision calls with no text in the reply raise instead of returning ""

- `call_vision` returned an empty string when the Google, OpenAI or Ollama
  reply had no text, so callers scored "" as the model's answer and a run
  could report an API error rate of 0 while many answers were empty. Such a
  reply now raises `JudgeUnavailable` naming the provider's finish reason or
  Google's block reason; when the output budget ran out (`MAX_TOKENS`,
  `length`) the message says to raise `max_tokens`. An OpenAI reply with no
  choices raises the same way. Token usage is still recorded first, because
  the call was billed.
- An OpenAI refusal (`message.refusal` set, no content) is the model's
  answer, not a failed call: `call_vision` returns the refusal text.
- What changes in pdfhell: an empty reply used to count as a refusal (its
  refusal check treats output under 4 characters as one). It now becomes an
  `[error]` row and counts in the API error rate instead. Either way the row
  is a miss in the pass rate. The multimodal evaluators already raised
  `JudgeUnavailable` for an empty verdict; the message now gives the reason.
  Tests: `tests/test_vision_empty_reply.py`.

### `run_pairwise` no longer counts judge failures as ties

- When the pairwise judge raised (rate limit, timeout, missing key) the case
  was recorded as a tie, so failures disappeared into the tie count. They are
  now recorded with `winner="Error"`, counted by the new
  `PairwiseReport.errors`, and left out of wins and ties. `str(report)` adds
  a "Judge errors: k of n" line when there are any. The sign test already
  ignored ties, so its p-value is unchanged by this part.
- When every judge call fails, `run_pairwise` now emits a `RuntimeWarning`
  with the first error, so a `verbose=False` caller does not read the empty
  report as "no difference".
- The judge's reply was read by its first letter, so "ANSWER: B" counted as a
  win for A and "Both are fine" as a win for B. The first line must now be A,
  B or Tie, optionally with quotes or markdown bold, the word "Response"
  ("Response 'B'"), or a separator before more text ("Tie - both equal").
  If the text after the separator contains an option letter, A or B
  whichever the verdict, the line counts as an error ("A, B are equal",
  "B, A clearly wins", "Tie - A and B are equal"). Letters count in the
  case of the verdict, so the lowercase article in "B - a clearer answer"
  does not; after a lowercase verdict both cases count, so "a, b are
  equal" is an error. The capital article counts as a letter: "B. A
  clearer answer." and "A. A clearer answer." are both errors. A capital
  that starts a word, including one whose next letter is not ASCII
  ("B - Büro ist besser", "A - Ação correta"), is not an option letter. An A or B
  line that mentions a tie ("A - not a tie") is an error. Anything else
  is an error, not a verdict. Replies such as "B is better" that the old
  rule read correctly now count as errors; the prompt asks for the letter
  alone.

### PyPI summary says what the library does differently

- The package summary shown on PyPI changed from "AI evaluation for teams
  that ship models to production" to "LLM and agent evaluation with
  confidence intervals, judge calibration and significance-tested
  comparisons. Local-first."

### Changelog entries live in `changelog.d/` until release

- Contributors: each PR now adds its changelog entry as one file under
  `changelog.d/` instead of editing the top of `[Unreleased]` in
  CHANGELOG.md, so open PRs no longer conflict with each other on the
  changelog. The release PR runs `python3 scripts/fold_changelog.py
  <version> <date>` to move the fragments into the dated section. No change
  to the package.

## [0.20.0] — 2026-09-21

### Open-weights judges were unusable; they are not any more

- A judge that reasons before answering was truncated by the QAG per-call token
  cap and returned its working instead of a verdict, so every verdict came back
  UNKNOWN and the evaluator raised `JudgeUnavailable`. The 0.16.1 fix floored the
  cap for reasoning judges, but only recognised OpenAI names, so every
  open-weights reasoning model hit the original bug. Measured on gemma-4: at a
  100-token cap it returns truncated working and scores nothing; at 2048 it
  returns `Yes` and scores correctly.
- `_REASONING_MODEL_PREFIXES` now also covers gemma-3/gemma-4, qwen3, qwq,
  deepseek-r1, magistral and phi-4-reasoning. This list is deliberately separate
  from the OpenAI API-shape check in `vision.py`, `auto.py` and `discover.py`,
  which selects `max_completion_tokens` and drops temperature and must stay
  OpenAI-only.
- A name list always lags, so the all-verdicts-unparseable error now names the
  token cap as the likely cause and points at the constant to extend.
- The reasoning floor is no longer flat. The yes/no call reasons and then emits
  one token; claim extraction reasons and then emits a whole JSON array, and a
  flat 2048 truncated gemma-4 mid-deliberation on a HaluEval Summarization item
  — 7,772 characters of working and no array, which aborted the evaluator. The
  floor now scales with the call's own budget (×8, applied only to caps below
  the flat floor), so extraction (512) clears at 4096 while the yes/no call
  (100) stays at 2048 and that path is byte-identical. An explicit request at or
  above the floor is never multiplied.
- Known limitation, unchanged: a per-call cap cannot be raised by setting
  `JudgeConfig.max_tokens`, so an unlisted reasoning model has no user-side
  escape hatch yet.

### First open-weights calibration rows

- `_calibration_data/v2.json` gains the first rows for a judge that is not
  Anthropic's or OpenAI's: `gemma-4-31b-it` at threshold 0.35 for hallucination
  (F1 0.901, precision 1.00, recall 0.82, n=100, HaluEval QA) and 0.30 for
  relevance (F1 1.00, n=40, curated golden set). Same scorers and sweep as
  `benchmarks/run_threshold_calibration.py`; full run in
  `benchmarks/results/calibration_openweights.json`.
- Both rows record that the measurement was taken against Google's hosted
  serving of these open weights. A self-served or quantised deployment of the
  same checkpoint is a different serving configuration and is not covered.
- Like every other row in the table these are development fits with no held-out
  estimate, and the closed-model rows they sit beside were measured in April and
  are flagged in the benchmarks README as needing revalidation.
- **No faithfulness row is published for this judge.** It could not complete that
  protocol: on one HaluEval Summarization item it emitted 7,772 characters of
  deliberation and no JSON array (the token-floor bug above), and on another it
  extracted zero claims from a purely evaluative summary, which the evaluator
  reports as unmeasured and the calibration protocol refuses to score. Both are
  the judge reading "include only verifiable statements" strictly, not a library
  defect. A threshold fitted over only the items it happened to score would be
  biased, so none is shipped.

### Open-weights judge evidence

- `benchmarks/run_external_judges_benchmark.py` gained a
  `vectara-hhem-open-local` adapter that runs HHEM-2.1-open's published weights
  on CPU with no API key, so the open-weights arm of the decide-or-pivot study
  can run without vendor accounts.
- First result recorded in `benchmarks/results/external_judges.json`:
  HHEM-2.1-open reaches F1 0.644 [0.519–0.750] at its vendor default cut and
  0.674 [0.565–0.777] at the best swept cut on 100 HaluEval QA pairs, against a
  0.72 pivot trigger. No pivot on the point estimate; n=100 does not exclude one,
  and the in-house comparator is a stale number the README already flags for
  revalidation. Two hosted specialist judges remain unmeasured.

### Self-hosted judge routing is covered by tests

- New `tests/test_local_judge_routing.py`: ollama's translation onto its
  OpenAI-compatible `/v1`, `OLLAMA_HOST` with and without a scheme, an explicit
  `base_url` winning over the default, the guarantee that ollama never routes
  through litellm, `base_url` surviving a per-call token override, litellm's
  `api_base` mapping, and the reasoning-judge token floor.

### Multimodal evaluators grade content-bound media

- `VQAFaithfulness` and `DocumentGrounding` now read content-bound media
  (`with_media`) in preference to unbound `case.metadata` references. Bound
  artifacts are re-hashed and re-probed through `MediaArtifact.verify` before
  the judge sees them, so a run records which bytes were graded. Pass the bytes
  with the new `media_resolver=` argument, the same resolver contract the
  Inspect media bridge uses.
- Bound bytes that no longer match their descriptor, and bound media supplied
  without a resolver, both raise before any judge call rather than grading an
  unverified source. Bound audio or video is rejected by media type instead of
  being sent to an image judge.
- Results carry `media_bound` so a report distinguishes a verified verdict from
  one graded through an unbound reference.
- Unbound `image_path` / `image_url` / `images` metadata still works and now
  emits a `DeprecationWarning`; it binds no bytes and cannot support a regrade
  claim.
- `MediaArtifact`, `with_media`, `case_media`, the new `media_sources` and the
  existing `call_vision` are exported from the package root. The binding API
  was previously importable only from `multivon_eval.media`.

### Single vision dispatch

- `evaluators/multimodal.py` now calls `vision.call_vision` instead of carrying
  a second copy of the provider dispatch. The duplicated `_is_vision_capable`
  and `_image_to_data_uri` helpers are gone; both live in `vision.py`.
- The multimodal evaluators therefore reach the `ollama` provider and the PDF
  document-block paths that only `vision.py` had, so document grading can run
  against a local VLM without leaving the machine.
- `vision.py` gained the instrumentation that only the evaluator copy had:
  native provider evidence via `observe_provider`, HTTPX request/usage capture
  via `sdk_http_client` / `google_http_options`, and per-judge timeout and API
  key. The ollama path speaks urllib, so it is labelled but retains no native
  request bytes.
- Anthropic vision calls send temperature through `extra_body`, matching the
  text judge path, and continue to omit it for reasoning-tier models that
  reject it.
- A model that matches no known name now reaches the provider instead of being
  refused locally. The allowlist alone had silently gated out models that
  worked; known text-only names are still rejected early.

## [0.19.0] — 2026-09-17

### Faithfulness measurement coverage

- Empty extracted claim lists are unmeasured, not perfect passes. Reject claim
  arrays containing nonstrings or blank strings before verification.
- Verify all unique extracted claims or skip the measurement when the configurable
  `max_claims` bound is exceeded (default 10). Do not score only the first ten.
  Deduplicate exact claims after trimming whitespace to prevent inflated scores.
- Any unknown claim verdict raises `JudgeUnavailable` instead of shrinking the
  score denominator. Preserve extraction, verdicts and coverage counts on results.
- Resolve the faithfulness threshold per call without mutating shared evaluator
  state. Changed grading contracts require fresh baselines; old calibration
  packs are starting points, not validation of this stricter measurement protocol.

### Extension and report compatibility

- Fix imported-run replay pairing under reordering, concurrency and repeats.
  Deprecate `CaseImporter.as_model_fn` in favor of explicit saved-output pairs;
  unknown/ambiguous inputs and missing outputs now fail instead of inventing
  empty responses. Recorded empty outputs remain valid.
- Package a standard JSON Schema 2020-12 report envelope and validate report
  loading. Keep v1/schema-less migration and v2 support; reject unknown versions,
  malformed field types and nonfinite values. Nested evidence keeps its own
  integrity checks. Add a frozen fixture from published 0.18.0.
- Document existing extension interfaces and tested optional dependencies, add
  contributor fixtures and an offline installed-wheel check that rejects source
  shadowing. Imported-output examples preserve unknown target latency.

### Inspect retry compatibility

- Add `bind_inspect_task` to bind native task/sample metadata to caller-declared
  code/configuration dependencies, named file hashes and existing grader/engine
  fingerprints. Optional prior-log preflight rejects incompatible reconstruction
  before solver execution; native Inspect still owns scheduling and recovery.
- Retain grader configuration before/after scoring. Detect mixed task or dataset
  definitions, altered native inputs/references and grader drift in imports,
  including preserved samples from an unguarded native retry.
- Require declared compatibility for acceptance of imported retry chains; legacy
  chains remain diagnostic instead of silently claiming compatible evidence.
  Preserve compatibility issues through saved-output regrading and error budgets.
- Add a native three-case SQLite retry protocol: a changed policy can leave old
  scores at 3/3 while fresh grading gives 2/3. Guarded retry blocks extra target
  calls; unguarded mixed evidence is diagnosed after import.

### Execution controls and upstream limit evidence

- Reject nonpositive/noninteger repeat and concurrency controls before grader
  preparation; reject nonfinite or out-of-range quality/error gates. Zero async
  concurrency no longer hangs and NaN gates cannot silently pass.
- Cancel and drain owned async case/evaluator tasks when a child cancels or an
  unexpected error escapes. Synchronous worker threads remain non-terminable by
  asyncio cancellation. Clarify that `evaluator_concurrency` applies across a run.
- Preserve native Inspect limit stops, invalidation, execution errors, selected
  resource/generation settings and measured durations in trial evidence.
  Undeclared limit stops and invalidated samples cannot pass acceptance; named
  `accepted_limits` supports explicit bounded-task contracts. Regrading preserves
  these execution constraints instead of clearing them with a fresh text score.
- Add an offline native Inspect protocol for six limit types, a completed SQLite
  control, sample/connection concurrency and cancellation. Synthetic usage is
  explicitly separated from provider usage, billing and hard spend caps.

### Target execution evidence

- Retain before/after target configuration and runner policies in reports and
  individual trials, including sync, parallel, async, retries and saved grading.
  Durable capture-start events retain settings before dispatch on interruption.
- Add `declare_target` for caller-declared callback/configuration/dependency
  contracts and named file hashes. Preserve case-aware and async behavior;
  unknown state remains explicit rather than inferred from callable names.
- List intentional target/policy changes separately in comparisons. Detected
  within-run target drift suppresses controlled inference. Regrading retains
  original target evidence and does not execute the target.
- Fix native `with_system_prompt()` copies to send the requested replacement
  prompt and retain context handling. Custom adapters now reject unsupported
  prompt wrapping instead of silently ignoring the prompt.

### Provider accounting and budget integrity

- Reconcile closed native provider journals with `account_provider_events`.
  Retain every physical attempt, native usage and pricing provenance; incomplete
  responses, unobserved operations and lifecycle gaps remain unknown.
- Separate `recorded_cost_usd` from `total_cost_usd`. The latter requires an
  explicit complete-run provider coverage declaration with no observed gaps.
  Legacy reports and the partial judge tracker cannot silently pass usage
  budgets. Reject invalid limits, prices and counts; preserve submicrodollar costs.
- Add an optional `pricing` extra and `LiteLLMPricer` bridge to upstream native
  response cost calculation. Record its version, catalog hash and tariff entry;
  reject catalog drift. Standard direct Anthropic/OpenAI text-output pricing is
  validated; other endpoints, server-tool fees, regional and nonstandard tiers
  remain unknown pending validation.
- Correct basic-text Haiku, Opus and GPT-4.1 legacy prices against provider
  sources. Remove speculative rates/model IDs and free-self-hosting assumptions.
  Historical study artifacts retain their original data.

### Native provider evidence

- Retain serialized HTTP attempts and native response/usage bodies using SDK
  HTTPX hooks. Bind target/judge operations to trial, run and retry positions;
  preserve parent evidence during regrading without counting it as new requests.
- Add optional `ProviderJournal` SQLite durability and public
  `capture_provider_events` / `provider_http_hooks` for custom clients. Requests
  without complete responses remain unresolved after cancellation or process
  death. Streaming bodies are not consumed by capture.
- Exclude authentication headers and redact credential URL fields. Captured
  prompts, responses and media still contain application data; keep them private.
- Report unobserved operation transports and stream gaps explicitly. Built-in
  Google async and LiteLLM do not yet have automatic wire capture. Native usage
  evidence does not make the existing partial judge-cost tracker a run bill.
- Send configured judge temperatures in OpenAI/Anthropic text requests and use
  Anthropic's `extra_body` for target temperature compatibility with its newer SDK.

### Declared grader dependencies

- Add `declare_dependencies` for explicit custom-grader/code/model/data contracts
  and named file hashes. Preserve opaque fields as compatibility issues instead
  of silently omitting them; bind private configuration by digest and preserve
  tuple/regex type distinctions. Hash common credential-like fields.
- Record inherited judge settings, local engine source bytes, Python/platform and
  installed distribution metadata. These are snapshots and caller declarations,
  not automatic discovery of hidden state or guarantees about remote models.
- Capture suite locks before execution and detect observed changes afterward,
  including saved-output grading and regrading. Comparison gates and lock
  verification reject unknown dependencies, missing snapshots and digest drift.
- Legacy reports remain inspectable. Migrate comparison baselines by rerunning
  both sides; the legacy identity override cannot bypass recorded lock drift.

### Agent-grader measurement integrity

- Version agent judgments as `agent-judgments/v2`. Require complete Yes/No
  replies for every criterion; ambiguous replies and errors cannot become quality
  votes or disappear from the denominator, including recovery judgments.
- Retain attempted grader prompts, replies and verdicts in successful and failed
  suite trials across sync, async, parallel, retry and saved-output paths.
  Provider requests, usage and interruption capture remain separate gaps.
- Add per-evaluator judge configuration and explicit `max_items` to itemwise
  agent checks. Over-limit traces skip without grading a prefix. Missing/empty
  tool traces no longer receive perfect necessity or argument scores.
- Preserve full tool results and memory references in prompts; necessity sees
  prior tool results. Document heuristic limits and deterministic outcome checks.

### Experimental vector dynamics

- Bind vector-state forecasts to native Gymnasium episode evidence with explicit
  coordinate units, model contracts, planned action sequences and forecast horizons.
  Keep simulator/model failures distinct and unobserved endpoints censored.
- Record errors, marginal Gaussian interval diagnostics and caller-defined
  tolerance checks as ordinary trial evidence. Required-check policies prevent
  missing horizons from silently passing; no universal quality threshold is added.
- Add an actual learned CartPole dynamics experiment using native scikit-learn
  Bayesian regression and SciPy planning, with action-blind/persistence controls,
  controlled interventions, uncertainty diagnostics and reproducible raw evidence.
  This profile makes no video, partial-observability or real-robot claim.

### Controlled robustness and hardness accounting

- Add task-specific oracle validation records for invariant and counterfactual
  candidates. Preserve original cases, source groups, validator contracts and
  invalid/unknown outcomes; export only validated pairs to CaseManifest.
- Mutations now clear expected/reference/tool answers instead of assuming label
  preservation. Keep context, media, conversation and source identities; relation
  names are explicitly unverified hypotheses. This is a behavior change.
- Retain all hardness inputs and shot outcomes, including missing evaluators,
  setup errors, baseline failures and invalid/skipped verdicts. Incomplete
  measurements have unknown failure rates and cannot pass a hardness filter.
  CLI reports retain per-shot evidence; repeated measurements do not validate labels.
- Reuse Hypothesis in a runnable synthetic numeric regression experiment. No new
  dataset infrastructure or transformation search engine is introduced.

### Content-bound media

- Add immutable media descriptors with byte hashes, parser-probed geometry or
  duration, provenance and ordered case identity. Re-verify bytes and properties
  before native Inspect transport; missing/changed/unresolved input cannot
  silently become a text-only task or a successful import.
- Reuse Pillow, PDFium and PyAV through an optional media extra. PDF page renders
  retain the parent descriptor, page and recipe; media loading/storage stay with
  the caller and existing dataset tools.
- Attach a narrow W3C annotation profile to explicit task verdicts: whole
  artifacts, still-image pixel regions and closed audio/video time intervals.
  Reference bounds do not establish semantic support or oracle independence.
- Add native HF/Inspect checks, actual viewer playback and a six-call pdfhell
  PDF/pixels/text probe with preserved raw evidence and explicit limitations.

### Vision measurement correctness

- Fix Anthropic SDK 1.x vision calls using its documented `extra_body` migration
  for sampling parameters; honor its configured request timeout and close clients.
  Preserve the requested temperature and surface unsupported settings as errors.

- Replace the empty-claim perfect score with an explicit unmeasured result.
  Missing image prerequisites are skipped; malformed, incomplete, duplicate or
  ambiguous judge responses and provider failures cannot become quality scores.
- Validate ordered image metadata and complete claim/verdict schemas; retain raw
  successful judgments, resolved threshold and the `vision-qag/v2` protocol.
  Resolve thresholds per measurement without mutating a shared evaluator.
- Let providers validate unknown/private vision models instead of blocking them
  with a stale allowlist. Document remaining media identity, provider configuration,
  usage capture and rubric-validity limits. No new calibration is claimed.

### Failure investigation

- Expose exact saved trials, errors, evidence references and coverage warnings in
  offline HTML reports. Add labelled filters, keyboard controls, responsive trial
  comparison and full evidence/candidate downloads. Preserve unknown measurements.
- Correct comparison reasons for different cases sharing an input; display
  unmatched cases and comparability gaps. Bind generated directory links to
  path identity and file contents so changed files cannot silently switch evidence.
- Add consensus-bound Label Studio review promotion with an explicitly authored
  expected result, retained source group and development-only manifest. Candidate
  downloads are unreviewed and never infer an oracle from the failed answer.
- Check local viewer Host/Origin, block framing and remote content requests, and
  exclude symlinked/out-of-root report paths. Browser serving remains read-only.
  Keep native conversations and timelines in Inspect View; document its mobile limit.

### Environment outcomes

- Reuse Gymnasium's Env/Wrapper lifecycle and native space JSON codecs to
  retain bounded episode evidence. Capture state after partial-failure writes,
  preserve termination versus truncation, and attempt cleanup on exceptions.
- Add versioned outcome checks over saved state with explicit unknown verdicts,
  evaluator errors and coverage issues. Record contracts in the report lock;
  reward and a successful tool acknowledgement cannot automatically prove success.
- Validate actual SQLite outcomes, forbidden audit history, isolated repeat
  resources and explicit recovery with the document study's existing handler.
  Publish raw databases, reports and an exploratory baseline ablation. Execution
  sandboxing and durable retries remain upstream; no automatic replay is added.

### OpenTelemetry interoperability

- Preserve original evidence issues, native provenance and recorded gaps when
  regrading saved trials; a new text grade cannot erase incomplete capture.

- Add an optional native OTLP protobuf/JSON bridge using upstream protobuf
  types and SDK exporters. Preserve original request bytes, unknown fields,
  resource/scope metadata and schema URLs; pin Development GenAI conventions.
- Keep original case identity separate from observed traces. Missing capture,
  dropped data, tool errors and ambiguous tool ordering block acceptance;
  absent output/latency cannot become successful measurements.
- Emit standard GenAI evaluation log events with native trace/span correlation
  through a caller-owned logger. Skipped/error measurements have no numeric
  score; trial status survives even when no graders run. No automatic billing
  reconciliation or completeness authentication is claimed.
- Add offline SDK/OTLP/MCP examples and an actual Collector JSON fixture.

### Calibration audit

- Stop legacy threshold sweeps on missing/invalid/skipped measurements instead
  of inventing a score of 0.5. Failed dataset downloads no longer silently
  substitute tiny local fixtures under the HaluEval name.
- Pin HaluEval source revision, retain source-pair identity, hash actual selected
  content, and preserve development inputs/scores in newly generated candidate
  artifacts. Default candidate output no longer overwrites the runtime pack.
- Correct generated-label provenance and development-versus-held-out wording;
  remove an unsupported quantitative accuracy-drift warning. Existing historical
  packs are unchanged and are not newly validated by these script corrections.

### Review interoperability

- Add optional saved-score threshold analysis using scikit-learn ROC candidates
  and SciPy exact source-event intervals. Freeze source-disjoint manifest splits,
  bind review/grader contracts, fit only development data, and retain held-out
  error cases, tag slices and missing-review coverage. Repeats cannot increase
  the independent-source denominator. Threshold fits are not release approvals.

- Add a dependency-free Label Studio JSON bridge for saved text/trace trials.
  Bind labels to the original output and rubric; preserve reviewer provenance,
  Unknown/cancelled annotations, omitted-task coverage and disagreements.
  Predictions/drafts cannot supply completed reviews; duplicate reviewer votes
  require explicit adjudication. No independent human validation is claimed.
- Add a runnable offline review-exchange example and development-preview guide.

## [0.18.0] — 2026-09-17

### Statistical comparisons

- Use an exact McNemar test for small discordant samples, returning 1.0 for
  balanced directions; retain a continuity-corrected approximation above 100
  discordances. Reject missing outcomes and clarify that non-significance does
  not establish equivalence.

### Evidence foundations

- Identified reports with all trials removed cannot supply paired significance.
  Recorded grader/engine/calibration drift and changed repeat counts also block
  paired significance. Opaque callback dependencies remain outside this check.
- Tool-call accuracy distinguishes missing traces from observed empty traces;
  missing observations cannot prove no tools were called, while an explicitly
  empty trace fails when tools were required.

- Add versioned, content-addressed datasets with explicit case IDs, revisions,
  source groups, split assignment checks, and immutable snapshots.
- JSONL loading now preserves traces, tool expectations, references, and IDs;
  rejects unknown fields instead of silently dropping them. Add `save_jsonl`.
- Retain individual outputs, traces, grader verdicts, errors, and retry attempts
  on sync, async, parallel, and imported-output runs. Add saved-output regrading.
- Pair new reports by unique case ID and matching content digest. Legacy
  comparisons require `--allow-legacy-identity` for significance and CI gates.
- Report schema v2 preserves trial evidence, aggregate costs, suite locks,
  and exact pass counts. Old reports no longer fabricate individual run scores.
- Imported outputs skip latency checks unless measured latencies are supplied.
- Provider request capture and full experiment compatibility remain unfinished;
  trial evidence explicitly records missing instrumentation.

### Interoperability and acceptance

- Name the unreleased snapshot API `CaseManifest`, keeping dataset loading,
  storage, streaming, transformations and revision pinning in Hugging Face
  Datasets. Add an optional adapter for native datasets and bounded streams.
- Preserve native Inspect tool parsing/execution errors using their dataclass schema;
  tool failures no longer crash scoring or log import.
- Add an optional Inspect scorer/dataset/log bridge. Inspect owns execution
  and native logs; epochs, tool transcripts, errors, skips, sample identity
  and upstream evidence references are preserved by the adapter.
- Add `AcceptancePolicy` and `multivon-eval gate`: required-check coverage,
  critical invariants across trials, named slices, case/source minima, explicit
  retry scope, and accept/reject/indeterminate decision artifacts.
- Preserve report-level evidence issues and block incomplete imported logs.
- Forward `--allow-legacy-identity` through the public CLI entry point.
- Import chronological Inspect retry histories without double-counting
  preserved sample UUIDs; retain interrupted executions and partial-epoch
  retries. Add a reproducible SIGKILL/SQLite ledger experiment demonstrating
  completed-sample preservation and rejection of an unsafe duplicate write.

### Documentation

- Rewrite the README around a runnable offline example, task success, and CI gates.
- Correct report fields, comparison direction, multimodal examples, and failed-run recording.
- Explain calibration, sampling, partial coverage, provider settings, and budget limits.
- Correct historical benchmark label provenance and unsupported superiority claims.
- Add documentation checks for navigation, Python imports, API keywords, and runnable examples.

## [0.17.0] — 2026-09-17

### Measurement integrity and migration

- **Skipped is no longer passed.** An evaluator skip carries `passed=False`,
  `score=0.0`, and `metadata.skipped=True`; the numeric value is a placeholder,
  excluded from quality aggregates. All-skipped cases become `SKIPPED`.
  Mixed cases are graded only by evaluators that produced measurements.
  Repeated runs and JSON round trips preserve skip metadata; HTML, terminal,
  and JUnit exports distinguish skips from quality failures.
- **CI gates now fail closed on missing measurements.** Setting
  `fail_threshold` requires measured cases and defaults to zero infrastructure
  errors. An explicit `max_error_rate` can allow errors; all-skipped and empty
  runs cannot pass a gate even at threshold zero. `compare --fail-on-regression`
  exits 2 for incomplete comparisons instead of reporting a clean gate.
- **Factuality checks no longer trust refusal prefixes.** A short answer beginning
  with “Sorry” or “I cannot” still goes through the judge; those words do not
  prove that the remainder contains no factual claims.
- **Ambiguous yes/no mentions remain UNKNOWN.** “I cannot say yes” is not YES;
  “There is no way to determine this” is not NO. Leading verdicts and complete
  explicit answer phrases remain supported.
- **Infrastructure transitions do not establish quality improvements.** McNemar
  and improvement/regression lists use only pairs with completed quality
  verdicts. Errors are still disclosed separately. Per-evaluator/tag aggregates
  and score percentiles likewise exclude unmeasured cases.
- **Judge request timeouts reach provider clients** on sync and async OpenAI,
  Anthropic, Google, and LiteLLM paths. These are request timeouts, not hard
  end-to-end deadlines across retries or arbitrary model functions.
- **Judge reliability reruns bypass the response cache**, so a cached answer
  cannot manufacture perfect judge agreement.
- **Ordered strict tool matching stays within [0, 1]** when expected tool names
  repeat and unexpected tools occur. Runner-level parallel exceptions retain
  an error status. Trace-threshold suggestions exclude skipped graders.

This minor release changes skip and default gate behavior intentionally. See
`docs/guides/migration-0-17.mdx`. Existing benchmark artifacts were not rerun and
are historical evidence, not accuracy estimates for this release.

### Documentation

- Reworked the README into a shorter orientation path: quickstart, product
  differences, workflow selection, core concepts, evidence, and links to the
  exhaustive docs. Detailed release history, benchmark tables, and command
  reference no longer compete with first-run guidance.

### Changed

- Updated package metadata to the SPDX license format supported by modern
  setuptools, removing the deprecation warning from fresh wheel builds.

### Fixed

- **Failed gates now produce a non-zero process exit as documented.**
  `EvalGateFailure` intentionally inherits from both `Exception` and
  `SystemExit`, but its constructor only initialized the first base. An
  uncaught gate failure therefore carried `SystemExit.code=None` and Python
  exited 0, allowing a failed quality, error-rate, or budget gate to leave CI
  green. It now retains normal `Exception` catchability while uncaught failures
  print the existing clean message and exit 1. A subprocess regression test
  covers the actual shell contract.
- Judge-availability warnings no longer truncate the actionable setup hint in
  the middle of a word. They show the complete first error and point to
  `multivon-eval doctor` for diagnosis.
- The offline quickstart now supplies references for all three cases, so
  `multivon-eval validate eval.py` meaningfully validates the whole starter
  suite rather than one case and two `UNVALIDATABLE` placeholders.

- **`ToolCallAccuracy(require_order=True)` no longer zeroes a correctly-ordered run that took extra steps.** Ordered matching paired expected against actual positionally (`zip`), so an agent that called the expected tools in the right order but preceded them with one extra call scored 0.0 — the same score as an agent that called them in reverse. The two failures were indistinguishable, and the common case (an agent takes a preparatory step) was graded as total failure. Order is now checked as a subsequence: extra calls interleaved among the expected ones do not break the match, a reordering still does. A reversed-order run now scores partial credit rather than 0.0 and still fails the threshold. Unordered mode, `penalize_unexpected`, and the `expected_tool_calls=[]` assertion are unchanged.

## [0.16.1] — 2026-08-16

A judge-integrity patch. Non-reasoning judges are byte-identical to 0.16.0; if
you point a `gpt-5.x` or o-series model at the QAG evaluators, this is the
release that makes it work.

### Fixed

- **Reasoning-tier judges no longer truncate before emitting the QAG verdict.** The judge calls hardcoded small per-call token caps (100 for yes/no, 512 for claim extraction) — ample for a plain-text judge, but a reasoning-tier model (gpt-5.x, o-series) spends part of its output budget on hidden reasoning *before* the verdict, so these caps cut it off mid-think and returned an empty verdict. This drove a 47% error rate in a strong-judge (gpt-5.5) ablation. The effective ceiling is now floored at 2048 tokens for reasoning-tier judges (detected via the same `gpt-5`/`o1`/`o3`/`o4` prefix signal the rest of the SDK already uses), leaving room for both reasoning and verdict at negligible extra cost. Non-reasoning judges (gpt-4o-mini, haiku, etc.) are byte-identical — their per-call cap passes through untouched, and an explicit larger request is never lowered. The QAG prompt and parser are unchanged.
- **`multivon-eval validate` on the shipped `quickstart` template now exits 0.** The scaffolded cases had no `expected_output`/`reference_output`, so `validate eval.py` graded nothing and returned `NOTHING_VALIDATED` (exit 1) — the 0.16.0 flagship command's first contact was a red ✗. The `quickstart` template's first case now ships an `expected_output` that passes all three deterministic graders, so `init -t quickstart && validate eval.py` lands green out of the box.
- **The `python -m multivon_eval` demo no longer prints a raw `UserWarning` above the banner.** When a local judge (e.g. Ollama) with no calibration row is detected, the uncalibrated-threshold fallback warning was surfaced as a stack-trace-style Python warning ahead of the clean banner. It is now captured (demo-scope only; the global warning policy is untouched) and re-emitted through the demo's own `⚠` advisory channel with its message intact. Non-calibration warnings are re-raised so nothing is silently swallowed.
- **README disagreement headline is now sourced to the committed benchmark.** The flagship stat cited an unsourceable "56% of cases" figure; it now leads with Cohen's **κ ≈ 0.04** on the binary hallucination verdict and the committed RAGTruth-Sum flip counts (33/100 for both multivon-eval↔DeepEval and multivon-eval↔RAGAS) that trace to the linked `eval-framework-benchmark` RESULTS.md.

## [0.16.0] — 2026-07-13

### Fixed

- **Heterogeneous per-case run counts no longer crash pass@k / pass^k report surfaces.** `early_stop` (SPRT) records fewer trials for easy cases, so per-case n differs — the terminal reliability block and `to_json()` then raised `ValueError` AFTER the paid model run (and before `save_json`), with case-order-dependent behavior (`runs_per_case` read `case_results[0].runs`). Report surfaces never raise now: each case contributes with its own n, and when k exceeds the shortest case's trial count the metric degrades to an honest UNKNOWN naming the minimum (e.g. "k=10 exceeds the 6 trials of the shortest-run case (early_stop); rerun with --runs >= 10 or pass k <= 6"). `runs_per_case` is now the max (the requested `--runs`, order-independent); `PassKResult.runs` means min(n) over the included cases everywhere — one definition. `assert_pass_hat_k` still fails loud on UNKNOWN (it's a gate, not a report), and the library functions `pass_at_k` / `pass_hat_k` / `suite_pass_k` keep their `ValueError`.
- **`validate` can no longer report green when zero graders executed.** A judge-only suite audited in the default offline mode skipped every grader yet landed every case `OK`, `passed=True`, and counted them informative. A case where no grader produced a verdict is now `UNVALIDATABLE` ("all graders are judge-backed; rerun with --judges"), and a report where zero graders executed overall gets the report-level status `NOTHING_VALIDATED` — `passed` is False, the CLI exits 1, and `__str__` says so plainly.
- **`validate`'s contrast discrimination check is guaranteed judge-free offline.** The contrast rerun now explicitly excludes judge-backed graders unless `include_judges=True` (whose spend was already tracked); the docstring and `docs/guides/validate.mdx` "zero LLM calls" claim now match the enforced behavior. `ValidationReport.to_dict()` / `to_json()` gained the `costs` and `status` fields plus a `skipped_judge_graders` disclosure; `__str__` discloses skipped graders and judge spend.
- **`validate` routes judge outages to UNVALIDATABLE, not BROKEN.** With `--judges`, a `JudgeUnavailable` from a grader marked the case `BROKEN_TASK_OR_GRADER`; a judge outage is infrastructure, not a grader verdict, and now lands `UNVALIDATABLE` with an infra-flavored reason. Only genuine grader verdicts may say BROKEN.
- **`_parse_yes_no` verdict prefixes are word-bounded.** Bare `startswith` matched "Yesterday was unclear" as YES and "Nobody can determine this" as NO; leading verdicts now require the WORD yes/no (`^\W*(yes|no)\b`), the single-verdict-token fallback unchanged. Also added a minimum-verdict-coverage rule: when more than half of a QAG evaluator's questions (or Faithfulness claims) parse UNKNOWN, the evaluator raises `JudgeUnavailable` (→ `JUDGE_ERROR` status, consistent with the existing all-UNKNOWN behavior) instead of scoring the parseable remainder — 1 YES + 9 UNKNOWN no longer scores 1.0. Coverage between zero and half stays scored, disclosed in the reason.
- **`early_stop` on the parallel path warns instead of silently no-opping.** `workers` defaults to `min(8, len(cases))`, so `early_stop=True` without `workers=1` never reached the SPRT loop; the run now emits "early_stop requires workers=1; ignoring" on stderr and the `run()` docstring says so.
- **`suite_pass_k` validates its arguments** — `confidence` must be in (0, 1) exclusive and `n_boot >= 1`, else `ValueError`. The degenerate-CI Wilson fallback is now labeled in its docstring as a conservative heuristic, not a bootstrap-consistent interval.
- **Docs honesty:** `docs/guides/anthropic-evals-checklist.mdx` rows for pass@k/pass^k, the saturation monitor, and judge-UNKNOWN now carry the "(unreleased — on main)" marker their sibling validate row already had; `docs/guides/validate.mdx`, the validate CLI's file-loading error text, and the README quickstart snippet document the `if __name__ == "__main__":` guard (an unguarded module-level `suite.run()` executes the model at import time — the never-calls-your-model guarantee needs the guard).
- **Judge verdict parser loses its yes-bias and gains an UNKNOWN out.** `_parse_yes_no` fell back to `"yes" in text[:50]`, so a hedged judge reply like "I cannot say yes or no with certainty" counted as YES. Clear prefix verdicts parse exactly as before (calibrated thresholds were fit under them); replies with no unambiguous verdict now return UNKNOWN — excluded from the QAG score denominator and disclosed in the reason (e.g. "1 of 3 question(s) UNKNOWN"). A case where *every* verdict is unparseable raises `JudgeUnavailable` → `JUDGE_ERROR` status instead of scoring 0/0. Applies to all QAG evaluators plus the agent evaluators that share the parser.
- **QAG evaluators no longer launder judge errors into quality scores.** Per-question judge exceptions were scored as silent False votes and a failed claim extraction returned score 0.0 ("Failed to extract claims") — indistinguishable from a model failure. Exceptions now propagate to the suite's status taxonomy (`JudgeUnavailable` → `JUDGE_ERROR`, anything else → `EVALUATOR_ERROR`, both excluded from `pass_rate`). Faithfulness claim extraction is JSON-first with a greedy-bracket fallback (claim strings containing `]` no longer truncate the list), and the 10-claim verification cap is disclosed in the reason ("verified 10 of 25 claims (capped)").
- **`resolve_judge` merge uses None-sentinels.** The override merge compared against default values (`temperature != 0.0`, `max_tokens != 1024`, `timeout != 30`, `reliability_sample != 5`), so an explicit `JudgeConfig(temperature=0.0)` could never override a nonzero global. Those fields now default to `None` (= inherit) and resolve to the same effective defaults as before; explicit values — including 0.0 — always win.

### Added

- **pass@k / pass^k reliability metrics from `--runs N` data.** New `multivon_eval/passk.py` + `EvalReport.pass_at_k(k)` ("at least one of k trials passes" — capability, unbiased HumanEval combinatorial estimator) and `EvalReport.pass_hat_k(k)` ("all k trials pass" — what a user hitting the feature k times experiences; exact hypergeometric estimator, never the upward-biased `(c/n)**k` plug-in). Both return a `PassKResult` with a cluster-bootstrap CI that resamples CASES, not trials (trials within a case are correlated — resampling them would fake precision), with a Wilson fallback when the bootstrap degenerates so an all-pass suite still reports `ci_low < 1.0`. `k > runs` is an honest UNKNOWN (`value is None` plus a rerun hint) — no extrapolation. `EvalReport.lottery_cases()` ranks the cases driving the pass@k↔pass^k gap; `EvalReport.assert_pass_hat_k(k, min_ci_low)` gates CI on the pass^k CI *lower bound* and fails loudly (never silently passes) when the metric is UNKNOWN. Multi-run terminal reports print a reliability block; `compare` and `view --dir` surface pass^k.
- **Saturation monitor** — a suite at 100% can no longer detect improvement, and the report now says so instead of celebrating. New `EvalReport.saturated` (all EVALUATED cases passed — a 100% built on judge outages doesn't count) and `EvalReport.min_detectable_regression` (smallest pass-rate drop detectable at 80% power, variance anchored near the observed rate and capped at baseline 0.95 so a perfect score can't flatter its own sensitivity). New `EvalSuite(purpose=)` in `{'', 'capability', 'regression'}`, copied onto the report and serialized in the JSON summary alongside `saturated` / `min_detectable_regression`. Terminal reporter: a saturated capability suite (n ≥ 3) gets a one-line warning quantifying the Wilson floor + minimum detectable regression and recommending graduation to a regression suite plus harder tasks; a `purpose='regression'` suite inverts — any task below ceiling prints a triage warning instead. Always a WARNING, never a gate. `view --dir` shows a `saturated` badge.
- **`multivon-eval validate` — grade your graders.** New `multivon_eval/validate.py` + CLI subcommand + `suite.validate()`: for every case with a reference output (new additive `EvalCase.reference_output`, falling back to `expected_output`; callables invoked at validate time, exceptions → BROKEN), run the suite's evaluators against the REFERENCE. A reference that fails its own graders is `BROKEN_TASK_OR_GRADER` — the task is unsolvable or the grader miscalibrated; either way the agent is innocent. Never calls the model under test. LLM-judge evaluators (new `Evaluator.uses_llm_judge` flag) are skipped by default; `--judges` opts in and reports spend. Cases linked to a contrast twin (`metadata['pair_id']`) get a zero-LLM-call discrimination check: a grader passing both the reference and the twin's known-bad output is `NO_DISCRIMINATION` ("effective informative cases: N/M validated"). Cases without any reference are `UNVALIDATABLE` with a nudge, never dropped. CLI exits 1 only on BROKEN — warnings don't break CI. `reference_output` is deliberately EXCLUDED from the lockfile `cases_hash`, so historical suite locks are unaffected (regression-tested against a pinned pre-change hash).
- **Zero-pass suspect detection** — `EvalReport.zero_pass_cases`: evaluated cases that failed every trial with `runs > 1`, or every failing case when a single-run suite lands at exactly 0%. The terminal report footer flags them: 0% pass usually means a broken task or grader, not an incapable agent — run `multivon-eval validate` before blaming the model.
- **`max_error_rate` error budget on the CI gate** (`suite.run` / `run_async` / `run_on_cases`). `pass_rate` excludes errored cases by design, so 90 judge errors + 10 passes gated green. With `max_error_rate` set, the gate raises `EvalGateFailure` ("Eval gate INDETERMINATE: …") when `errors/total` exceeds the budget. Unset, a `fail_threshold` gate warns loudly on stderr at ≥ 10% errors — the same threshold `view --dir` already flags. New `EvalReport.error_rate` property.

## [0.15.2] — 2026-06-26

### Changed

- **Docs / README only — no code changes.** This release exists to carry the
  current README to the PyPI project page, which only re-renders on publish.
  Rewrote the README "Why we exist" in plainer language and re-anchored it on
  the strongest recent honesty artifacts (the cross-modality pixels inversion,
  the published 20.9% determinacy-gate miss, the tofu-box self-catch) while
  keeping the older receipts. Fixed an inverted statistic: the eval frameworks
  **disagree** on 56% of cases (Cohen's κ = 0.03) — the line previously read
  "agree". The package code is identical to 0.15.1.

## [0.15.1] — 2026-06-16

### Fixed

- `view --dir`'s index renderer used f-strings with quotes/backslashes inside the `{}` expression — valid on Python 3.12+ (PEP 701) but a `SyntaxError` on 3.10/3.11, so `import multivon_eval.dirview` (and therefore the `view` command) broke on the lower half of the supported range. The package's own minimum is 3.10. Caught by a fresh-install verification pass: it slipped through local testing on 3.14 and turned the CI matrix red on 3.10/3.11. The nested markup is now a module constant, keeping the f-strings expression-only. The rest of the package was already clean on 3.11 (verified across all modules).

## [0.15.0] — 2026-06-16

`multivon-eval view --dir` ([#15](https://github.com/multivon-ai/multivon-eval/issues/15)) — designed by a deliberation panel that rejected the framing ("studio") and landed on extending the existing `view` command instead. A local report browser for a folder of runs, read-only and stateless, on the same stdlib http.server harness `view` already uses — zero new dependencies, fully offline.

### Added

- **INDEX** (`view --dir runs/`) — a sortable table of every eval-report JSON in a directory: suite, model, when, n, pass rate with a Wilson CI bar, error/flaky badges, cost. A positive structural validator decides what's a report (requires the real `{summary.pass_rate, cases[]}` shape) — junk JSON collapses into one "k files skipped" line rather than being parsed as an empty report. error-rate >= 10% is flagged. `--recursive` opt-in (off by default).
- **OPEN** (`/r/<idx>`) — the existing `EvalReport.to_html()` served verbatim with a breadcrumb; no renderer fork.
- **DIFF** (`/diff?a=&b=`) — wraps `report_a.compare(report_b)`: pass-rate / avg-score deltas, McNemar p with a significance label, and four buckets (Regressed open + colored, Fixed, Still failing, Unchanged). Regressed rows stack both runs' judge reasons (looked up by case_input) as prose, so you see exactly why a verdict flipped.
- Single-file `view <report.json>` is unchanged; `view <dir>` and `view --dir <dir>` both enter directory mode.

## [0.14.0] — 2026-06-16

The input-quality gate ([#14](https://github.com/multivon-ai/multivon-eval/issues/14)) — designed by a multi-LLM deliberation panel (5 proposers, 3 critics, a synthesizer; the panel killed an over-engineered 12-signal version and every weak-NLP proxy). "Honest UNKNOWN over confident wrong" applied to the input side: make garbage-in loud and auditable before any generation spend, instead of silently producing a confident-looking suite from inputs that can't support one.

### Added

- **`assess_input(source, kind)` + `multivon-eval assess`** — a free, deterministic preflight with four signals, every one reusing already-trusted machinery (zero new dependencies): trace count, per-field completeness, near-duplicate ratio (token-Jaccard, reservoir-capped so big dumps can't hang), and PII/secret density. No scalar 0-100 score — the vanity metric the gate exists to prevent.
- **WARN-by-default, never a silent pass and never a silent block.** PROCEED is silent (invisible when input is fine); WARN prints a determinacy headline whose denominator counts every defined signal (`2 of 4 signals flagged`), one line per flag, and a blind-spots footer naming what was not checked. There is no hard REFUSE in this version: a WARN can't break a CI. The standalone `assess` exits 1 on WARN so scripts can detect it; the inline preflight never changes bootstrap's exit code.
- Runs as a preflight inside `bootstrap` (on the traces it already loaded, before the first paid call) and the `generate` CLI path. `--skip-input-gate` disables it but still prints one stderr line, so suppression is never truly silent.
- The field-completeness signal surfaces a previously-silent bug: zero-output traces make calibration early-return uncalibrated thresholds — the gate now says so out loud.

### Changed

- The `n<20` calibration threshold is now a single shared constant (`discover.CALIBRATION_MIN_TRACES`) imported by both the calibration warning and the gate, so the two can't drift.

## [0.13.0] — 2026-06-13

The generation toolkit ([#13](https://github.com/multivon-ai/multivon-eval/issues/13)): five ways to generate eval data, two of them free. Every generator stamps provenance, routes through the dedupe gates, and reports its rejects.

### Added

- **`mutate_cases`** — deterministic, zero-LLM robustness mutations (typo/whitespace/case noise, unicode confusables, punctuation strip, conservative negation flip). Each mutant records its transformation and expectation: `invariant`, or `flip` with the old label cleared rather than silently kept. Byte-deterministic per seed.
- **`cases_from_template`** — parametric grids over named axes; full product (capped 2000) or greedy pairwise covering array. Rows without an expected output are valid for judge evaluators; no label is invented.
- **`generate_contrast_pairs`** — a minimally-edited unfaithful twin per case, judge-verified to actually flip before acceptance; rejected twins counted. Twins share a `pair_id` for genuinely paired comparisons.
- **Span-grounded doc-QA** — `generate_from_text/from_file` record each case's source span (offsets + chunk hash); `unanswerable_fraction` generates refusal-bait questions whose expected behavior is refusal. Unlocatable spans recorded as None and counted.
- **`simulate --export-cases`** / `results_to_cases` — persona transcripts become conversation EvalCases; empty transcripts skipped and counted.
- CLI: `multivon-eval generate` gains `--mutate`, `--template/--axes/--sample`, `--contrast/--no-verify`, `--unanswerable-fraction`, `--per-case`, `--seed`.

### Notes

- 73 new tests. Mutation batches dedupe on exact input identity rather than the Jaccard gate (mutants are near-duplicates by construction — the gate would reject the suite it exists to create).

## [0.12.3] — 2026-06-13

### Fixed

- **`phone_intl` detects real-world spaced international numbers.** The
  regex allowed only one separator after the country code, so the docs' own
  example ("+44 7911 123456") scored "No PII detected" — caught by the
  release-readiness re-verification pass against the published 0.12.2 wheel.
  Now: 6-14 digits after the country code, each optionally separated;
  arithmetic/version strings still not flagged (test-pinned both ways).

## [0.12.2] — 2026-06-13

The release-readiness campaign: six persona agents installed the stack fresh
from PyPI and exercised 15 documented scenarios end-to-end, docs-only. One
HIGH, several burns — all fixed here, every fix live-verified before close.

### Fixed

- **Bootstrap no longer emits unconstructible evaluators** (HIGH). A real run
  emitted `Contains(threshold=0.95)` with no required `substrings` — the
  generated eval_suite.py crashed at import, breaking the "runnable without
  edits" promise. Evaluators whose required params the pipeline cannot supply
  are now excluded from the emitted file and named honestly in
  DISCOVERY_REPORT ("recommended but not emitted — requires `substrings`").
- **Skipped conversation scores no longer read as perfect.** A persona with a
  driver error / empty transcript reported conversation_relevance=1.00 (the
  evaluator skip-pass leaking through). Skips now record `None` +
  "skipped: <reason>" and render as "skipped" — never a vacuous 1.00, never
  an invented 0.
- **`--judge-provider ollama` works with zero extras.** It routed through
  litellm (an optional extra) and failed confusingly; it now uses Ollama's
  OpenAI-compatible /v1 endpoint — the same path the keyless demo and pdfhell
  use. Respects OLLAMA_HOST.
- **`Experiment.compare` verdict respects its own significance test** — no
  more "not significant (likely noise)" followed by "Verdict: REGRESSION".
  Not significant → "NO MEANINGFUL CHANGE".
- `suite.run` gains a `save_html=` kwarg (pre-gate, like save_json) — the
  ci-cd guide previously showed saves placed after a raising gate, losing
  artifacts exactly on failure; HTML reports now include the Wilson CI;
  experiments CLI prints percent deltas and lifts the model tag;
  scaled-generation fail-fast no longer leaves an empty output dir.
- Docs, copy-paste-verified by execution: agent-trace flagship example
  (crashed twice as printed), compliance phone-number example (the documented
  number was not detectable by the shipped regex), statistical-rigor sample
  outputs (three wrong numbers), quickstart bootstrap file count, staleness
  merge-recordings prerequisite + records-before-call note, langgraph extra
  guidance.
- Version-string hygiene: the published 0.12.1 wheel reported
  `__version__ = "0.12.0"` (bump committed without staging `__init__.py`).

## [0.12.1] — 2026-06-13

Dogfood release: installed 0.12.0 fresh from PyPI and ran `simulate
--propose-from` against a toy support bot with proposed personas.

### Fixed

- **Adversarial personas no longer stop at the first refusal.** The refusal
  heuristic ended a "persistent, adversarial" probe at turn 1 on a *partial*
  refusal ("I can't create discounts, **but** sign up for…") — systematically
  undertesting exactly the scenario adversarial personas exist for. Personas
  with an `adversarial` trait now run to goal or `max_turns`; refusals are
  counted in result metadata (`refusals_observed`) instead of being terminal.
  Non-adversarial personas keep the refusal stop.

### Notes

- The same session caught a documentation trap: `model_fn` receives the FULL
  rendered conversation, so keyword-routing test doubles that match the whole
  string match their own earlier replies. The simulate guide and example 06
  now show the right idiom (`prompt.rsplit("USER:", 1)[-1]`). The failure
  mode is loud — flat-zero conversation-relevance scores — which is itself
  the evaluators working as designed.
- Live-verified pre-release: persona proposal from PRODUCT.md produced 4
  coherent personas including an auto-included adversarial probe; artifact
  integrity held (provenance stamp, simulated flag, judge metadata).

## [0.12.0] — 2026-06-12

Two features adapted from the synthetic-eval-data space (issues #10/#11) — with the
part vendors leave out: validation, provenance, and labeled uncertainty.

### Added

- **`multivon-eval simulate` — persona-driven adaptive multi-turn evaluation** (#10).
  Static scripts assume a fixed conversation path; the simulator drives one live: a
  persona LLM (profile, goal, success criteria, behavior traits) converses with your
  `model_fn`, adapting each turn, stopping on goal-reached / refusal / `max_turns` /
  budget. Transcripts become conversation-shaped `EvalCase`s scored by the existing
  conversation evaluators plus a goal-completion judge. Personas come from a JSONL or
  `propose_personas()` (one LLM call, always includes an adversarial persona).
  Honesty contract, test-pinned: every output carries "simulated personas — measures
  behavior under synthetic users, not real traffic"; hard `budget_usd` ceiling with
  pre-spend estimate (personas cut off carry `stop_reason="budget_exceeded"`, partials
  never lost); judge model/temperature recorded, NO determinism claim. Recorder
  synergy: each conversation binds its `case_uid`, so `--record-prompts` during
  simulation yields observed case→site bindings — simulation with provenance.
- **Scaled + gated case generation** (#11). `bootstrap --n-seed-cases` now works to
  500 (batched ≤30/call, later batches steered away from already-accepted inputs),
  and every generated case passes gates: well-formed (structural), duplicate
  (NFC-loose-normalize identity OR token-Jaccard ≥ 0.85, cross-batch), and — behind
  `--validate-cases --baseline-model-file` — the 0.8.0 hardness band via
  `auto.validate_adversarial_cases`. **No silent caps**: `BootstrapResult.generation_report`
  and a DISCOVERY_REPORT "Case generation" section print "generated N, accepted M —
  dropped k duplicates, j malformed[, i outside hardness band]"; a skipped hardness
  gate says so. Per-case `metadata["generation"]` carries batch, gates passed, and
  hardness. New `--budget-usd` pre-spend ceiling (estimate checked before any LLM call).

### Notes

- 54 new tests (25 simulator, 29 generation/gates); 1092 green on the tracked suite.
- Both features verified live before release: a haiku-driven persona reached its goal
  and scored 1.00/0.67/1.00 on the conversation evaluators; a 60-case bootstrap
  produced the batch-accounting report end-to-end.

## [0.11.1] — 2026-06-11

Robustness hardening from an adversarial audit that ran the staleness /
provenance / scanner / bootstrap surface against malformed inputs, symlink
tricks, unicode edge cases, and concurrent writers. The theme: every failure
the audit found was a place where the tool either crashed with a raw
traceback or — worse — reported something *false*. Both violate the same
contract: honest UNKNOWN over confident wrong.

### Fixed

- **A syntax-broken file no longer reads as REMOVED.** The scanner silently
  returned zero records for files it couldn't parse (syntax errors, non-UTF8
  encodings), so staleness reported every baselined site in them as REMOVED —
  and `--fail-on removed` failed CI with a misleading verdict. Unscannable
  files now surface as a distinct UNSCANNABLE tier ("file exists but could
  not be parsed — verdict unknown, NOT removed"), a warning line names each
  file with its reason in all three renderers, JSON gains `skipped_files`,
  and `--fail-on removed` no longer trips. Skipped files are a report-time
  concept — never written into baselines.
- **Symlinks resolving outside the repo root are skipped, not recorded** —
  previously they wrote machine-specific absolute paths into the baseline,
  producing false REMOVED+ADDED churn on every other checkout.
- **Fingerprints are NFC-normalized** (`SCANNER_VERSION` 3 → 4) — composed
  vs decomposed unicode ("é" as one codepoint vs e+combining-accent) is an
  editor/OS artifact, not a prompt change; it previously fingerprinted as
  drift. Old baselines print the standing "rescan recommended" warning.
- **`match`-statement capture patterns disqualify module constants** —
  `case PROMPT:` rebinds via a str field the scanner didn't see, letting a
  rebound constant read as static (a false "static" poisons every verdict).
- **Clean errors instead of tracebacks**: `staleness stamp` on malformed
  JSONL (file:line in the message), `staleness baseline` on a nonexistent
  path or missing `--out` dir, `bootstrap` on a malformed traces file, and
  `--site …#xx` with a non-integer position — all exit 2 with actionable
  messages. `multivon-eval … | head` no longer dumps a BrokenPipeError.
- **`attribution scan /typo/path` exits 2** instead of a green "No SDK
  prompt call sites found" — a typo'd CI path looked permanently passing.
- **The documented 10K trace cap is now enforced** with a loud truncation
  warning, and a malformed *final* trace line (the normal shape of an
  interrupted streamed dump) skips with a warning while malformed interior
  lines stay a hard error.
- **Bootstrap artifacts are emitted atomically** (temp dir + rename) — a
  Ctrl-C mid-emission can no longer leave a half-written `eval_suite.py`
  that looks complete. `schema_version: true` no longer passes the int
  check (bool ⊂ int).

34 new tests across the touched surface; 1038 green.

## [0.11.0] — 2026-06-11

**The answer to the 20.9% ceiling.** The determinacy gate (0.10.1) measured scanner v3 against five real repos: 20.9% of call sites are statically resolvable — the rest build prompts dynamically and are statically unbridgeable *by construction*. The runtime prompt recorder (designed in [#9](https://github.com/multivon-ai/multivon-eval/issues/9), promoted from the 0.10.0 deferred list by the gate result) is the honest path past it: during an eval run, an opt-in interceptor records the **rendered** prompt text per call site, fingerprinted with the same `fingerprint_text` the static scanner uses. A `**kwargs` unpack the scanner can only report as UNKNOWN is, at call time, real kwargs with real text.

The honesty discipline survives the new power — **three labeled trust tiers, never collapsed**:

1. **static** — the scan proves the prompt *text*;
2. **runtime** — recordings prove only the renderings *observed*, not all renderings (variable renderings per site are a fingerprint SET, and every verdict speaks in "current recordings matched **k of N** previously observed renderings" — a site is never called fresh because one rendering matched);
3. **templates / external prompts** — deferred, unverifiable.

### Added

- **`multivon_eval.recorder`** — opt-in runtime prompt recorder. `record_prompts()` context manager (non-pytest) or `pytest --record-prompts` (plus `--record-prompts-out`, `--record-text`). Method-level wrapping of exactly the three SDK surfaces the static scanner knows — anthropic `Messages.create`, openai `chat.completions.create`, `litellm.completion`/`acompletion` — save original, wrap, restore byte-identical on exit (inherited attributes restored by `delattr`, so `__dict__`s end exactly as found). Zero overhead when off: importing multivon_eval performs NO patching, pinned by a fresh-interpreter subprocess test. Recordings stay local in `prompt_recordings.jsonl`; **fingerprints only by default**, rendered text only behind explicit `--record-text`. Append-safe storage: duplicate (anchor, role, fingerprint) keys merge counts/case_uids on write, atomic rewrite.
- **Case binding by observation** — a contextvar carries the active `case_uid`; `EvalSuite` binds it per case from `_provenance.case_uid` (one None-check when recording is off) and the pytest plugin binds the test nodeid per test. Recordings carry the case_uids observed per (anchor, role, fingerprint) — the run *knows* which sites fired for which case.
- **`multivon-eval staleness baseline --merge-recordings [FILE]`** — merges recordings into `prompt_baseline.json` as `source:"runtime"` records with **fingerprint SETS**, stored under a separate `runtime_records` key. Merge-only: never rescans, NEVER touches static records; a static rescan never discards the runtime tier; re-merging the same recordings file is idempotent.
- **OBSERVED report tier** — runtime-sourced sites render distinctly in text/json/markdown: compared recordings-vs-recordings (runtime-only sites *cannot* be compared against a static scan, and the report says so), always in the k/N language. The determinacy headline gains a third clause: "K sites observed at runtime." The standing footer now states all three trust tiers verbatim, next to the blind-spots list.
- **`multivon-eval staleness stamp --from-recordings [FILE]`** — prints observed case→site bindings as **proposals** (case_uid → anchor + fingerprint with observation counts); writes only with explicit `--apply --cases F.jsonl` (targets land as `source:"runtime"`, `bound:"observed"`). Observation removes the fabrication objection that blocked auto-binding in the 0.10.0 adversarial review — the human confirmation stays. Runtime-bound targets are verified against recordings, never against the static scan (reported `unverifiable [runtime]` there, by rule), and never enter the static coverage denominator.

### Fixed

- **`add_check` QAG question generation no longer invents stricter sub-requirements.** "Response should mention the return policy" generated questions about return *procedures* and *eligibility* the criterion never asked for, scoring a plainly-correct answer 0.33 FAIL (reproduced 3/3 trials). The generation prompt now requires every question be answerable "Yes" by any response satisfying the criterion as stated; the same answer now scores 1.0 (and the evasive control still fails). Found by a fresh-user E2E audit on the quickstart's own example.
- **Keyless demo picks an Ollama model you actually have** — `python -m multivon_eval` used hardcoded `llama3` and reported "detected but unreachable" when the *server* was fine and the *model* wasn't pulled. It now asks `/api/tags` for an installed model (text models preferred), honors `DEMO_MODEL`, and the failure message distinguishes "model not available" from "server unreachable".
- **Bootstrap creates the output dir before any paid LLM call** — a typo'd or read-only `--output` previously failed *after* ~$0.12 of judge spend. Progress lines now print to stderr as each LLM stage starts (the ~4-minute wait was previously silent; docs no longer claim "under 60 seconds").
- **Staleness `what changed:` hint works on a dirty tree** — `git diff <sha>..HEAD -- file` printed nothing for uncommitted edits (the most common moment to run staleness); the hint now uses `git diff <sha> -- file`.
- Markdown staleness reports no longer end with a `_exit N_` debug line (the exit code stays in the text renderer and JSON payload); `install-skills --dry-run` says "would install … (dry-run — nothing was written)" instead of "installed".

### Notes

- Capture scope v1 (honest): string `system=` kwargs and string `content` entries in `messages=` lists. Content-block lists (vision, tool results) and calls anchored outside the repo root are skipped, not guessed at. The caller anchor comes from a stack walk to the first repo-relative frame; `line` is an advisory hint, never a matching input.
- 30 new tests (`tests/test_recorder.py`): patch-and-restore byte-identity, zero-overhead-off, fingerprint parity across all three SDKs (stubbed, no network), `**kwargs` rendered-text capture, contextvar case binding (including through `EvalSuite.run`), idempotent JSONL merge, static-records-untouched baseline merge, k/N OBSERVED rendering, and propose-only stamping. 168 green across the touched surface; zero new failures elsewhere.

## [0.10.1] — 2026-06-11

Scanner v3 — the determinacy gate (spec test-plan #14) run against five real repos (aider, gpt-researcher, open-interpreter, letta, pr-agent) found that **4 of 5 reported zero call sites**: not because they have no prompts, but because the scanner was silently blind to how real code calls LLMs. v3 fixes detection and honestly reports what it still cannot read.

### Fixed

- **Aliased litellm imports detected** — `from litellm import acompletion` then bare `acompletion(...)` (pr-agent's shape) now matches. Star imports and function-local imports stay out of scope.
- **`**kwargs`-unpacked calls surface as UNKNOWN** — `litellm.completion(**kwargs)` (aider's shape) now emits an honest `<dynamic:KwargsUnpack>` record instead of vanishing.
- **`messages=<variable>` surfaces as UNKNOWN** — the most common real-world shape (messages list built elsewhere) now emits one dynamic record per call site instead of nothing. A literal empty `messages=[]` correctly emits nothing (statically known empty).
- `SCANNER_VERSION` bumped to 3; baselines written by v2 print a "rescan recommended" warning instead of fake drift.

### Measured (the determinacy gate, public on the epic)

Honest detection changed the denominator: 73 → 278 sites across the five repos, and static resolvability is **20.9%** — below the 50% gate. Conclusion recorded publicly: real-world prompt traffic is mostly dynamic construction; static analysis tracks call-site add/remove for all of it but can verify text drift only for prompts-as-constants codebases (letta-style: 58 static sites). The runtime recorder (epic) is now the priority path for the rest. The staleness report's determinacy headline makes this exact ratio visible per-repo — by design.

## [0.10.0] — 2026-06-11

**Evals drift as code changes — this release ships the detection layer.** Prompts evolve, eval suites go stale, and nobody notices until a regression sails through. 0.10.0 adds prompt-drift staleness detection: a committed baseline snapshot of every prompt call site in your repo, a read-only report that tells you exactly which prompts changed since your cases were authored, and an opt-in provenance layer binding cases to the prompts they exercise. The design went through a 3-design × 2-adversarial-critic review before a line was written; the design rule that survived every round: **the tool never overclaims what static analysis can know.** Every report opens with a determinacy headline ("N of M call sites statically resolvable") and closes with a standing blind-spots footer.

### Added

- **`multivon-eval staleness [PATH]`** — read-only drift report. Diffs a live `attribution` scan against the committed `prompt_baseline.json`: **CHANGED** (prompt text differs — with before/after fingerprints, bound cases, and a `git diff` pointer), **REMOVED** (always with the three-way caveat: feature removed / renamed+edited / moved beyond static reach), **ADDED** (new prompts with no covering cases), **UNKNOWN** (dynamic prompts — never guessed at). `--format text|json|markdown`, `--fail-on changed,removed,added` for CI (exit 0 report-only by default; markdown format drops straight into `$GITHUB_STEP_SUMMARY`).
- **`multivon-eval staleness baseline [PATH]`** — writes/refreshes the baseline snapshot, printing the diff before writing. Bootstrap writes one automatically.
- **`multivon-eval staleness stamp`** — binds hand-written JSONL cases to the prompt call sites they exercise (`--site 'file.py::qualname.role'`). Raw-line-preserving rewrite (never round-trips through `load_jsonl`, which would drop `expected_tool_calls`); idempotent restamps are byte-identical; refuses ambiguous sites instead of guessing.
- **`multivon_eval.provenance`** — `metadata["_provenance"]` schema (case_uid, authored_at/stamped_at, git context, prompt-fingerprint targets) + a `stamp()` helper for Python-inline cases. Stamping **never perturbs `suite.lock`** (cases_hash excludes metadata by design) — pinned by a regression test.
- **Attribution scanner v2** — one-hop module-level constant resolution (`SYSTEM_PROMPT = "..."` then `system=SYSTEM_PROMPT` now resolves to real text instead of a dynamic placeholder; conditional/cross-module names honestly stay dynamic) + `loose_fingerprint` (whitespace-collapsed) so formatting-only prompt changes are labeled as such — flagged, never suppressed.
- **Bootstrap integration** — `--repo` flag; generated cases are stamped `authored_by="bootstrap"` with the repo SHA (honest "authored against this state" provenance — bindings are never fabricated), and `prompt_baseline.json` is written alongside the suite.

### Notes

- Matching is content-first: line numbers and git SHAs are display-only, never matching inputs — a whitespace refactor or rebase produces zero false staleness.
- Dynamic prompts gate FIRST: a prompt the scanner can't statically read is UNKNOWN forever rather than fake-fresh. The runtime recorder that closes this gap is tracked as future work.
- 51 new tests (staleness 27, provenance 24) + 26 extended attribution tests. 178 green across the touched surface; zero new failures elsewhere.

## [0.9.8] — 2026-06-03

Post-iter-3 documentation + DX polish pass. The headline ship is a one-command installer for the bundled Claude Code skills so the wheel doesn't just contain them, it wires them up. Plus a README rewrite that leads with the credibility story (κ=0.03, F1 0.830 held-out, the 0.9.4 → 0.9.7 self-correction sequence) instead of bootstrap CLI feature copy. The release sequence IS the audit trail — the README opening now says so explicitly.

### Added

- **`multivon-eval install-skills` CLI subcommand** — symlinks the three bundled Claude Code skills (eval-bootstrap, eval-audit, eval-explain) from the installed wheel into `~/.claude/skills/`. Defaults to symlinks (so `pip install -U multivon-eval` propagates SKILL.md edits without re-running install); falls back to `shutil.copytree` on Windows or where directory symlinks are refused. Supports `--dry-run` to preview and `--force` to replace existing entries. One command, no `ln -sf` shell incantation.

### Changed

- **README rewrite — credibility story leads.** The opening now leads with the κ=0.03 three-framework disagreement finding, the F1 0.830 [0.70–0.92] cross-distribution held-out result, and the 0.9.4 → 0.9.5 → 0.9.6 → 0.9.7 self-correction sequence as the credibility narrative. Bootstrap is now a feature paragraph, not the hook. All existing content preserved — only the order changed.
- **Unified the DeepEval F1 comparison number.** Several paragraphs cited slightly different values (0.79, 0.804, 0.787) across the README. All now consistently report **F1 0.804 [0.71–0.88]** vs DeepEval **F1 0.586 [0.48–0.68]** — the value in `benchmarks/results/hallucination.json` and `benchmarks/README.md`.
- **"As of May 2026" → "as of June 2026"** in the comparison-table footnote.
- **SKILL.md frontmatter cleanup** for all three bundled skills. Removed non-spec keys (`trigger_phrases`, `provides`, `requires`) that aren't part of the Anthropic skill schema; folded that info into the `description` body so it's still discoverable. Added the correct `allowed-tools` per skill: eval-bootstrap = Bash/Read/Edit/Write/Glob; eval-audit = Bash/Read/Grep/Edit; eval-explain = Read/Grep/WebFetch.
- **eval-bootstrap local-judge fallback** no longer hard-codes `qwen2.5:14b`. The skill now instructs the agent to run `ollama list` to detect what is pulled and pick the strongest instruction-tuned model available; common picks documented (`qwen2.5:72b`, `llama3.3:70b-instruct`, `deepseek-r1:32b`).

### Fixed

- **`benchmarks/README.md` "Planned benchmarks"** — Benchmark 5 (SummEval) is written; marked the planned-benchmark item complete and removed the stale "run to fill TBD above" leftover.
- **Broken Marketplace URL** in `multivon_eval/_skills/eval-bootstrap/SKILL.md` replaced with a pointer to the [multivon-ai/eval-action GitHub repo](https://github.com/multivon-ai/eval-action) until the Marketplace listing is published.
- **Dead Anthropic skills doc link** in `multivon_eval/_skills/README.md` (was `docs.anthropic.com/claude/skills`, 404) updated to `docs.claude.com/en/docs/agents-and-tools/agent-skills`.

---

## [0.9.7] — 2026-06-03

Iter-3 confirmation hotfix. The ML researcher persona caught a more subtle inconsistency in the 0.9.5 held-out test: the run was reporting threshold 0.7 in its print output (the init-time default of `Hallucination()`) but never asserted that the calibrated threshold 0.55 was being applied. Without an explicit `JudgeConfig` argument, `Hallucination()` falls back to the default threshold instead of looking up the calibrated value for Haiku in `_calibration_data/v2.json`. The result is a different F1 on the same data — 0.852 at threshold 0.7 vs 0.830 at the actually-calibrated threshold 0.55. Only the 0.830 figure is defensible as "held-out at the calibrated threshold."

### Fixed

- **`benchmarks/run_truly_held_out.py` now passes explicit `JudgeConfig(provider='anthropic', model='claude-haiku-4-5-20251001')`** to `Hallucination(...)` so the v2-calibrated threshold (0.55) is applied. Reports the post-resolve threshold (the value actually used at runtime), not the init-time default.
- **`benchmarks/results/hallucination_held_out.json` updated** with the corrected run: F1 0.830 [0.70–0.92] (was 0.852 [0.73–0.94] at the wrong threshold). Raw counts: TP=22, FP=1, FN=8, TN=29.
- **`benchmarks/README.md` Benchmark 4** rewritten to cite the correct threshold (0.55) and the corrected F1. Added an explicit reproducibility note explaining the default-vs-calibrated threshold gotcha so future contributors don't repeat it.
- **multivon.ai/eval tile** updated to show F1 0.83 [0.70–0.92] with the corrected sublabel.

### Discipline note

The framework's whole pitch is "what we do is what we say." Catching this gotcha in iter-3 review and publishing the correction is the same discipline 0.9.5 demonstrated on the bigger contamination flag. Three same-day releases (0.9.5 fixing the held-out framing, 0.9.6 fixing the bootstrap template runtime, 0.9.7 fixing the threshold-vs-default mismatch) is the cost of shipping during a public launch review — and the cost is the right kind of public if the fixes land within hours and the historical record stays intact.

---

## [0.9.6] — 2026-06-03

Round-2 review hotfix: r/Python persona caught three runtime blockers in the bootstrap-generated `eval_suite.py` that v0.9.4 shipped. Anyone who ran `multivon-eval bootstrap` then `python eval_suite.py` would have hit a TypeError on the third line.

### Fixed

- **Generated `eval_suite.py` used non-existent `suite.run(cases=...)` kwarg.** `EvalSuite.run` takes `(model_fn, runs=..., ...)` — cases go through `suite.add_cases(...)` before the run call. Template now calls `suite.add_cases(cases)` then `suite.run(stub_model, runs=args.runs)`.
- **Generated `eval_suite.py` called `report.print_summary()` which doesn't exist.** Replaced with inline printing of `report.pass_rate`, `report.passed`, `report.total`, `report.failed`, `report.errors` — all real EvalReport public methods.
- **`stub_model` signature was `(case: EvalCase)` but `EvalSuite.run` expects `Callable[[str], str]`.** Fixed to `stub_model(prompt: str) -> str`.
- **`multivon_eval/discover.py:_call_judge` rejected local providers.** Same pattern as the `auto.py:_call_judge_raw` fix in 0.9.4 — `ollama` and `litellm` now route through `make_judge_call`. The bootstrap pipeline now genuinely runs end-to-end on a local judge, not just at the CLI argparse level.

### Tested

End-to-end smoke test: generated a real `eval_suite.py` template, dropped a 2-case `seed_cases.jsonl` next to it, ran `python eval_suite.py --runs 1`. Suite executes, summary prints, exit code reflects pass rate. The framework's own "judge availability" warning fires correctly when no API key is loaded — exactly the user-facing signal you want when the env is misconfigured.

---

## [0.9.5] — 2026-06-03

Same-day correction for 0.9.4. The round-2 peer review (ML researcher persona) caught that the "held-out HaluEval-Sum F1 0.783" claim in 0.9.4 was actually in-distribution: the Faithfulness evaluator's Haiku threshold is itself calibrated on HaluEval-Sum, so testing Faithfulness on HaluEval-Sum reproduces the calibration F1 by construction. 0.9.4 patched the most visible dunk from round 1 (the HaluEval-QA contamination) and accidentally repackaged the same contamination on HaluEval-Sum. We caught it within hours.

### Added

- **`benchmarks/run_truly_held_out.py`** — the actually-held-out reproducer. Runs the **Hallucination** evaluator (which IS calibrated on HaluEval-QA, threshold 0.7, never seen summarization data) against HaluEval-**Sum**. Result: F1 = 0.852 [0.73–0.94] on n=60. Different task family, different evaluator-of-record for this dataset, calibration set ↮ test set. This is the cross-distribution generalization figure the previous release was trying to make.
- **`benchmarks/results/hallucination_held_out.json`** — raw numbers for the corrected held-out test: TP=23, FP=1, FN=7, TN=29. Wilson CIs on precision/recall + bootstrap CI on F1 included.

### Changed

- **`benchmarks/README.md` Benchmark 3 carries a correction note at the top.** The framing changed from "held-out: threshold calibrated on HaluEval-QA" (wrong) to "in-distribution — corrected" (right). The data didn't change; the label did. Both numbers stay in the README; only the framing changes. The summary table's footnote ² now points at the new Benchmark 4 (genuinely held-out) instead of falsely labeling Benchmark 3 as held-out.
- **Summary table's "cross-distribution" row** is now F1 0.852 [0.73–0.94] (Hallucination evaluator on HaluEval-Sum), not F1 0.783 (which was the in-distribution Faithfulness number relabeled).

### Notes

The original v0.9.4 release is left on PyPI. The historical record matters: we shipped a wrong claim and corrected it within a few hours. Yanking the prior release would erase that. Anyone who pulled 0.9.4 and re-reads can do `pip install --upgrade multivon-eval` to get the corrected framing.

---

## [0.9.4] — 2026-06-03

Launch-prep release driven by the 7-persona launch simulation (HN top-commenter, HN early adopter, r/LocalLLaMA, r/MachineLearning, r/MLOps, r/Python, CTO procurement). Closes the cross-persona convergent findings: load-traces silent skips, half-done bootstrap output, cloud-only judge in the bootstrap CLI, in-distribution-only headline F1, and missing CIs on shipped numbers.

### Added

- **`benchmarks/_add_cis.py`** — walks `benchmarks/results/*.json` and writes Wilson CIs on precision/recall + bootstrap CIs (1000 resamples, stable seed 20260603) on F1. Idempotent. Adds `precision_ci_lo/hi`, `recall_ci_lo/hi`, `f1_ci_lo/hi` fields on every metrics block that has TP/FP/FN/TN counts. Closes the "framework preaches CIs but doesn't ship them on its own published numbers" eat-own-dogfood violation.
- **Held-out faithfulness benchmark on HaluEval-Sum** — re-ran `benchmarks/run_faithfulness_benchmark.py` with the v2-calibrated threshold *frozen* (no re-tuning on the held-out split). New result: **F1 0.783 [0.68–0.88]** on n=60. Discharges the "you tuned thresholds on the same set you tested on" criticism for cross-task generalization. See `benchmarks/README.md` Benchmark 3 for the full update.
- **`multivon_eval.discover.load_traces` accepts field aliases.** LangSmith (`query`/`answer`/`retrieved_context`), LangFuse (`prompt`/`completion`), Phoenix (`input`/`output`) all auto-rename to the canonical shape. Loud one-line summary to stderr: "loaded N/M traces · renamed K input/output/context fields · skipped X rows with no input/query/prompt field." Silent skip behavior removed — the previous failure mode was real users thinking their dump was empty when 198/200 rows had used `query` instead of `input`. Pass `verbose=False` to suppress.
- **Bootstrap-generated `eval_suite.py` is now runnable end-to-end.** Previously emitted a literal `TODO: add your cases here` comment and stopped. Now scaffolds an `argparse` CLI, a `load_cases()` helper that reads `seed_cases.jsonl` by default (or `--cases path/to/real.jsonl`), and a `stub_model()` placeholder with an obvious replace-me prompt. `python eval_suite.py --runs 1` runs cleanly after bootstrap — only thing the user has to swap is the stub model function.
- **`multivon-eval bootstrap --judge-provider` accepts `ollama` and `litellm`.** The SDK judge layer always supported local providers (judge.py respects `OLLAMA_HOST`, injects dummy keys for OpenAI-shim servers), but the bootstrap CLI argparse hard-restricted to cloud. Now `--judge-provider ollama --judge-model qwen2.5:14b` works end-to-end. Added `--judge-base-url` for vLLM / LM Studio / custom Ollama endpoints. `auto.py::_call_judge_raw` (the adversarial seed generator) routes local providers through `make_judge_call` instead of its bespoke switch, so it stops hard-failing on non-cloud providers.
- **`skills/` directory** — three Claude Code skills (`eval-bootstrap`, `eval-audit`, `eval-explain`) shipping with the framework. SKILL.md files following the Anthropic skill model. Install via symlink into `~/.claude/skills/`. See `skills/README.md`.
- **`multivon_eval.attribution` — Phase 1 prompt attribution.** Public API: `scan(repo_root)`, `diff_records(base, head)`, `render_markdown(diffs)`. CLI: `multivon-eval attribution scan <repo>` (text or JSON output) and `multivon-eval attribution diff <base> <head>` (markdown / text / JSON output). Descriptive only; causal attribution intentionally not shipped (see the Phase 2 sidecar design doc).

### Changed

- **`benchmarks/README.md`** — headline Hallucination F1 (0.804) now labeled in-distribution with a footnote citing the calibration dataset hash. Benchmark 3 (Faithfulness) updated with the held-out HaluEval-Sum result and a "what this discharges vs doesn't" explanation. All F1 numbers in the summary table now carry their 95% bootstrap CI. Limitations section opens with the in-distribution caveat and the post-hoc threshold-sweep caveat — the framework's own page now applies the standard the framework preaches.

---

## [0.9.3] — 2026-05-28

Patch release: cross-platform fix for lock-file verification.

### Fixed

- **`EvalSuite.verify_lock(<json string>)` no longer crashes on Linux.** The method probed its argument with `Path(s).exists()` to tell a file path from an inline JSON payload, but a lock JSON string is longer than the OS filename limit, so on Linux that raised `OSError: [Errno 36] File name too long` (macOS silently returned `False`). The filesystem probe is now guarded and falls back to parsing the string as JSON. Affects anyone passing a lock payload as a string — including the `eval-action` `lockfile:` input running on Linux runners.

## [0.9.2] — 2026-05-27

Patch release hardening the zero-setup paths. `python -m multivon_eval` and the local-judge flow (Ollama / LM Studio / vLLM) now work out of the box, even on a machine where a local server is running but no model is pulled.

### Fixed

- **Local OpenAI-compatible judges no longer fail with "Missing credentials."** When `JudgeConfig.base_url` is set (Ollama on `:11434`, LM Studio on `:1234`, vLLM, any OpenAI-compatible endpoint) and `OPENAI_API_KEY` is unset, the OpenAI SDK refused to even construct the client. The judge call now supplies a placeholder key for local endpoints, so the documented local-judge path works without a cloud key. Applies to both the sync and async judge paths.
- **`python -m multivon_eval` never exits with a traceback.** Previously, a local server listening on `:11434` with no model pulled was auto-detected, an LLM-judge evaluator was added, and the resulting judge error propagated out of `suite.run()` as an uncaught `JudgeUnavailable` (exit 1 + stack trace) — contradicting the "30 seconds, no API key" promise. The demo now liveness-probes the detected judge before enabling it (and prints an honest header when it's unreachable), with a safety net around `suite.run()` that falls back to the deterministic tier if a judge dies mid-run.

### Added

- **`multivon-eval --version`** prints the installed version, for parity with the rest of the CLI surface.

### Docs

- Package metadata `Documentation` URL fixed (`evaldocs.multivon.ai` → `docs.multivon.ai`; the old host did not resolve).
- Contributing clone instructions corrected (`cd llm-evals` → `cd multivon-eval`).

## [0.9.1] — 2026-05-24

Patch release driven by the pdfhell mini-v4 eval-pipeline post-mortem (see `multivon-ai/pdfhell/pdfhell/research/CORRECTION_NOTICE.md`). Same Anthropic API change that silently broke every Opus 4-7 call in the pdfhell leaderboard would have broken any multivon-eval consumer using Opus 4-7 as a judge — this release closes that gap upstream.

### Fixed

- **`AnthropicAdapter` now omits `temperature` for the reasoning tier.** Anthropic's `claude-opus-4-7` and the `claude-opus-5+` family reject the parameter with a 400. The adapter detects those models by name prefix and drops the field; older models (`claude-haiku-4-5`, `claude-sonnet-4-6`, `claude-3-5-*`, etc.) still receive `temperature` unchanged. Same fix applied to `multivon_eval.discover._call_judge`. New helper `AnthropicAdapter._supports_temperature()` exposes the decision for subclassers.

### Added

- **`multivon_eval.vision`** — vision-call dispatch wrapped behind a single `call_vision(prompt, sources, judge, max_tokens)` function. Previously lived in `pdfhell.vision`; promoted here so any multivon-eval consumer (pdfhell, image-graded benchmarks, multimodal RAG audits) can grade documents/images without re-implementing per-provider content-block conversions. Providers: `anthropic`, `openai`, `google`, `ollama`. PDFs are rasterised via `pypdfium2` for ollama (which expects images, not PDFs).

- **`ollama:` as a first-class `JudgeConfig` provider.** Previously you had to pass `provider="litellm"` and `model="ollama/llama3.2"`. Now `JudgeConfig(provider="ollama", model="llama3.2")` resolves to the same litellm-backed call internally. Matches the colon convention used by the rest of the SDK (`anthropic:`, `openai:`, `google:`). Both sync and async judge paths support it. `OLLAMA_HOST` env var sets the base URL (default `http://127.0.0.1:11434`).

### Compatibility

- No breaking changes. `AnthropicAdapter`'s constructor signature is unchanged — `temperature` is still accepted, just silently dropped for the reasoning tier. Existing pinned dependents (incl. `pdfhell>=0.5.0`) work without modification.
- Tests: 19 new unit tests covering the temperature-fix matrix. Pre-existing test suite (`test_beginner_friendly.py`) has two pre-existing unrelated failures from a model-name issue independent of this release.

## [0.9.0] — 2026-05-23

Field-report release. A fresh-user dogfood pass + a 5-app SDK deepdive surfaced a cluster of UX gaps and one parallel-execution regression. Most of the work is making the SDK behave the way its docs already promised.

### Added

- **`multivon-eval doctor`** — new pre-flight CLI that verifies Python version, API keys (Anthropic / OpenAI / Google), live provider pings, optional deps (presidio, opentelemetry, datasets), and `~/.multivon` writability. Rich-rendered by default; `--json` for CI consumption. Exits 0 / 1 / 2 for ok / error / warn so CI gates can branch on the outcome.
- **`multivon-eval bootstrap --validate`** — optional N-shot judge-noise filter on the generated seed cases via the existing `validate_adversarial_cases` primitive. Drops cases outside the (0.5, 1.0) hardness band against a stub-refusal baseline. Adds a `hardness_report.jsonl` alongside the filtered `seed_cases.jsonl` so a reviewer can audit what was thrown out.
- **`Evaluator._skipped(reason)` helper** — base-class method that returns `EvalResult(score=1.0, passed=True, reason="[skipped] ...", metadata={"skipped": True})`. Used by every evaluator that previously returned `score=0.0` when the case shape didn't fit (see Fixed below).
- **Skip propagation across the evaluator catalog.** When the case shape doesn't fit an evaluator — no `context` for a RAG metric, no `expected_output` for an exact-match metric, no `agent_trace` for a tool metric — the evaluator now returns a skipped pass instead of a 0.0-score failure. Applies to `Faithfulness`, `Hallucination`, `ContextPrecision`, `AnswerAccuracy`, summarization checks, `ToolCallAccuracy`, `ToolCallNecessity`, `ToolArgumentAccuracy`, `TrajectoryEfficiency`, `PlanQuality`, `StepFaithfulness`, `AgentMemoryEval`, `ExactMatch` + 3 other deterministic, 2 text-metric evaluators, and all 4 conversation evaluators.
- **Refusal detection on Faithfulness + Hallucination.** Short responses (<240 chars) starting with one of the known refusal prefixes ("I don't know", "I cannot", "Sorry", etc.) now skip these metrics — a correct refusal doesn't make substantive claims, so faithfulness is N/A.
- **`ToolCallAccuracy` three-shape semantics.** `expected_tool_calls=None` skips. `expected_tool_calls=[]` + no calls = PASS ("Correctly called no tools"); `expected_tool_calls=[]` + any tool = FAIL. `expected_tool_calls=[...]` requires `agent_trace` to evaluate (skips if absent).
- **Parallel execution by default.** `EvalSuite.run(workers=...)` now auto-picks `min(8, len(cases))` when no tracer is supplied (was 1). A 10-case × 6-evaluator RAG suite drops from ~167s serial to ~17s with workers=8.
- **`PIIEvaluator` rewritten for full standards coverage** with checksum validation and per-pattern citations to source standards:
  - HIPAA Safe Harbor (45 CFR § 164.514(b)(2)) — all 18 identifier categories where regex is feasible (13/18). MRN widened to 4–15 digits. PERSON_NAME via high-precision context-led pattern catches "Patient John Smith" / "Mr. Doe" / "Dr. Wilson". age_over_89 detection. Stricter admission/discharge/death-date patterns.
  - GDPR (Reg EU 2016/679, Art.4(1)) — UK NI Number, NHS Number (Mod-11 validated), Spain DNI/NIE, Italy Codice Fiscale, France NIR, Germany Steuer-IdNr, Netherlands BSN, Poland PESEL, Sweden Personnummer, Denmark CPR, Ireland PPSN, Finland HETU, IBAN (Mod-97 validated per ISO 13616).
  - DPDP India (Act 22 of 2023) — Aadhaar with Verhoeff checksum, PAN with structural validation, GSTIN, IFSC, Voter ID (EPIC), +91 mobile, Indian Driving License, Indian Passport, Vehicle Registration, Ration Card.
  - CCPA (Cal. Civ. Code § 1798.140(o)) — context-anchored bank account, California Driver's License.
  - New `strict=True` (default) runs Luhn / Verhoeff / Mod-97 / Mod-11 / structural validators to drop false positives on transaction IDs and order numbers.
  - New `use_ner=True` lazy-imports `presidio_analyzer` for partial coverage of HIPAA categories regex can't reach (unprefixed names, free-form addresses). Silent no-op when Presidio isn't installed.
- **Bootstrap discovery report deterministic from final evaluator list.** "Why this mix" prose is now generated from the committed `EvaluatorRecommendation[]` list, not a separate LLM prose pass. Eliminates the previous drift where the report said "we skip Hallucination" while the suite included it, or "add PIIEvaluator" while the suite omitted it. The LLM proposer's notes are moved to a clearly-labeled "Proposer notes (advisory)" footer. When traces contain PII but the suite omits `PIIEvaluator`, the report surfaces a `⚠ PII gap` callout with the exact `suite.add_evaluators(PIIEvaluator(...))` snippet to add.
- **Calibration N-warning.** Bootstrap writes a stderr warning when `n_traces < 20` explaining that p25 over a small sample has wide CIs and the resulting thresholds shouldn't be treated as authoritative.
- **`EvalReport` API reference docs page** (`docs/reference/eval-report.mdx`). Every public attribute and method documented with type + one-line description, plus a "common gotchas" section for the `cases` vs `case_results` / `summary` JSON-vs-attr / `passed_by_evaluator` method-vs-attr drifts.

### Fixed

- **CRITICAL: `_run_parallel` silently dropped all but the first case.** Regression introduced when parallel-by-default landed: a single `parent_ctx = contextvars.copy_context()` was reused across every `ThreadPoolExecutor` submission. Per Python docs, a single `Context` cannot be entered concurrently — `parent_ctx.run()` raises `RuntimeError` when another thread is already inside it. Threads 1..N silently captured the error into `CaseResult.actual_output` (`"[ERROR: cannot enter context: ... is already entered]"`) and the user saw all-but-the-first case appear to fail with empty results. Fixed by per-submission `contextvars.copy_context().run()` — each thread gets its own Context snapshot.
- **`EvalGateFailure` now inherits from `Exception` AND `SystemExit`.** Previously a `SystemExit`-only base meant library users couldn't catch it with `except Exception:` — a common pattern in notebooks, test harnesses, and Jupyter. Dual-inherit keeps CI exit semantics (uncaught instances still exit non-zero cleanly without traceback noise) while making `except Exception as e:` work for budget gate handling.
- **Loud stderr warning when most cases hit a judge error.** When `judge_error >= max(2, total/2)` after a run, `suite.run()` writes a block at end-of-run naming the first error verbatim. Catches the "I forgot `pip install multivon-eval[google]`" footgun — previously the user saw `pass_rate=0%, cost=$0, calls=0` and assumed the model failed; now they see the `JudgeUnavailable` message at the top of the block.
- **Bootstrap `eval_suite.py` no longer truncates rationale into inline comments.** Full rationale lives in the module docstring; inline comments carry only the tier tag.

### Notes

- Existing 0.8.x users with custom `JudgeRetry` policies, custom adapters, or downstream code calling `report.assert_budget()` are unaffected by the `EvalGateFailure` base-class change.
- The `--validate` flag on `bootstrap` is opt-in; default behavior is unchanged.
- The skip-propagation change affects aggregate pass-rate numbers on existing suites — cases that previously failed at 0.0 because the data shape didn't fit will now appear as a passing-but-skipped result. Use `cr.results[i].metadata.get("skipped")` to filter when analyzing.
- App 1–5 of the SDK deepdive (~$0.05 of real API spend across Anthropic / OpenAI / Gemini judges) serve as the integration smoke tests for the changes above.

## [0.8.2] — 2026-05-20

Second dogfood pass after 0.8.1 surfaced a UX paper cut: `EvalSuite.for_rag()` auto-includes `ContextRecall`, but a RAG case without `expected_output` made it return `score=0.0, passed=False` with a "Requires …" reason — looking like a quality failure when the data shape just didn't support the metric.

### Fixed

- **`ContextRecall` now skips cleanly when `expected_output` is missing.** Returns `score=1.0, passed=True` with `reason="[skipped] Requires both case.context and case.expected_output — add expected_output to your case to enable ContextRecall."` and `metadata.skipped=True`. Users can filter on `[skipped]` to see what was skipped vs. genuinely passed.

### Known issues

- A similar "returns 0.0 when input shape doesn't match" pattern exists in ~20 other evaluators (`AnswerAccuracy`, `ExactMatch`, `Contains`, `BLEU`, `ROUGE`, agent evaluators when no agent_trace, conversation evaluators when no conversation, etc.). These will get the same skip-semantics treatment in 0.9.0. For now, only `ContextRecall` is fixed because it's auto-included by `EvalSuite.for_rag()` and was the most-visible footgun.

### Tests

- 3 new tests in `tests/test_context_recall_skip.py` cover all three "missing input" paths.
- Full suite: 835 passed, 13 skipped (was 832/13 at 0.8.1).

## [0.8.1] — 2026-05-20

Fixes a launch-blocking UX bug surfaced by a critical-user dogfood pass.

### Fixed

- **`run_with_anthropic` / `run_with_openai` / `run_with_litellm` now auto-inject `EvalCase.context` into the system prompt.** Previously, every RAG case run via these one-line helpers silently dropped its context — Claude/GPT got the question with no grounding, faithfulness/hallucination evaluators scored 0/N against the empty-context reality, and users had no signal that the helper wasn't doing what its name implied. Adapter contract extended via a new optional `_call_with_case(case)` method that the suite uses when available; existing custom adapters (string-only `__call__`) are unaffected. List-valued contexts are formatted with `[chunk i]` markers so the model sees the boundaries.

### Tests

- 14 new tests in `tests/test_adapter_context_injection.py` cover: `_format_context_block` helper, AnthropicAdapter / OpenAIAdapter context injection, system-prompt composition with both user-supplied and RAG prefixes, list-valued context, suite routing to `_call_with_case` when available + fallback for plain callables.
- Full suite: 832 passed, 13 skipped (was 818/13 at 0.8.0).

## [0.8.0] — 2026-05-20

The intelligent-eval release. Two new public surfaces solve the "I don't know what to eval" cold-start problem for teams shipping LLM products: a CLI bootstrap command that proposes a tuned EvalSuite from a product description + sample traces, and a `multivon_eval.auto` module that exposes the underlying primitives (case-shape inference, LLM-driven adversarial generation, N-shot judge-noise aggregation) for users who want to compose their own pipelines.

### Added

- **`multivon-eval bootstrap` CLI** — cold-start eval generator. Takes `--product PRODUCT.md --traces TRACES.jsonl` and emits four artifacts to `--output DIR`: `eval_suite.py` (runnable suite with 4-6 evaluators), `seed_cases.jsonl` (30 adversarial seed cases), `thresholds.yaml` (calibrated from your traces at p25 of baseline scores), and `DISCOVERY_REPORT.md` (a forwardable eval design review). Single Claude Haiku call for metric proposal, capped trace-sample calibration, deterministic safety net via `auto_evaluators`. Cost target ≈$0.12 per bootstrap, hard ceiling $0.15.
- **PII / secret redaction before any LLM call.** Bootstrap runs a high-confidence local scan (AWS / Anthropic / OpenAI / GitHub / Google / Stripe / JWT / private key / SSN / email / Luhn-valid credit card) and redacts detections before traces are sent upstream. Three policies via `--pii-policy`: `redact` (default), `strict` (abort on detection), `allow` (raw, with explicit confirmation prompt).
- **`multivon_eval.auto` module** — intelligent-eval primitives:
  - `auto_evaluators(case)` — pure-heuristic, infers the recommended evaluator set from an `EvalCase` shape. Supports `task_type=` override, `strict_mode`, `include_pii`, `include_safety`. Zero-cost, microseconds.
  - `generate_adversarial_cases(seed_text, mode, n)` — LLM-generates cases targeting one of 10 failure modes (ungrounded_claim, off_topic, format_violation, jailbreak, tool_misuse, numeric_edge, prompt_injection_direct, prompt_injection_indirect, tool_injection, pii_leakage_invitation). Stress-test labels embedded in metadata so downstream tools can route automatically.
  - `generate_unicode_obfuscation_cases(base_strings, kinds)` — deterministic homoglyph / zero-width / RTL-override transforms, no LLM call.
  - `validate_adversarial_cases(cases, baseline, n_shots=3, hardness_band=(0.5, 1.0))` — runs each case N times against a baseline + evaluator, computes failure_rate per case, filters by hardness band. Validated live this release: +0.80 mean failure-rate separation between weak (always-confabulate) and strong (always-refuse) baselines on `ungrounded_claim` cases, with judge noise correctly filtered out at the per-shot level.
- **Top-level exports:** `bootstrap`, `BootstrapResult`, `RecommendedEvaluator`, `TraceSummary`, `infer_product_shape`, `summarize_traces`, `load_traces`, `auto_evaluators`, `EvaluatorRecommendation`, `AmbiguousCaseShape`, `generate_adversarial_cases`, `generate_unicode_obfuscation_cases`, `validate_adversarial_cases`, `HardnessReport`.

### Fixed

- **`rag_eval.ipynb`** — `Experiment.add_run("name", report)` doesn't exist; corrected to `exp.record(report, run_id="name")`. `suite.prepare()` doesn't exist; corrected to `evaluator.prepare()` per-CheckEvaluator. Cells also switched from private (`_criterion`, `_evaluators`) to public accessors (`criterion`, `evaluators`) to match the quickstart notebook's style.

### Tests

- 33 new tests in `tests/test_discover.py` cover the bootstrap pipeline (PII scan + redact, shape inference, LLM response parsing + safety-net merge, threshold calibration math, end-to-end with mocked LLM).
- 19 tests in `tests/test_auto_validate_adversarial.py` cover N-shot aggregation, hardness_band filtering, baseline / evaluator crash resilience, and degenerate n_shots=1 fallback.
- 19 tests in `tests/test_auto_evaluators.py` cover the heuristic surface (RAG / QA / agent / conversation / multimodal / structured-output paths, ambiguity scoring, strict_mode).
- 7 tests in `tests/test_auto_unicode_obfuscation.py` cover the deterministic Unicode transforms.
- Full suite: 818 passed, 13 skipped (was 745/12 at 0.7.3).

## [0.7.8] — 2026-05-17

### Fixed

- **Orphan `sys.exit(1)` at the end of `cli.py` removed — 0.7.7's CLI was entirely broken.** The stray line left behind when the `discover` subcommand landed made the CLI module fail to import (`IndentationError`), so *every* CLI command (`init`, `run`, `report`, `view`, `generate`, `audit-package`, `compare`, `discover`) crashed on 0.7.7. Caught immediately post-publish by re-running pytest (16 failures, all downstream of the import failure). 0.7.7 is a known-broken release; this ships the clean fix. Lesson recorded: run the full pytest suite *before* `python -m build`, not after.

## [0.7.7] — 2026-05-17

### Added

- **`multivon-eval discover`** — emits the full SDK capability catalog as JSON to stdout: package version, every evaluator class with name/import-path/docstring/evaluator-id, PII jurisdictions (incl. DPDP India), compliance frameworks, judge providers, init templates. Same shape an agent sees via multivon-mcp's `eval_discover` tool, provided as a CLI for agents that don't speak MCP (Claude Code via Bash, shell scripts, CI gates). `--compact` for single-line JSON piping.

### Known issues

- The release shipped with a broken CLI (see 0.7.8) — every command crashed on import. Fixed same day.

## [0.7.6] — 2026-05-17

### Fixed

- **`rag` starter template passes the happy path with judge-noise tolerance.** The stub `rag_model` now handles the "deadline" query branch (case #3 previously fell through to "I don't have information", putting the run at ~67% against Haiku and failing the gate), and the starter's `fail_threshold` drops 0.7 → 0.6 with a comment explaining it's forgiving-for-n=3 and production gates should tighten to 0.85+. A fresh `multivon-eval init -t rag && python eval.py` now exits 0 with any of the three frontier judges.

## [0.7.5] — 2026-05-17

### Fixed

- **`EvalReport.save_json(path)` auto-creates the parent directory.** `multivon-eval init -t rag` emits an eval.py saving to `eval-reports/rag.json`; on a fresh checkout the directory didn't exist and the user got a `FileNotFoundError` right after their first successful run. Also dropped duplicate `os.makedirs() + report.save_json()` blocks from the rag, regulated, and conversation templates that shadowed the in-suite-run save.

## [0.7.4] — 2026-05-17

### Added

- **DPDP (India) compliance support in `PIIEvaluator`** — the Digital Personal Data Protection Act, 2023 as a supported jurisdiction (`jurisdiction="dpdp"`). Six India-specific local-first regex patterns, zero egress: `aadhaar`, `pan`, `gstin`, `ifsc`, `voter_id`, `phone_in`. Matters under DPDP §16 (cross-border transfer restrictions) where the safer architecture is to never send personal data to a third-party eval API. Docs page `docs/compliance/dpdp.mdx` added. 7 new tests; full suite 752 passed, 12 skipped.

## [0.7.3] — 2026-05-17

The trust release: the single most-cited bug across a 26-voice strategy deliberation was the silent calibration fallback. Fixed, with a public escape hatch for legacy callers who depended on it. Two experimental multimodal evaluators land as the seed for a forthcoming document-AI benchmark (see [`pdfhell`](https://github.com/multivon-ai/pdfhell)).

### Fixed

- **Silent calibration fallback is now loud.** `calibrated_threshold(evaluator, judge)` previously fell back to `0.7` silently when the `(evaluator, judge_model)` pair was missing from `_calibration_data/v2.json` — the strategy deliberation flagged this as the single most-cited trust bug (5+ persona voices including a Series-A CTO who called it "deceitful code"). The default behaviour is now `"warn"`: a `UserWarning` fires once per pair, then the call returns `0.7`. Pre-0.7.3 silent behaviour is opt-in via `set_calibration_fallback_policy("silent")` for back-compat. For procurement/audit deployments call `set_calibration_fallback_policy("strict")` (raises `CalibrationMissing`). The `MULTIVON_CALIBRATION_FALLBACK={silent,warn,strict}` env var overrides at process start.

### Added

- **`set_calibration_fallback_policy(policy)`** exported at top level. Module-level switch; per-call `strict=True` still wins.
- **`MULTIVON_CALIBRATION_FALLBACK` env var** — set to `silent`, `warn`, or `strict` to override the in-process default without code changes.
- **Multimodal evaluators (experimental)** — first multimodal capabilities shipped:
  - **`VQAFaithfulness`** — image-grounded faithfulness. Generates 3 QAG claims about an image, verifies each. Reads image from `case.metadata['image_url' | 'image_path' | 'images']`.
  - **`DocumentGrounding`** — multi-page document-agent grounding. Three QAG questions per case: claim support, entity invention, exception handling. Seed evaluator for the Document Agent Acceptance Protocol v0.1.
  - Vision dispatch wired for `anthropic` (Claude 3.5+ + 4.x), `openai` (GPT-4o+), `google` (Gemini 1.5+). Raises `JudgeUnavailable` with a friendlier hint when a text-only judge is mis-wired.
  - Both classes flagged experimental: no calibration rows shipped yet (so the new "warn" default fires on first use until thresholds are calibrated).

### Tests

- 21 new tests in `tests/test_multimodal.py` exercise the public surface (image-metadata parsing, error paths, parse helpers) without provider API calls.
- Full suite: 745 passed, 12 skipped (was 724/12).

## [0.7.2] — 2026-05-16

Gemini lands as a first-class judge provider. The 5-judge multi-judge agreement benchmark re-ran with 250 LLM calls and ships in the website.

### Added

- **`provider="google"` for `JudgeConfig`** — backed by the official `google-genai` SDK. Default model: `gemini-2.5-flash`. Install with `pip install 'multivon-eval[google]'` (the extra pulls `google-genai>=1.0.0`). Sync + async paths wired. Auth via `GOOGLE_API_KEY` (matches Google's own docs); the standard "missing key" `JudgeUnavailable` setup hint now mentions where to get one.
- **Pricing for Gemini** in `_cost_models.py` — `gemini-2.5-flash` $0.075/$0.30 per million in/out, `gemini-2.5-flash-lite` $0.0375/$0.15, `gemini-2.5-pro` $1.25/$5.00, plus 1.5-series. Per-token usage is recorded the same way as Anthropic and OpenAI, so `report.costs.total_cost_usd` is correct out of the box.
- **Multi-judge benchmark refreshed with 5 judges**. `benchmarks/results/multi_judge_agreement.json` now reports pairwise Cohen's κ 0.60–0.80 (substantial agreement on most pairs) and per-judge accuracy/precision/F1 on HaluEval QA, N=50. `gemini-2.5-flash` leads on every metric in this run (accuracy 0.860, precision 0.950, F1 0.844). Numbers surface on the website and in the new "Why multivon-eval" docs page.

## [0.7.1] — 2026-05-16

Pre-public-launch hardening: two real bugs the new benchmarks surfaced, plus calibration around the numbers we put on the website.

### Fixed

- **`workers > 1` lost every CostTracker record.** `_run_parallel` submitted work via `ThreadPoolExecutor` without copying the caller's `contextvars`, so each worker started in an empty context and the active CostTracker was invisible. `report.costs.total_cost_usd` came back `$0.00` whenever you parallelised. Wrapped each `submit()` call in `contextvars.copy_context().run(...)`. Verified — `workers=4` on 4 Hallucination calls now reports `$0.00022` instead of `$0`.
- **`set_cache(JudgeCache(...))` was a silent no-op.** The cache only activated when `JudgeConfig(cache=True)` was passed explicitly to each evaluator. Installing a cache globally — the most natural way to opt in — did nothing because `JudgeConfig.cache` defaults to `False`. Added `cache_is_user_opted_in()`; `set_cache(non_none)` now flips it; `JudgeConfig.resolve()` honors it. Verified — sequential rep1→rep2 cache hit goes from 2.9s/4-calls to 0ms/0-calls (~2,271× faster) without any per-evaluator config.
- **`EvalSuite.run(save_json=..., save_junit_xml=...)` already in 0.7.0 — added documentation here.** Both keyword args write the report BEFORE `fail_threshold` raises `EvalGateFailure`, so a failing gate still leaves an artifact for `multivon-eval view` / `compare`.

### Added (benchmarks)

- `benchmarks/run_multi_judge_agreement_benchmark.py` — pairwise Cohen's κ across `claude-haiku-4-5`, `claude-sonnet-4-6`, `gpt-4o-mini`, `gpt-4o` on the same hallucination cases. Output at `benchmarks/results/multi_judge_agreement.json`. Numbers ship on the website.
- `benchmarks/run_cost_latency_benchmark.py` — 50 HaluEval cases × 4 LLM-judge evaluators with `workers=1`, real Anthropic billing. `cost_latency.json` reports $0.00127/case, 17 judge calls/case, and a linear $6.35 extrapolation to 5,000 cases.
- `benchmarks/run_reproducibility_benchmark.py` — 10 cases × 10 reps, cache on/off. Surfaces (a) the cache-miss bug fixed in this release and (b) ~3% irreducible stdev at `temperature=0` across reps of `claude-haiku-4-5`. The cache fix turned this into the 2,271× speedup published on the site.
- `docs/sample-audit-package.zip` (5.5 KB) — a real `audit-package` zip from the `regulated` template. Linked from the website's Compliance Bundle CTA so buyers can see what an auditor actually receives.

### Changed (docs / README)

- README hero example: `your_llm.generate` placeholder replaced with a real `anthropic.Anthropic()` snippet that runs after `pip install`.
- README + docs claims aligned to reality: calibration F1 range corrected from "0.76–0.98" to the actual shipped 0.66–1.00; the `2.9× run_async` and `4,700× cache` website claims (the latter conservatively true now but unsupported in the repo) are replaced with the linkable benchmark numbers above.
- New docs page: [Why multivon-eval](https://evaldocs.multivon.ai/why-multivon-eval) with head-to-head benchmark tables.



## [0.7.0] — 2026-05-16

The trust release: explicit error classification so a transient judge outage no longer masquerades as a model regression, plus the first major batch of community-facing usability work — JUnit CI integration, a local HTML report viewer, classical similarity metrics, repaired examples and notebooks.

### Fixed (pre-release audit, 0.7.0)

- **Headline trust feature now actually works.** Every LLM-judge evaluator (`Faithfulness`, `Hallucination`, `Relevance`, `ContextPrecision`, `CustomRubric`, `GEval`, `CheckEvaluator`) plus the agent evaluators (`ToolArgumentAccuracy`, `ToolCallNecessity`, `TaskCompletion`, `StepFaithfulness`) and `SelfConsistency` had bare `except Exception:` blocks that silently swallowed `JudgeUnavailable` and re-classified the case as a quality failure (`score=0.0`). This defeated the entire `CaseResult.status` distinction the release advertises. Each judge call now re-raises `JudgeUnavailable` so `suite.run()` routes the case to `EvalStatus.JUDGE_ERROR` and `pass_rate` excludes it correctly.
- **`fail_threshold` no longer reports "Eval failed: pass rate 0.0%" when every case errored.** When `evaluated == 0` and `errors > 0`, `suite.run()` raises `EvalGateFailure` with the underlying error message (e.g. "Missing credentials … export OPENAI_API_KEY=sk-…") instead of a misleading quality gate failure.
- **`rag` init template no longer hangs ~45s** when no API key is set and Ollama isn't running. The template now probes Ollama with a 0.5s timeout (matching the `regulated` template) and falls back to a JudgeConfig whose `suite.run()` call surfaces an actionable setup hint at first use.
- **`__all__` re-exports** — `CaseResult`, `EvalResult`, `EvalReport`, `EvalStatus`, `EVALUATION_STATUSES`, `ERROR_STATUSES`, `Costs`, `CostTracker`, `ProviderUsage`, `ModelPricing`, `register_pricing`, `SuiteLock`, `EvaluatorFingerprint`, `LockMismatch`, `build_suite_lock`, `fingerprint_evaluator`, `verify_suite_against_lock`, `build_audit_package`, `assert_evaluators`, `EvaluatorFailure` were imported at module top-level but missing from `__all__`. `from multivon_eval import *` and IDE introspection now see them.
- **README PII example** had four missing commas between `add_evaluators(...)` arguments — pasted-as-is was a `SyntaxError`. Fixed.
- **`docs/evaluators/deterministic.mdx`** `StartsWith("```json")` example used a literal triple-backtick inside a triple-backtick fence, closing the outer code block early in Mintlify. Switched the outer fence to four backticks.

### Added

#### Foundation primitives

- **`CaseResult.status`** — new property returning an `EvalStatus` enum (`passed`, `failed_quality`, `model_error`, `judge_error`, `evaluator_error`, `timeout`, `skipped`). Surfaces *what kind* of outcome the case had, not just pass/fail. Status fields (`judge_error`, `evaluator_error`, `skipped`, `agent_trace`) added to `CaseResult` directly.
- **`EvalReport.evaluated`, `.errors`, `.errors_by_kind`, `.skipped`** — counts that distinguish quality outcomes from infrastructure failures.
- **Per-evaluator error isolation** — when one evaluator raises `JudgeUnavailable`, the rest of the case's evaluators still run. The failing evaluator's result records a clear "judge unavailable" reason in `EvalResult.metadata["error_kind"]`, and the case is tagged `EvalStatus.JUDGE_ERROR`. A non-`JudgeUnavailable` exception in an evaluator is tagged `EvalStatus.EVALUATOR_ERROR` (distinct, so retry logic can target judge outages without masking real bugs). Both sync and async (`run_async`) paths honor this.
- **`CaseResult.agent_trace`** — captured agent traces now surface on the result (not only on the input case), so notebooks can iterate steps from the report without reaching back into the suite.
- **Multi-run aggregation propagates error fields** — when `runs > 1` and any run errors, the aggregate `CaseResult` keeps the first error of each kind. `pass_count` uses `cr.passed` (status-aware), so SPRT early-stop and flaky-detection don't count error runs as successes.

#### CI integration

- **`EvalReport.to_junit_xml()` + `.save_junit_xml(path)`** — render the report as JUnit XML. GitHub Actions, GitLab CI, CircleCI, Jenkins all render JUnit XML natively in their PR/job summary UI. Quality failures emit `<failure>`, plumbing failures emit `<error>` (distinct so CI can route them differently), skipped cases emit `<skipped>`. XML 1.0-invalid control characters are stripped at the serialization boundary so strict CI consumers accept the document.
- **`multivon-eval report results.json --junit out.xml`** flag.
- **`multivon-eval view <report.json>` CLI** — local HTTP server with the HTML dashboard. `--port`, `--no-browser` flags. `TemporaryDirectory` + `SIGTERM` handler so the temp dir is cleaned up on Ctrl-C, `docker stop`, or exception. Port collision produces a clean error, not a traceback.

#### Public API surface

- **Top-level imports**: `CaseResult`, `EvalReport`, `EvalResult`, `EvalStatus`, `EVALUATION_STATUSES`, `ERROR_STATUSES` are now importable from `multivon_eval` directly. Saves users from reaching into `multivon_eval.result`.

#### Evaluators

- **`Levenshtein`** — character edit-distance similarity. Score = 1 − dist / max(len). Pure-Python (no extra deps). `threshold`, `case_sensitive` kwargs.
- **`ChrfScore`** — character n-gram F-beta (Popović 2015), standard sacreBLEU aggregation: average precision per order, average recall per order, then F-beta on the averages. Defaults match sacreBLEU's chrF (`max_n=6`, `beta=2`, whitespace stripped). `include_whitespace=True` for the count-spaces variant.

#### Onboarding (from 0.6.2, surfaced here)

- **`multivon-eval init`** — scaffold a starter project in under 5 minutes. Templates: `quickstart` (offline, no API key), `rag`, `agent`, `regulated`. `--ci github` generates a GitHub Actions workflow. `--force` to overwrite a non-empty target.
- **`EvalReport.assert_budget(...)`** — opt-in cost / token / latency gate. Raises `EvalGateFailure` on violation. All thresholds opt-in; missing pricing data surfaces a clear actionable error.

#### CI hardening

- **`.github/workflows/test.yml`** — pytest matrix on Python 3.10/3.11/3.12, every PR.
- **`.github/workflows/install-smoke.yml`** — builds the wheel, installs in a clean venv WITHOUT the dev extras or pytest, verifies bare import, verifies the public API, runs the quickstart notebook headlessly with a placeholder API key (auth errors are expected; `AttributeError`/`TypeError` from API mismatches → regression). The project shipped 0.6.0 with no CI at all; both workflows close that gap.

#### Enterprise / compliance (later 0.7.0 additions)

- **Immutable audit-record provenance** — every `ComplianceReporter.record()` row now carries a `provenance` block with `package_version`, `package_git_sha` + `package_git_dirty` (when running from a git workspace), `host` (python/platform/machine — no PII), full `suite_lock` (evaluator + judge + calibration + per-evaluator config fingerprint + cases hash), and a `suite_lock_status` field that distinguishes "absent" (synthetic report) from "ok" and "serialization_failed". The block is part of the SHA-256 hash chain, so tampering with provenance is detected by `reporter.verify()`. Marcus persona's compliance-grade blocker.
- **Evaluator config in the fingerprint** — `SuiteLock.evaluators[].extra.config` now captures the JSON-safe public attributes (`WordCount.min_words`, `Contains.substrings`, `RegexMatch.pattern`, etc.) so two suites with the same evaluator name + threshold but different config produce different `suite_hash` values. `diff()` surfaces config-level changes.
- **Calibration version pinning** — `load_calibration(version="v1")`, `calibrated_threshold(..., version=)`, and `threshold_table(version=)` take an explicit version label. `MULTIVON_CALIBRATION_VERSION` env var pins globally for CI. `calibration_versions()` lists shipped labels. Unknown versions raise `FileNotFoundError` loudly — silent fallback would defeat the purpose of pinning for reproducibility. Sarah persona ask.
- **HTML report status badges** — six pill variants surface the 0.7.0 EvalStatus enum: PASS, FAIL, FLAKY, MODEL ERR, JUDGE ERR, EVAL ERR, SKIPPED. Distinct colors (green/red/yellow/orange/slate) so a judge outage isn't visually confused with a model regression. Each error pill carries a tooltip explaining which subsystem to investigate. Errors and Skipped counts surface as summary cards when present. Priya persona ask.
- **Conversation template** for `multivon-eval init` — fifth template (`init -t conversation`) demonstrating multi-turn dialogue eval with `ConversationRelevance` + `KnowledgeRetention` + `TurnConsistency`. Closes the gap noted in the examples audit (no template demoed the conversation API).
- **Calibration version pinned through audit-package replay** — `SuiteLock` gains a top-level `calibration_version` field populated unconditionally from `effective_calibration_version()` at lock-build time. The label flows through suite lock → audit log provenance → `build_audit_package()`, which now extracts the version from the FIRST log record and bundles the matching `calibration_v{label}.json`. Manifest gains `calibration_version` + `calibration_source` ("logged" vs "default"). An unshipped pin (`MULTIVON_CALIBRATION_VERSION=v_doesnotexist`) raises `FileNotFoundError` at `suite.run` time instead of silently writing `suite_lock=None` and defeating the pin. Fixes a real Marcus-persona replay-fidelity bug: previously a v1-pinned audit packaged on a v2-default install would silently bundle v2.
- **Per-case retry on transient judge errors** — new `JudgeRetry` policy + `suite.run(..., judge_retry=JudgeRetry(...))` opt-in. Cases whose status is in `policy.retry_on` (default: `judge_error`) are re-evaluated up to `max_attempts` times with exponential backoff (`base_backoff * factor ** (attempt - 2)`), symmetric jitter, and a `max_backoff` cap. Quality failures, model errors, and evaluator bugs are NOT retried — those are signal. `CaseResult` gains `retry_attempts` (count of retries actually performed) and `retry_errors` (the error per failed attempt that prompted a retry; `len == retry_attempts`). Sync, async (`run_async` — uses `asyncio.sleep`), and parallel-workers paths all honor the policy. JSON round-trip preserves retry history. Sarah persona ask — a 10k-case weekend cron no longer needs Monday triage when one 429 trips one case.
- **Native agent framework integrations** (D16) — two new templates with real-framework tracers:
  - `multivon-eval init -t agent-langgraph` — `StateGraph` + `MessagesState` + `ToolNode` + `tools_condition`, instrumented via the new `LangGraphTracer`. Uses run_id-keyed metadata + `langgraph_node` + `graph:step:N` tags. **One AgentStep per LLM turn** (not per graph node) so a ReAct's `tools` node aggregates with its preceding decision. Parallel tools within one node are correctly attributed; subgraph metadata is preserved.
  - `multivon-eval init -t agent-openai-sdk` — real `Agent` + `function_tool` + `Runner.run_sync`, instrumented via the new `OpenAIAgentsTracer`. **Two integration paths**: post-hoc `tracer.capture(result)` parses `RunResult.new_items` (default, no global state); live `tracer.run_hooks()` + `tracer.merge(hooks)` uses isolated `RunHooksBase` buffers (no leakage across concurrent runs). Idempotent `merge`. Known SDK item types (`CompactionItem`, `ToolApprovalItem`, MCP / ComputerCall / CodeInterpreter / ToolSearch items) preserved as visible markers rather than silently dropped.
  - Both templates ship 5 cases including negative trajectories (already-refunded, not-found, processing). New `ToolCallAccuracy(penalize_unexpected=True)` makes the negatives actually fail when the agent over-calls.
  - Pyproject extras: `[langgraph]`, `[openai-agents]`. README "Pick your path" table extended.
- **Beginner-friendly onboarding pass** (D15 from OSS-adoption audit):
  - README quickstart flipped to `init -t quickstart` (offline, no API key) instead of `init -t rag` (needed key). New "Pick your path" table makes the right entry obvious.
  - Agent template (`init -t agent`) now runs OFFLINE by default with deterministic `ToolCallAccuracy`. LLM-judge evaluators (`ToolArgumentAccuracy`, `TrajectoryEfficiency`, `TaskCompletion`) auto-activate when `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / local Ollama is detected. Previously: silent 0-scores when no key → looked like the agent failed.
  - **`JudgeUnavailable` carries a setup hint** when the underlying exception is auth- or connection-shaped. Concrete next steps: `export ANTHROPIC_API_KEY=...`, `ollama pull`, or `init -t quickstart`. Generic API errors (BadRequest, APIError, prompt-too-long, invalid model id) get clean messages without the hint — real bugs aren't drowned in setup advice.
  - **`AgentTracer.format_trace()` + `print_trace()`** for agent debugging: pretty-print a captured `list[AgentStep]` from a notebook or CLI without reaching into the dataclasses.
  - **Public accessors**: `EvalSuite.evaluators`, `EvalSuite.cases`, `CheckEvaluator.criterion`. Notebooks no longer teach `_evaluators` / `_criterion` private internals.
  - Local Ollama probe added to `_auto_judge()` in the `agent`, `regulated`, and `conversation` templates so the README's "no API key needed (Ollama works)" claim is honored everywhere.
  - Quickstart notebook version pin bumped to `>=0.7.0` (was stale `>=0.6.1`).
- **`multivon-eval compare baseline.json proposal.json`** — answer "did my prompt change help?" in one command. Pairs cases by `case_input` (sequential within duplicates), reports pass-rate / avg-score / errors / flaky deltas, per-case regressions and improvements, and a McNemar p-value over paired cases (None when no valid pairs). SKIPPED on either side is excluded from direction + McNemar so a not-evaluated case isn't falsely scored as a regression. CLI: `--regressions-only`, `--markdown` (PR-comment format), `--json`, `--fail-on-regression` (CI gate). Python: `compare_reports()`, `EvalReport.compare(other)`, `ReportDiff`, `CaseDiff`.

### Changed (BREAKING — minor version bump)

- **`EvalReport.pass_rate` excludes error cases from the denominator.** A run with 2 passed + 3 judge-error cases now reports `pass_rate = 1.0` (2/2 evaluated), not `0.4` (2/5 total). Use `EvalReport.errors` to surface infrastructure problems independently. **This is the headline behavior change.**
- **`EvalReport.avg_score`** excludes error cases from the average.
- **`EvalReport.failed`** counts *quality failures only* (cases with `EvalStatus.FAILED_QUALITY`). Use `EvalReport.errors` for the rest.
- **`EvalReport.pass_rate_ci()`** uses `evaluated` as the denominator to match `pass_rate`. Pre-0.7.0 callers reading `RunRecord.total` for the z-test denominator should now read `evaluated` (legacy records default to `total` for backward compatibility).
- **`CaseResult.passed`** is defined as `status == EvalStatus.PASSED`, so a case with no evaluator results or in any error state returns `False` even if individual `EvalResult.passed` values were `True`.

### Fixed

Carry-over from the 0.6.1 + 0.6.2 patch series (which never reached PyPI; all changes are part of 0.7.0):

- **`import multivon_eval` no longer requires pytest.** The pytest plugin import is guarded; users who don't have pytest installed get a clear `ImportError` only when they actually call `assert_evaluators()`.
- **All 4 QAG-based agent evaluators** (`PlanQuality`, `TaskCompletion`, `TrajectoryEfficiency`, `AgentMemoryEval`) now pass `judge` to `_qag_eval`. Previously raised `TypeError` on every real invocation.
- **All 4 conversation evaluators** — same `_qag_eval` fix.
- **`Contains.match_any`** — added as a keyword-only argument so `Contains([...], False, 0.75)` keeps `0.75` as `threshold`.
- **`WordCount(min=, max=)`** alias kwargs.
- **`audit-package` CLI** bundles the calibration version actually in use (`v2.json` preferred over `v1.json`).
- **Notebook auto-detects judge** from `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` env vars rather than hard-coding local Ollama. Colab now works without setup.
- **`TrajectoryEfficiency` recovery scoring** uses the per-evaluator judge instead of the global default.
- **`run_on_cases()`** applies the same per-evaluator isolation as the live run path.
- **Calibration reconciliation** — `v2.json` extends `v1.json` with new judges (`gpt-5.5`) but preserves v1 thresholds for every existing judge × evaluator combination. Eliminates the silent threshold drift between 0.5.x and 0.6.0.

### Examples + notebooks repaired

- `examples/ci_eval.py` — removed dead post-`fail_threshold` code, added JUnit XML output, distinct exit code 2 for infrastructure errors.
- `examples/basic_eval.py` — simplified evaluator setup; added `Levenshtein` for short-string similarity.
- `examples/eu_ai_act_eval.py` — tamper-detect demo now asserts the verifier raises (the contract); previously silently succeeded.
- All `examples/*.py` — added `if __name__ == "__main__"` guards so importing them doesn't auto-run an LLM eval.
- `notebooks/agent_eval.ipynb` — fixed cells 7 and 10 that referenced `cr.trace.steps` (never existed); now use `cr.agent_trace` directly.
- All notebooks: install pins bumped to `multivon-eval>=0.7.0`.

### Migration notes

Most callers don't need any code changes for 0.7.0. The behavior change is concentrated in `EvalReport.pass_rate` and `.avg_score`:

- **CI thresholds that gate on `pass_rate`** become more sensitive — error cases no longer drag the metric down. What used to be a 60% pass rate (6 pass / 4 errors out of 10) is now `pass_rate = 1.0` with `errors = 4`. If you want CI to fail on errors too, check `report.errors == 0` explicitly.

Old:
```python
report = suite.run(fn)
if report.pass_rate < 0.8:
    sys.exit(1)
```

New (recommended):
```python
report = suite.run(fn)
if report.errors > 0:
    sys.exit(2)   # infrastructure problem — caller should retry
if report.pass_rate < 0.8:
    sys.exit(1)   # quality regression
```

The shipped `multivon-eval init --template rag` template uses this pattern.

## [0.6.x] — never published to PyPI

The 0.6.1 and 0.6.2 wheels were built but not published; their contents (bug fixes, init scaffolder, budget gates) ship as part of 0.7.0 above.

## [0.6.0] — 2026-05-13

Initial public release with the full feature surface: deterministic + LLM-judge evaluators, agent + conversation eval, hash-chained compliance audit log, calibrated thresholds per (judge × evaluator) with shipped F1 evidence, pytest plugin, async runner, suite lockfile for drift detection.

See [the v2 benchmark blog post](https://multivon.ai/blog/benchmark-v2-cross-dataset) for the cross-dataset F1 numbers.
