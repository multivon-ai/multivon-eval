# multivon-eval

[![PyPI](https://img.shields.io/pypi/v/multivon-eval.svg)](https://pypi.org/project/multivon-eval)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://pypi.org/project/multivon-eval)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Tests](https://github.com/multivon-ai/multivon-eval/actions/workflows/test.yml/badge.svg)](https://github.com/multivon-ai/multivon-eval/actions/workflows/test.yml)

**Did your AI application get better—or did the measurement change?**

multivon-eval is a Python library for testing LLM applications, RAG systems,
and agents. Define task-specific cases, grade outputs, compare changes, and
inspect quality failures separately from errors and missing evidence.
By default, each run prints its pass rate with a 95% Wilson interval.
`report.compare(other)` returns a diff with a McNemar p-value over the cases
both runs graded, or no p-value when the runs are not comparable.
Runs and reports stay local; LLM graders call the judge provider you configure.
No hosted account is required.

[Documentation](https://docs.multivon.ai/) · [Examples](examples/README.md) ·
[Benchmarks](benchmarks/README.md) · [Changelog](CHANGELOG.md)

**Current release: 0.21.0 (December 27, 2026).** Python 3.10+, Apache 2.0.
[Migration notes](docs/guides/migration-0-19.mdx).

## Start in 30 seconds

```bash
pip install multivon-eval
```

Run this complete example. It needs no API key:

```python
from multivon_eval import EvalCase, EvalSuite, ExactMatch

suite = EvalSuite("capital lookup")
suite.add_cases([
    EvalCase(input="Capital of France?", expected_output="Paris"),
    EvalCase(input="Capital of Japan?", expected_output="Tokyo"),
])
suite.add_evaluators(ExactMatch())

# Replace this fixture with your application: a function from str to str.
answers = {"Capital of France?": "Paris", "Capital of Japan?": "Tokyo"}
report = suite.run(
    answers.__getitem__,
    fail_threshold=1.0,
    save_json="results.json",
    save_html="results.html",
    verbose=False,
)
print(f"{report.passed}/{report.evaluated} passed; {report.errors} errors")
# 2/2 passed; 0 errors
```

Open `results.html` to inspect each verdict. The example verifies a small
lookup fixture; it does not establish the quality of a real AI application.
Start your own suite by [defining task success](docs/guides/task-success.mdx).

## Evidence, review and integrations (added in 0.19.0)

[Case manifests and trial evidence](docs/guides/versioned-evidence.mdx)
support safer comparisons and regrading. Use Hugging Face for dataset operations,
[Inspect for execution](docs/guides/inspect-integration.mdx), and Multivon's
[acceptance policies](docs/guides/acceptance-policies.mdx) for required checks and
task slices. These features were added in 0.19.0 and are in the current release. The
[implementation program](plans/industrial-evaluation.md) tracks unfinished work;
[reuse decisions](plans/reuse-decisions.md) keep the integration boundaries explicit.

The [Label Studio review bridge](docs/guides/review-labels.mdx)
exchanges saved text/trace trials and preserves review disagreements and missing
coverage. [Saved-score calibration](docs/guides/review-calibration.mdx) reuses
scikit-learn and SciPy for development fitting and held-out source analysis.
[OpenTelemetry interoperability](docs/guides/otel-evidence.mdx) grades retained
OTLP traces and emits standard evaluation events through your existing SDK.
[Environment outcome checks](docs/guides/environment-outcomes.mdx) reuse Gymnasium
and independently observed state to catch missing writes, duplicate writes and
forbidden changes. The [failure investigation workflow](docs/guides/failure-investigation.mdx)
connects saved trial comparison to Label Studio review and development regression
cases. The [vision grader audit](docs/evaluators/multimodal.mdx) corrects empty-claim
perfect scores, invalid-judgment handling and Anthropic SDK 1.x compatibility.
[Content-bound media](docs/guides/media-evidence.mdx) connects verified image,
PDF, audio and video inputs to native Inspect logs and W3C verdict references.
[Controlled robustness](docs/guides/controlled-robustness.mdx) validates candidate
oracles and preserves rejected or unknown transformations. Hardness filtering
keeps missing measurements separate from model failures.
[Experimental world-model evaluation](docs/guides/world-models.mdx) binds numeric
state forecasts to native environment transitions and tests action effects,
uncertainty and actual planning outcomes. Its tested scope is fully observed
state-space models, not video generation or real robots.
These experimental interfaces ship in 0.19.0 with their documented scope limits.

## A real workflow example

The [document-to-ledger study](benchmarks/industrial/DOCUMENT_RESULTS.md) reuses
CORD receipts, pdfhell generators and Inspect execution. Models write to SQLite;
independent checks verify the saved state. Both models fail the frozen policy
on 39 held-out source documents. The report separates wrong amounts, missing
posts, transcription-only mismatches and integration errors, with raw-log hashes,
cost accounting and a reproducible protocol. It is a sandbox study, not proof
of production readiness or a new dataset.

The [execution-control study](benchmarks/industrial/EXECUTION_CONTROLS_VALIDATION.md)
shows why a successful text reply can coexist with an unfinished task: native
Inspect limits stop six local writes, and independent SQLite checks catch the
missing commits. A completed control verifies the positive path.

The [full TAT-QA financial study](benchmarks/industrial/results/tatqa-financial-2026-09-17/README.md)
tests 1,663 released test questions with the official scorer. Requiring Claude
Sonnet 5 to emit answer and evidence locations together reduced exact match from
74.74% to 72.22% and F1 from 82.76% to 79.96%; both paired context-bootstrap
intervals exclude zero. The joint record also cost 41.70% more. The result argues
for testing answer generation and evidence binding as separate stages, with
missing support remaining indeterminate. It is not a SoTA or customer-validity
claim.

## Why use it

| Need | Available today |
|---|---|
| Catch regressions | Deterministic checks, LLM graders, and saved baseline/proposal comparisons. |
| Detect missing evidence | Separate quality failures, model/judge errors, and skipped checks. Active quality gates block errors and skipped coverage by default. |
| Check the graders | Validate reference answers, measure agreement with reviewed labels, and inspect grader reasons. |
| Measure variability | Repeated trials, flakiness, pass@k/pass^k, and confidence intervals with documented assumptions. |
| Keep results portable | Local JSON, HTML, CSV, JUnit, and optional audit artifacts. |

## Pick your path

| Task | Starting point |
|---|---|
| First offline suite | `multivon-eval init -t quickstart -d my-eval` |
| RAG / question answering | `multivon-eval init -t rag` |
| Agent tool use | `multivon-eval init -t agent` |
| LangGraph agent | `multivon-eval init -t agent-langgraph` |
| OpenAI Agents SDK agent | `multivon-eval init -t agent-openai-sdk` |
| Multi-turn conversations | `multivon-eval init -t conversation` |
| Existing logs | [Score recorded outputs](https://docs.multivon.ai/guides/score-logged-outputs) |
| Unsure what to measure | [Bootstrap a starter suite](https://docs.multivon.ai/guides/bootstrap) |

Bootstrap suggests evaluators and synthetic cases. Its p25 threshold suggestions
are provisional score summaries, not calibration against human acceptance labels.
Review them before using them as release criteria.

## Add an LLM judge

Use deterministic checks for exact requirements and judges for qualities that
need interpretation. Install the relevant provider SDK and set its API key;
configure a local judge if you want to avoid hosted calls.

```python
from multivon_eval import EvalCase, EvalSuite, Faithfulness, JudgeConfig, configure

configure(JudgeConfig(provider="anthropic", model="claude-haiku-4-5"))
suite = EvalSuite("policy answers")
suite.add_cases([EvalCase(
    input="What is the refund window?",
    context="Refunds are available within 30 days of purchase.",
)])
suite.add_evaluators(Faithfulness())

# your_app(prompt) must call your application, including its retrieval step.
report = suite.run(your_app, fail_threshold=0.90, save_json="policy-results.json")
```

Judge providers include Anthropic, OpenAI, Google, Ollama, and LiteLLM;
OpenAI-compatible endpoints support local servers. See
[judge configuration](https://docs.multivon.ai/evaluators/llm-judge) for setup,
historical threshold packs, and the current temperature-forwarding limitation.
A judge score is an estimate to validate on your task, not ground truth.

## Evaluators — 44 across 7 tiers

| Family | Examples | Judge calls? |
|---|---|---|
| Deterministic | `ExactMatch`, `Contains`, `JSONSchemaEval`, `BLEU`, `ROUGE`, `Latency` | No |
| LLM judge | `Faithfulness`, `Hallucination`, `Relevance`, `AnswerAccuracy`, `GEval` | Yes |
| Agent trace | `ToolCallAccuracy`, `ToolArgumentAccuracy`, `TaskCompletion` | Some |
| Conversation | `KnowledgeRetention`, `ConversationCompleteness`, `TurnConsistency` | Yes |
| Compliance checks | `PIIEvaluator`, `SchemaEvaluator` | No |
| Multimodal | `VQAFaithfulness`, `DocumentGrounding` (experimental) | Yes |
| Consistency | `SelfConsistency` | Yes |

[Browse the evaluator reference](https://docs.multivon.ai/evaluators/deterministic).
For tool expectations, `None` means unspecified, `[]` means no calls expected,
and `require_order=True` checks an **ordered subsequence**. A matching trace
alone does not prove the task changed external state correctly.

## Use it in CI

`fail_threshold` checks absolute quality. In 0.17.0, an active gate returns:

| Exit | Meaning |
|---|---|
| `0` | The configured gate passed. |
| `1` | Completed measurements failed the quality threshold. |
| `2` | Evidence is indeterminate: errors, empty runs, or skipped coverage. |

Set `max_error_rate=` explicitly to allow an error budget. Pass `save_json=`,
`save_html=`, or `save_junit_xml=` into `suite.run()` so reports are written
**before** a failing gate raises.

For a saved baseline/proposal comparison:

```bash
multivon-eval compare baseline.json proposal.json --fail-on-regression
```

This also blocks incomplete or unmatched comparisons. It flags case regressions
without waiting for statistical significance; no detected regression is not
proof of equivalence. See [CI/CD](https://docs.multivon.ai/guides/ci-cd) and
[statistical assumptions](https://docs.multivon.ai/guides/statistical-rigor).

## Evidence and limitations

The repository publishes [benchmark scripts and historical results](benchmarks/README.md).
The [first full RAGChecker judge study](benchmarks/industrial/results/ragchecker-judges-2026-09-17/README.md)
measures current `AnswerAccuracy` at Pearson **0.499** against overall human
preference on 280 cases (95% case-bootstrap interval **0.413–0.572**).
It does not establish an advantage over a same-model direct judge: the paired
interval includes zero, and the ranking reverses under a post-hoc formatting
check. QAG used four calls per response versus one for the direct judge.

The [TAT-QA evidence-record study](benchmarks/industrial/results/tatqa-financial-2026-09-17/README.md)
is a separate answer-workflow measurement. Its negative result shows that
structured evidence requirements can reduce answer quality even when location
syntax is usually valid. Public labels, a mutable model alias and annotation
location ambiguity prevent a leaderboard or generalization claim.

One cross-task measurement reported F1 **0.830** on 60 HaluEval summarization
outputs from 30 source examples, using a QA-selected threshold. It is a small,
maintainer-run result with generated hallucination labels; it does not establish
state-of-the-art accuracy. Historical live benchmarks have not been rerun after
the 0.17.0 grader changes.

Confidence intervals do not correct biased labels, correlated cases, or grader
mistakes. Validate your success criteria and inspect errors, skips, and important
task slices. Optional compliance reports organize evidence; they do not certify
legal compliance.

A case with one measured check and another skipped check still counts as evaluated.
The built-in gate blocks wholly skipped cases; enforce per-check coverage separately
when every evaluator is required.

## Useful commands

```bash
multivon-eval validate eval.py                 # check reference outputs against graders
multivon-eval view --dir runs/                 # browse saved reports
multivon-eval bootstrap --product PRODUCT.md --traces TRACES.jsonl
multivon-eval generate --from docs/faq.md --n 20
multivon-eval assess traces.jsonl              # inspect input quality locally
multivon-eval staleness .                      # inspect prompt/case drift
multivon-eval doctor --no-ping --json          # check configuration offline
```

`doctor` exits 0 when clean, 2 when it finds warnings, and 1 when it finds an error.
Use `multivon-eval --help` for all commands.

## Current release: 0.21.0

0.21.0 is mostly a correctness release. Anthropic judges failed on every call
with the `anthropic` SDK 2.x, which a fresh install pulls in; they now send no
sampling parameters, which SDK 2.x accepts. `suite.run_pairwise()` reports no longer name a
winner unless the sign test is significant; before, 3 wins to 1 printed model A
as the verdict at p = 0.617 (the exact sign test now used gives 0.625), and
`PairwiseReport.p_value()` returns `None` when no pair was decided, so code that
formats or compares it must handle `None`. A pairwise judge call that fails
is now counted in `PairwiseReport.errors` instead of as a tie, and a reply is
read from its whole first line, not its first letter ("ANSWER: B" used to
count for A); a first line such as "B is better" now counts as an error, not
a verdict. The
Wilson lower bound at zero passes is now exactly 0, and the upper bound at all
passes exactly 1. `bayesian_interval` above 100 cases now uses exact Beta
quantiles instead of a normal approximation, which was too narrow near 0 and 1
(0 of 101 gave an upper bound of 0.0286; the exact value is 0.0355). Distinct generated non-Latin cases are no longer dropped
as duplicates. Five docstrings that gave wrong numbers or advice are corrected
(`runs_needed`, `min_detectable_effect`, `benjamini_hochberg`,
`bootstrap_interval`, `gate_hardness`), and `runs_needed` now rejects a target pass rate above 1.
New: `clopper_pearson_interval`, an exact interval with one-sided bounds.
Vision calls and Google thinking tokens now count toward the cost tracker, and
`multivon-eval init` templates use a model your Ollama has pulled instead of
assuming llama3. A vision call whose reply has no text now raises instead of
returning "", and `multivon-eval doctor` says when no judge is reachable.
Case generation no longer replaces a judge temperature of 0 with 0.7 on OpenAI
chat models and on Claude models that accept a temperature. Bedrock ids for
Claude 4.7 and later (`us.anthropic.claude-sonnet-5-5`) no longer get a
`temperature` on the `anthropic` SDK 0.x and 1.x, which those models reject.
With a local OpenAI-compatible judge (`base_url` set, as the Ollama template
does), case generation and `discover` now call that server instead of
api.openai.com.
Small-suite warnings print the minimum detectable change in percentage points
and name the baseline pass rate each figure assumes.

See the [changelog](CHANGELOG.md) for each change and the 0.20.0 notes.
Earlier notes: [migration to 0.19](docs/guides/migration-0-19.mdx) and the [worked document study](benchmarks/industrial/DOCUMENT_RESULTS.md).
This release does not establish complete
provider capture, opaque callback compatibility, customer validation or SoTA accuracy.

[Strict agent judgment evidence](docs/evaluators/agent.mdx) and
[declared grader dependencies and native provider evidence](docs/guides/versioned-evidence.mdx)
ship in 0.19.0.
Instrumented SDK calls retain request attempts and complete native usage fields;
an optional SQLite journal preserves dispatched attempts after process death.
Unobserved transports, streaming usage and missing responses stay explicit gaps.
The [accounting workflow](docs/guides/provider-accounting.mdx) reuses
LiteLLM pricing and rejects incomplete provider budget evidence. Recorded judge
subtotals do not establish a complete run cost.
Target/runner snapshots and `declare_target` expose intended interventions and
observed changes during execution; regrading preserves original target evidence.
[Execution controls](docs/guides/inspect-integration.mdx#execution-limits-and-completion-evidence-development)
reuse native Inspect limits and retain stop reasons. Saved-output regrading cannot
erase an undeclared stop or invalidation; bounded-task acceptance requires an
explicit policy and outcome checks. Native async cancellation drains owned tasks,
with synchronous worker-thread limits documented.
[Declared Inspect tasks](docs/guides/inspect-integration.mdx#retry-compatibility-development)
bind retry compatibility to task inputs, grader settings and dependency revisions.
The native retry study includes a changed-rule control where preserved scores look
perfect while fresh grading rejects the task; mixed evidence cannot pass acceptance.
Agent judge failures remain missing measurements; opaque grader callback contracts and
observed dependency drift block verified comparisons. These capabilities do not
establish judge accuracy or complete provider accounting.

## Related tools and contributing

Use [pdfhell](https://github.com/multivon-ai/pdfhell) for adversarial document
fixtures, [multivon-mcp](https://github.com/multivon-ai/multivon-mcp) for MCP access,
and [eval-action](https://github.com/multivon-ai/eval-action) for GitHub workflows.
The library can sit alongside your existing tracing system.

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for
setup and testing, and [extension contracts](docs/guides/extensions-and-compatibility.mdx)
for custom graders, native environment integrations, report migration and tested
dependency combinations. Apache 2.0 — [Multivon](https://multivon.ai).

Research direction: [regulated enterprise workflows and moat](plans/regulated-enterprise-study.md),
with [public benchmarks for verifier quality](plans/sota-benchmark-program.md).
The [first RAGChecker baseline reproduction](benchmarks/industrial/results/ragchecker-meta-2026-09-17/README.md)
matches published correlations on 280 cases using released predictions and the
unchanged upstream scorer. Our subsequent same-model study above establishes an
initial measurement, not a SoTA claim on those evaluator benchmarks.
