"""What multivon-mcp, pdfhell and eval-action use from multivon-eval.

Those three packages install against the newest multivon-eval, so removing or
renaming anything listed here breaks a released satellite. Each entry names
the file that uses it (paths in the satellite repos, checked 2026-12-18).
If a change here is intended, release the satellite first, then update this
list in the same PR as the change.
"""
from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures" / "reports"

# (module, attribute, user file)
SYMBOLS = [
    # multivon-mcp
    ("multivon_eval", "EvalCase", "multivon_mcp/tools/*.py"),
    ("multivon_eval", "JudgeConfig", "multivon_mcp/tools/*.py"),
    ("multivon_eval", "PIIEvaluator", "multivon_mcp/tools/compliance_tools.py"),
    ("multivon_eval", "SchemaEvaluator", "multivon_mcp/tools/compliance_tools.py"),
    ("multivon_eval", "Faithfulness", "multivon_mcp/tools/eval_tools.py"),
    ("multivon_eval", "Hallucination", "multivon_mcp/tools/eval_tools.py"),
    ("multivon_eval", "Relevance", "multivon_mcp/tools/eval_tools.py"),
    ("multivon_eval", "ToolCallAccuracy", "multivon_mcp/tools/eval_tools.py"),
    ("multivon_eval", "AnswerAccuracy", "multivon_mcp/tools/eval_tools.py"),
    ("multivon_eval", "GEval", "multivon_mcp/tools/flexible_tools.py"),
    ("multivon_eval", "CustomRubric", "multivon_mcp/tools/flexible_tools.py"),
    ("multivon_eval", "VQAFaithfulness", "multivon_mcp/tools/multimodal_tools.py"),
    ("multivon_eval", "DocumentGrounding", "multivon_mcp/tools/multimodal_tools.py"),
    ("multivon_eval", "ContextPrecision", "multivon_mcp/tools/rag_tools.py"),
    ("multivon_eval", "ContextRecall", "multivon_mcp/tools/rag_tools.py"),
    ("multivon_eval", "Toxicity", "multivon_mcp/tools/safety_tools.py"),
    ("multivon_eval", "Bias", "multivon_mcp/tools/safety_tools.py"),
    ("multivon_eval", "AcceptancePolicy", "multivon_mcp/tools/compare_tools.py"),
    ("multivon_eval", "EvalReport", "multivon_mcp/tools/compare_tools.py"),
    ("multivon_eval", "__version__", "multivon_mcp/tools/discover_tools.py"),
    ("multivon_eval.result", "EvalReport", "multivon_mcp/tools/compare_tools.py"),
    ("multivon_eval.compare", "compare_reports", "multivon_mcp/tools/compare_tools.py"),
    ("multivon_eval.calibration", "load_calibration", "multivon_mcp/tools/discover_tools.py"),
    ("multivon_eval.evaluators.base", "Evaluator", "multivon_mcp/tools/discover_tools.py"),
    ("multivon_eval.generate", "generate_from_text", "multivon_mcp/tools/generate_tools.py"),
    ("multivon_eval.case", "AgentStep", "multivon_mcp/tools/trace_tools.py"),
    ("multivon_eval.case", "ToolCall", "multivon_mcp/tools/trace_tools.py"),
    ("multivon_eval.integrations.openai_agents", "_items_to_steps",
     "multivon_mcp/tools/trace_tools.py"),
    # pdfhell
    ("multivon_eval", "JudgeConfig", "pdfhell/runner.py"),
    ("multivon_eval.exceptions", "JudgeUnavailable", "pdfhell/vision.py"),
    ("multivon_eval.vision", "call_vision", "pdfhell/vision.py"),
    ("multivon_eval.vision", "_is_vision_capable", "pdfhell/vision.py"),
    ("multivon_eval.vision", "_image_to_data_uri", "pdfhell/vision.py"),
    ("multivon_eval.vision", "_anthropic_call", "pdfhell/vision.py"),
    ("multivon_eval.vision", "_openai_call", "pdfhell/vision.py"),
    ("multivon_eval.vision", "_google_call", "pdfhell/vision.py"),
    ("multivon_eval.vision", "_ollama_call", "pdfhell/vision.py"),
    ("multivon_eval.vision", "_pdf_to_png_b64", "pdfhell/vision.py"),
    ("multivon_eval.vision", "_VISION_CAPABLE", "pdfhell/vision.py"),
    # eval-action (src/runner.py calls these on the user's suite and report)
    ("multivon_eval", "EvalSuite", "src/runner.py"),
]


@pytest.mark.parametrize(
    "module,attr,user", SYMBOLS, ids=[f"{m}.{a}" for m, a, _ in SYMBOLS]
)
def test_symbol_used_downstream_still_exists(module, attr, user):
    mod = importlib.import_module(module)
    assert hasattr(mod, attr), f"{module}.{attr} is imported by {user}"


@pytest.mark.parametrize(
    "owner,method,user",
    [
        ("EvalReport", "from_dict", "multivon_mcp/tools/compare_tools.py"),
        ("EvalReport", "to_json", "eval-action src/runner.py"),
        ("AcceptancePolicy", "from_dict", "multivon_mcp/tools/compare_tools.py"),
        ("AcceptancePolicy", "evaluate", "multivon_mcp/tools/compare_tools.py"),
        ("EvalSuite", "run", "eval-action src/runner.py"),
        ("EvalSuite", "verify_lock", "eval-action src/runner.py"),
    ],
)
def test_method_used_downstream_still_exists(owner, method, user):
    import multivon_eval

    assert callable(getattr(getattr(multivon_eval, owner), method, None)), (
        f"{owner}.{method} is called by {user}"
    )


def test_suite_run_accepts_the_keywords_eval_action_passes():
    # eval-action src/runner.py: suite.run(model_fn, runs=, workers=, verbose=False)
    from multivon_eval import EvalSuite

    # Bind the exact call shape, so a keyword-only model_fn or a positional-only
    # runs fails here instead of passing a name-in-parameters check.
    inspect.signature(EvalSuite.run).bind(
        object(), lambda s: s, runs=1, workers=1, verbose=False
    )


def test_compare_reports_dict_has_the_keys_multivon_mcp_flattens():
    from multivon_eval import EvalCase, EvalSuite, ExactMatch, compare_reports

    def run(output: str):
        suite = EvalSuite("contract").add_evaluators(ExactMatch())
        return suite.run_on_cases(
            [(EvalCase("q", "ok", case_id="q"), output)], verbose=False
        )

    d = compare_reports(run("ok"), run("no")).to_dict()
    for key in ("pass_rate", "avg_score", "errors", "flaky"):
        assert key in d["deltas"], key
    for key in (
        "regressions", "improvements", "identity_verified", "identity_issues",
        "baseline", "proposal", "paired_count", "added_count", "removed_count",
    ):
        assert key in d, key


def _report_json_paths():
    return sorted(FIXTURES.glob("*.json"))


def test_frozen_report_fixtures_are_present():
    # The parametrized tests below collect nothing (a skip, not a failure) if
    # the fixtures move or vanish; this makes that a failure.
    names = {p.name for p in _report_json_paths()}
    assert names >= {"legacy-v1.json", "published-0.18.0.json"}, names


@pytest.mark.parametrize("path", _report_json_paths(), ids=lambda p: p.name)
def test_saved_report_shape_eval_action_reads(path):
    # eval-action reads saved and baseline reports as plain JSON (src/compare.py,
    # src/comment.py, src/runner.py): summary.pass_rate, summary.costs, and per
    # case an id, the input and each evaluator's name and passed flag.
    report = json.loads(path.read_text(encoding="utf-8"))
    summary = report.get("summary", {})
    if "pass_rate" in summary:
        assert isinstance(summary["pass_rate"], (int, float))
    assert summary.get("costs") is None or isinstance(summary["costs"], dict)
    assert isinstance(report["cases"], list) and report["cases"]
    for case in report["cases"]:
        assert isinstance(case.get("input", ""), str)
        for ev in case.get("evaluators", []):
            assert isinstance(ev["name"], str)
            assert isinstance(ev["passed"], bool)


def test_fresh_report_json_has_the_fields_eval_action_reads():
    from multivon_eval import EvalCase, EvalSuite, ExactMatch

    report = EvalSuite("contract").add_evaluators(ExactMatch()).run_on_cases(
        [(EvalCase("q", "ok", case_id="q"), "ok")], verbose=False
    )
    d = json.loads(report.to_json())
    assert d["summary"]["pass_rate"] == 1.0
    assert "costs" in d["summary"]
    case = d["cases"][0]
    assert case["case_id"] == "q" and case["input"] == "q"
    assert case["evaluators"][0]["name"] == "exact_match"
    assert case["evaluators"][0]["passed"] is True


@pytest.mark.parametrize("path", _report_json_paths(), ids=lambda p: p.name)
def test_frozen_reports_load_through_from_dict(path):
    # multivon-mcp loads saved reports with EvalReport.from_dict(json.loads(...)).
    from multivon_eval import EvalReport

    data = json.loads(path.read_text(encoding="utf-8"))
    report = EvalReport.from_dict(data)
    assert report.total == len(data["cases"])
