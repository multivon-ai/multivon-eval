"""Google text-judge calls count thinking tokens as output (backlog P17).

google-genai reports a thinking model's reasoning in
``usage_metadata.thoughts_token_count``, separate from
``candidates_token_count``; both are billed at the output rate. The vision
path counts both since multivon-eval#46; the text judge counted only the
candidates. The SDK is replaced by a stand-in module; expected costs are
worked out by hand from a price registered in the test.
"""
from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

from multivon_eval import judge as judge_mod
from multivon_eval.costs import CostTracker, ModelPricing, register_pricing, reset_token, set_active_tracker


@pytest.fixture
def tracker():
    t = CostTracker()
    token = set_active_tracker(t)
    yield t
    reset_token(token)


def _config(model):
    return SimpleNamespace(provider="google", model=model, temperature=0.0, max_tokens=64, timeout=30)


def _install_fake_genai(monkeypatch, usage):
    response = SimpleNamespace(text="PASS", usage_metadata=usage, candidates=[])

    async def agenerate(**kw):
        return response

    class Client:
        def __init__(self, **kw):
            self.models = SimpleNamespace(generate_content=lambda **kw: response)
            self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=agenerate))

    genai = types.ModuleType("google.genai")
    genai.Client = Client
    google = types.ModuleType("google")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)


def _only_entry(tracker):
    entries = tracker.snapshot().by_model
    assert len(entries) == 1, entries
    return entries[0]


def _call(kind, config):
    if kind == "sync":
        return judge_mod._sync_google_call("q", config)
    return asyncio.run(judge_mod._async_google_call("q", config))


@pytest.mark.parametrize("kind", ["sync", "async"])
def test_thinking_tokens_count_as_output(monkeypatch, tracker, kind):
    model = f"judge-thinking-test-{kind}"
    register_pricing(model, ModelPricing(0.30, 2.50))
    _install_fake_genai(monkeypatch, SimpleNamespace(
        prompt_token_count=258, candidates_token_count=4, thoughts_token_count=500))
    assert _call(kind, _config(model)) == "PASS"
    entry = _only_entry(tracker)
    assert (entry.input_tokens, entry.output_tokens, entry.calls) == (258, 504, 1)
    # 258 in at $0.30/M plus 4 + 500 out at $2.50/M.
    assert entry.cost_usd == pytest.approx(258 * 0.30 / 1e6 + 504 * 2.50 / 1e6)


@pytest.mark.parametrize("kind", ["sync", "async"])
def test_missing_or_none_thinking_count_is_zero(monkeypatch, tracker, kind):
    _install_fake_genai(monkeypatch, SimpleNamespace(
        prompt_token_count=258, candidates_token_count=4, thoughts_token_count=None))
    _call(kind, _config("judge-thinking-test-none"))
    assert _only_entry(tracker).output_tokens == 4


@pytest.mark.parametrize("kind", ["sync", "async"])
def test_none_candidates_with_thinking_counts_thinking(monkeypatch, tracker, kind):
    # A reply cut off while thinking can carry thoughts but no candidate tokens.
    _install_fake_genai(monkeypatch, SimpleNamespace(
        prompt_token_count=100, candidates_token_count=None, thoughts_token_count=64))
    _call(kind, _config("judge-thinking-test-cutoff"))
    assert _only_entry(tracker).output_tokens == 64
