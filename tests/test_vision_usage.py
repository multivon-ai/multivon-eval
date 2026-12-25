"""Vision calls report their token usage to the active cost tracker.

Each provider SDK is replaced by a stand-in module that returns a response
with the usage fields the real SDK documents. Expected costs are worked out
by hand from the published per-million prices, not read from the catalog.
"""
from __future__ import annotations

import io
import json
import sys
import types
import urllib.request
from types import SimpleNamespace

import pytest

from multivon_eval.costs import CostTracker, reset_token, set_active_tracker
from multivon_eval.vision import call_vision


@pytest.fixture
def png(tmp_path):
    path = tmp_path / "page.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    return str(path)


@pytest.fixture
def tracker():
    t = CostTracker()
    token = set_active_tracker(t)
    yield t
    reset_token(token)


def _judge(provider, model):
    return SimpleNamespace(provider=provider, model=model, temperature=0.0, max_tokens=64)


def _sdk_module(name, client_cls):
    mod = types.ModuleType(name)
    mod.DefaultHttpxClient = lambda **kw: None
    setattr(mod, "Anthropic" if name == "anthropic" else "OpenAI", client_cls)
    return mod


def _only_entry(tracker):
    entries = tracker.snapshot().by_model
    assert len(entries) == 1, entries
    return entries[0]


def test_anthropic_vision_call_records_tokens_and_cost(monkeypatch, png, tracker):
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="42")],
        usage=SimpleNamespace(input_tokens=1200, output_tokens=30),
    )

    class Anthropic:
        def __init__(self, **kw):
            self.messages = SimpleNamespace(create=lambda **kw: response)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setitem(sys.modules, "anthropic", _sdk_module("anthropic", Anthropic))
    assert call_vision("q", [png], _judge("anthropic", "claude-haiku-4-5")) == "42"
    entry = _only_entry(tracker)
    assert (entry.provider, entry.input_tokens, entry.output_tokens, entry.calls) == (
        "anthropic", 1200, 30, 1)
    # Haiku 4.5: $1 per million input, $5 per million output.
    assert entry.cost_usd == pytest.approx(1200 * 1 / 1e6 + 30 * 5 / 1e6)


def test_openai_vision_call_records_tokens_and_cost(monkeypatch, png, tracker):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="42"))],
        usage=SimpleNamespace(prompt_tokens=900, completion_tokens=12),
    )

    class OpenAI:
        def __init__(self, **kw):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response))

    monkeypatch.setitem(sys.modules, "openai", _sdk_module("openai", OpenAI))
    assert call_vision("q", [png], _judge("openai", "gpt-4o")) == "42"
    entry = _only_entry(tracker)
    assert (entry.input_tokens, entry.output_tokens) == (900, 12)
    # gpt-4o: $2.50 per million input, $10 per million output.
    assert entry.cost_usd == pytest.approx(900 * 2.5 / 1e6 + 12 * 10 / 1e6)


def _install_fake_genai(monkeypatch, usage):
    response = SimpleNamespace(text="42", usage_metadata=usage)
    genai = types.ModuleType("google.genai")
    genai_types = types.ModuleType("google.genai.types")
    genai_types.Part = SimpleNamespace(from_bytes=lambda **kw: kw)
    genai_types.GenerateContentConfig = lambda **kw: kw

    class Client:
        def __init__(self, **kw):
            self.models = SimpleNamespace(generate_content=lambda **kw: response)

    genai.Client = Client
    genai.types = genai_types
    google = types.ModuleType("google")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", genai_types)


def test_google_vision_call_counts_thinking_tokens_as_output(monkeypatch, png, tracker):
    _install_fake_genai(monkeypatch, SimpleNamespace(
        prompt_token_count=258, candidates_token_count=4, thoughts_token_count=500))
    assert call_vision("q", [png], _judge("google", "vision-test-model")) == "42"
    entry = _only_entry(tracker)
    assert (entry.input_tokens, entry.output_tokens) == (258, 504)
    # No Google price in the catalog: the cost is unknown, not zero.
    assert entry.cost_usd is None


def test_google_none_thinking_count_is_zero(monkeypatch, png, tracker):
    _install_fake_genai(monkeypatch, SimpleNamespace(
        prompt_token_count=258, candidates_token_count=4, thoughts_token_count=None))
    call_vision("q", [png], _judge("google", "vision-test-model"))
    assert _only_entry(tracker).output_tokens == 4


def test_ollama_vision_call_records_eval_counts(monkeypatch, png, tracker):
    body = {"message": {"content": "42"}, "prompt_eval_count": 700, "eval_count": 9}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp(json.dumps(body).encode()))
    assert call_vision("q", [png], _judge("ollama", "llama3.2-vision")) == "42"
    entry = _only_entry(tracker)
    assert (entry.provider, entry.input_tokens, entry.output_tokens) == ("ollama", 700, 9)
    assert entry.cost_usd is None


def test_response_without_usage_records_nothing(monkeypatch, png, tracker):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="42"))], usage=None)

    class OpenAI:
        def __init__(self, **kw):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response))

    monkeypatch.setitem(sys.modules, "openai", _sdk_module("openai", OpenAI))
    assert call_vision("q", [png], _judge("openai", "gpt-4o")) == "42"
    assert tracker.snapshot().by_model == []
