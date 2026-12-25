"""A vision call that returns no text must fail loudly (SCI-15).

``_google_call`` returned ``resp.text or ""`` (and the OpenAI and Ollama
paths did the same), so an empty reply looked like a model answer and a
pdfhell run could report no API errors while many answers were empty.
pdfhell records a raised exception as an ``[error]`` row, counted in its
API error rate (and still as a miss in the pass rate) instead of in its
refusal rate. A model refusal is text, not a failed call, and is returned.
"""
from __future__ import annotations

import io
import json
import sys
import types
from types import SimpleNamespace

import pytest

from multivon_eval.costs import CostTracker, reset_token, set_active_tracker
from multivon_eval.exceptions import JudgeUnavailable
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


def _entries(tracker):
    return tracker.snapshot().by_model


def _judge(provider, model):
    return SimpleNamespace(provider=provider, model=model, temperature=0.0, max_tokens=64)


def _enum(name):
    # The SDKs return enums; only ``.name`` is read.
    return SimpleNamespace(name=name)


def _install_fake_genai(monkeypatch, response):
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


def _google_response(text, finish=None, block=None, thoughts=0):
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=_enum(finish))] if finish else [],
        prompt_feedback=SimpleNamespace(block_reason=_enum(block) if block else None),
        usage_metadata=SimpleNamespace(prompt_token_count=258, candidates_token_count=0,
                                       thoughts_token_count=thoughts),
    )


@pytest.mark.parametrize("text", [None, "", "  \n"])
def test_google_empty_reply_raises_with_the_finish_reason(monkeypatch, png, tracker, text):
    _install_fake_genai(monkeypatch, _google_response(text, finish="MAX_TOKENS", thoughts=2048))
    with pytest.raises(JudgeUnavailable) as exc:
        call_vision("q", [png], _judge("google", "vision-test-model"), max_tokens=2048)
    msg = str(exc.value)
    assert "no text" in msg and "finish_reason=MAX_TOKENS" in msg
    assert "max_tokens" in msg and "2048" in msg
    # The call was billed, so its tokens are still recorded.
    (entry,) = _entries(tracker)
    assert (entry.input_tokens, entry.output_tokens) == (258, 2048)


def test_google_blocked_prompt_names_the_block_reason(monkeypatch, png, tracker):
    _install_fake_genai(monkeypatch, _google_response(None, block="SAFETY"))
    with pytest.raises(JudgeUnavailable, match="block_reason=SAFETY"):
        call_vision("q", [png], _judge("google", "vision-test-model"))


def test_google_text_reply_is_unchanged(monkeypatch, png, tracker):
    _install_fake_genai(monkeypatch, _google_response(" 42 ", finish="STOP"))
    assert call_vision("q", [png], _judge("google", "vision-test-model")) == " 42 "


def _install_fake_openai(monkeypatch, message, finish):
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)] if message else [],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=7),
    )

    class OpenAI:
        def __init__(self, **kw):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kw: resp))

    mod = types.ModuleType("openai")
    mod.DefaultHttpxClient = lambda **kw: None
    mod.OpenAI = OpenAI
    monkeypatch.setitem(sys.modules, "openai", mod)


def test_openai_empty_reply_raises_with_finish_reason(monkeypatch, png, tracker):
    _install_fake_openai(monkeypatch, SimpleNamespace(content=None, refusal=None), "length")
    with pytest.raises(JudgeUnavailable, match="finish_reason=length"):
        call_vision("q", [png], _judge("openai", "gpt-4o"))
    assert len(_entries(tracker)) == 1


def test_openai_refusal_is_returned_as_text(monkeypatch, png, tracker):
    # A refusal is the model's answer, not a failed call: callers score it.
    _install_fake_openai(monkeypatch, SimpleNamespace(content=None, refusal="I can't help with that."),
                         "stop")
    assert call_vision("q", [png], _judge("openai", "gpt-4o")) == "I can't help with that."
    assert len(_entries(tracker)) == 1


def test_openai_reply_without_choices_raises(monkeypatch, png, tracker):
    _install_fake_openai(monkeypatch, None, None)
    with pytest.raises(JudgeUnavailable, match="no choices"):
        call_vision("q", [png], _judge("openai", "gpt-4o"))
    assert len(_entries(tracker)) == 1


def test_openai_text_reply_is_unchanged(monkeypatch, png, tracker):
    _install_fake_openai(monkeypatch, SimpleNamespace(content="Yes", refusal=None), "stop")
    assert call_vision("q", [png], _judge("openai", "gpt-4o")) == "Yes"


def _install_fake_ollama(monkeypatch, body):
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("urllib.request.urlopen",
                        lambda req, timeout=None: Resp(json.dumps(body).encode()))


def test_ollama_empty_reply_raises_with_done_reason(monkeypatch, png, tracker):
    _install_fake_ollama(monkeypatch, {"message": {"content": ""}, "done_reason": "length",
                                       "prompt_eval_count": 700, "eval_count": 64})
    with pytest.raises(JudgeUnavailable, match="finish_reason=length"):
        call_vision("q", [png], _judge("ollama", "llama3.2-vision"))
    assert len(_entries(tracker)) == 1


def test_ollama_text_reply_is_unchanged(monkeypatch, png, tracker):
    _install_fake_ollama(monkeypatch, {"message": {"content": " Yes\n"}, "done_reason": "stop"})
    assert call_vision("q", [png], _judge("ollama", "llama3.2-vision")) == "Yes"
