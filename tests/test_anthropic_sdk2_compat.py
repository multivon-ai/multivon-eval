"""Anthropic compatibility: the SDK 2.x / API 2026-10-21 temperature rule, Claude 4.7+ models,
and reading replies that start with thinking blocks."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from multivon_eval import _anthropic_compat as compat
from multivon_eval import judge
from multivon_eval.adapters import AnthropicAdapter
from multivon_eval.exceptions import JudgeUnavailable
from multivon_eval.judge import JudgeConfig


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-sonnet-4-6", "claude-opus-4-6", "claude-3-5-haiku-20241022", "claude-opus-5-5"])
def test_sdk_2_never_accepts_temperature(model):
    assert compat.accepts_temperature(model, major=2) is False


@pytest.mark.parametrize("model", ["claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-opus-5-5", "claude-sonnet-5",
                                   "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2", "claude-mythos-5-2", "CLAUDE-SONNET-5-5"])
def test_claude_4_7_and_later_reject_temperature_on_sdk_1(model):
    assert compat.accepts_temperature(model, major=1) is False


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-6", "claude-3-opus-20240229",
                                   "claude-sonnet-4-20250514", "claude-opus-4-20250514", "claude-sonnet-4", "claude-opus-4-1-20250805"])
def test_older_models_accept_temperature_on_sdk_1(model):
    assert compat.accepts_temperature(model, major=1) is True


def _resp(blocks, stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(**b) for b in blocks], stop_reason=stop, usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def test_response_text_skips_thinking_blocks():
    r = _resp([{"type": "thinking", "thinking": ""}, {"type": "text", "text": '{"score": 1'}, {"type": "text", "text": "}"}])
    assert compat.response_text(r) == '{"score": 1}'


def test_cut_off_without_text_only_when_budget_ran_out_before_any_text():
    assert compat.cut_off_without_text(_resp([{"type": "thinking", "thinking": ""}], stop="max_tokens")) is True
    assert compat.cut_off_without_text(_resp([{"type": "text", "text": "partial"}], stop="max_tokens")) is False
    assert compat.cut_off_without_text(_resp([{"type": "text", "text": "ok"}])) is False


class _FakeMessages:
    def __init__(self, response):
        self.response, self.kwargs = response, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _install_fake_client(monkeypatch, response):
    import anthropic

    messages = _FakeMessages(response)
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(messages=messages))
    monkeypatch.setattr(judge, "sdk_http_client", lambda *a, **k: None)
    return messages


def test_judge_sends_no_temperature_and_reads_text_after_thinking(monkeypatch):
    messages = _install_fake_client(monkeypatch, _resp([{"type": "thinking", "thinking": ""}, {"type": "text", "text": "CORRECT"}]))
    out = judge._sync_anthropic_call("grade this", JudgeConfig(provider="anthropic", model="claude-haiku-4-5", temperature=0.0, max_tokens=64))
    assert out == "CORRECT"
    assert "temperature" not in messages.kwargs
    assert "temperature" not in (messages.kwargs.get("extra_body") or {})


def test_judge_cut_off_reply_is_an_error_not_an_empty_verdict(monkeypatch):
    _install_fake_client(monkeypatch, _resp([{"type": "thinking", "thinking": ""}], stop="max_tokens"))
    with pytest.raises(JudgeUnavailable, match="max_tokens"):
        judge._sync_anthropic_call("grade this", JudgeConfig(provider="anthropic", model="claude-opus-5-5", max_tokens=64))


def test_adapter_on_sdk_2_sends_no_temperature(monkeypatch):
    monkeypatch.setattr(compat, "sdk_major", lambda: 2)
    a = AnthropicAdapter(model="claude-haiku-4-5", client=SimpleNamespace(), temperature=0.3)
    kwargs = a._build_kwargs([{"role": "user", "content": "hi"}])
    assert "temperature" not in kwargs and "temperature" not in (kwargs.get("extra_body") or {})


def test_adapter_returns_text_after_thinking(monkeypatch):
    messages = _FakeMessages(_resp([{"type": "thinking", "thinking": ""}, {"type": "text", "text": "the answer"}]))
    a = AnthropicAdapter(model="claude-opus-5-5", client=SimpleNamespace(messages=messages))
    assert a("question") == "the answer"


# --- review round 1 (PR #40): how temperature travels per SDK major, unknown versions, vision cut-off


@pytest.mark.parametrize("major,expected", [
    (0, {"temperature": 0.3}),
    (1, {"extra_body": {"temperature": 0.3}}),
    (2, {}),
    (None, {}),
])
def test_temperature_kwargs_by_sdk_major(major, expected):
    assert compat.temperature_kwargs("claude-haiku-4-5", 0.3, major=major) == expected


def test_unknown_sdk_version_never_sends_temperature():
    assert compat.accepts_temperature("claude-haiku-4-5", major=None) is False


def test_two_digit_versions_count_as_new_models():
    for model in ("claude-sonnet-4-10", "claude-opus-4-10", "claude-opus-10", "claude-haiku-12-1", "claude-sonnet-5-5-20261001", "claude-opus-4-7-20251101", "claude-opus-4-7@20251101"):
        assert compat.accepts_temperature(model, major=1) is False


class _StrictSdk1Messages:
    """Like the real anthropic 1.x: no ``temperature`` keyword, but ``extra_body`` is fine."""

    def __init__(self):
        self.kwargs = None

    def create(self, *, model, max_tokens, messages, system=None, extra_body=None):
        self.kwargs = {"model": model, "max_tokens": max_tokens, "extra_body": extra_body}
        return _resp([{"type": "text", "text": "ok"}])


def test_adapter_on_sdk_1_puts_temperature_in_extra_body_not_a_keyword(monkeypatch):
    monkeypatch.setattr(compat, "sdk_major", lambda: 1)
    messages = _StrictSdk1Messages()
    a = AnthropicAdapter(model="claude-haiku-4-5", client=SimpleNamespace(messages=messages), temperature=0.3)
    assert a("hi") == "ok"
    assert messages.kwargs["extra_body"] == {"temperature": 0.3}


def _patch_client(monkeypatch, messages):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(messages=messages))


def test_case_generation_on_sdk_1_sends_temperature_in_extra_body(monkeypatch):
    from multivon_eval import auto

    monkeypatch.setattr(compat, "sdk_major", lambda: 1)
    messages = _StrictSdk1Messages()
    _patch_client(monkeypatch, messages)
    assert auto._call_judge_raw(JudgeConfig(provider="anthropic", model="claude-haiku-4-5"), "prompt") == "ok"
    assert messages.kwargs["extra_body"] == {"temperature": 0.7}


def test_discover_on_sdk_1_sends_temperature_in_extra_body(monkeypatch):
    from multivon_eval import discover

    monkeypatch.setattr(compat, "sdk_major", lambda: 1)
    messages = _StrictSdk1Messages()
    _patch_client(monkeypatch, messages)
    assert discover._call_judge(JudgeConfig(provider="anthropic", model="claude-haiku-4-5"), "system", "user") == "ok"
    assert messages.kwargs["extra_body"] == {"temperature": 0.2}


@pytest.mark.parametrize("call", ["auto", "discover"])
def test_case_generation_and_discover_raise_on_a_cut_off_reply(monkeypatch, call):
    from multivon_eval import auto, discover

    monkeypatch.setattr(compat, "sdk_major", lambda: 2)
    _patch_client(monkeypatch, _FakeMessages(_resp([{"type": "thinking", "thinking": ""}], stop="max_tokens")))
    cfg = JudgeConfig(provider="anthropic", model="claude-opus-5-5")
    with pytest.raises(JudgeUnavailable) as err:
        auto._call_judge_raw(cfg, "prompt") if call == "auto" else discover._call_judge(cfg, "s", "u")
    assert "max_tokens=%d before any text" % (4000 if call == "auto" else 2048) in str(err.value)


def test_require_text_omits_the_budget_when_unknown():
    with pytest.raises(JudgeUnavailable) as err:
        compat.require_text(_resp([], stop="max_tokens"))
    assert "None" not in str(err.value) and "before any text" in str(err.value)


def test_async_judge_sends_no_temperature_and_reads_text_after_thinking(monkeypatch):
    import asyncio

    import anthropic

    class _AsyncMessages:
        def __init__(self):
            self.kwargs = None

        async def create(self, **kwargs):
            self.kwargs = kwargs
            return _resp([{"type": "thinking", "thinking": ""}, {"type": "text", "text": "CORRECT"}])

    messages = _AsyncMessages()
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kw: SimpleNamespace(messages=messages))
    monkeypatch.setattr(judge, "sdk_http_client", lambda *a, **k: None)
    out = asyncio.run(judge._async_anthropic_call("grade", JudgeConfig(provider="anthropic", model="claude-haiku-4-5", temperature=0.0, max_tokens=64)))
    assert out == "CORRECT"
    assert "temperature" not in messages.kwargs and "temperature" not in (messages.kwargs.get("extra_body") or {})


def test_sdk_major_reads_metadata_then_version_then_gives_up(monkeypatch):
    import importlib.metadata

    import anthropic

    compat.sdk_major.cache_clear()
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.23.0")
    assert compat.sdk_major() == 2
    compat.sdk_major.cache_clear()

    def _missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    monkeypatch.setattr(anthropic, "__version__", "1.4.0", raising=False)
    assert compat.sdk_major() == 1
    compat.sdk_major.cache_clear()
    monkeypatch.setattr(anthropic, "__version__", "not-a-version", raising=False)
    assert compat.sdk_major() is None
    compat.sdk_major.cache_clear()


def test_vision_cut_off_reply_is_an_error(monkeypatch):
    import anthropic
    from multivon_eval import vision

    class _Client:
        def __init__(self, **kw):
            self.messages = _FakeMessages(_resp([{"type": "thinking", "thinking": ""}], stop="max_tokens"))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(anthropic, "Anthropic", _Client)
    monkeypatch.setattr(vision, "sdk_http_client", lambda *a, **k: None)
    with pytest.raises(JudgeUnavailable, match="max_tokens"):
        vision._anthropic_call("read", [], JudgeConfig(provider="anthropic", model="claude-opus-5-5"), 20)


def test_vertex_style_dated_ids():
    assert compat.accepts_temperature("claude-opus-4-7@20251101", major=1) is False
    assert compat.accepts_temperature("claude-sonnet-4@20250514", major=1) is True


@pytest.mark.parametrize("asynchronous", [False, True])
def test_judge_refusal_with_no_text_raises_naming_the_stop_reason(monkeypatch, asynchronous):
    import asyncio

    import anthropic

    refusal = _resp([], stop="refusal")

    class _Async:
        async def create(self, **kw):
            return refusal

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(messages=_FakeMessages(refusal)))
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kw: SimpleNamespace(messages=_Async()))
    monkeypatch.setattr(judge, "sdk_http_client", lambda *a, **k: None)
    cfg = JudgeConfig(provider="anthropic", model="claude-opus-5-5", max_tokens=64)
    with pytest.raises(JudgeUnavailable, match="stop_reason=refusal"):
        asyncio.run(judge._async_anthropic_call("x", cfg)) if asynchronous else judge._sync_anthropic_call("x", cfg)
