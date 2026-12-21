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


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-6", "claude-3-opus-20240229"])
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
