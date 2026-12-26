"""Case generation and discover send OpenAI-provider calls to the judge's base_url.

A local judge is configured as ``JudgeConfig(provider="openai", base_url=...)``
(the ``init`` templates do this for Ollama). Judging honoured ``base_url``;
``auto._call_judge_raw`` and ``discover._call_judge`` built ``openai.OpenAI()``
with no arguments, so generation went to api.openai.com instead.
"""
from __future__ import annotations

import sys
import types

import pytest

from multivon_eval import auto, discover
from multivon_eval.judge import JudgeConfig

_LOCAL = "http://localhost:11434/v1"
_JSONL = '{"input": "q", "expected_output": "a"}'


@pytest.fixture
def openai_ctor(monkeypatch):
    calls: list[dict] = []

    def create(**kwargs):
        message = types.SimpleNamespace(content=_JSONL, refusal=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    def ctor(*args, **kwargs):
        calls.append(kwargs)
        completions = types.SimpleNamespace(create=create)
        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))

    fake = types.ModuleType("openai")
    fake.OpenAI = ctor
    monkeypatch.setitem(sys.modules, "openai", fake)
    return calls


def _local_judge():
    return JudgeConfig(provider="openai", model="qwen2.5:7b", base_url=_LOCAL, temperature=0.0)


def _call_both(cfg):
    auto._call_judge_raw(cfg, "prompt")
    discover._call_judge(cfg, "system", "user")


def test_generation_and_discover_use_the_judge_base_url(openai_ctor, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _call_both(_local_judge())
    assert len(openai_ctor) == 2
    for kwargs in openai_ctor:
        assert kwargs["base_url"] == _LOCAL
        # The SDK refuses to build a client with no key; local servers ignore it.
        assert kwargs["api_key"]


def test_exported_key_is_left_to_the_sdk(openai_ctor, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    _call_both(_local_judge())
    for kwargs in openai_ctor:
        assert kwargs["base_url"] == _LOCAL
        assert "api_key" not in kwargs


def test_long_generation_keeps_the_sdk_timeout(openai_ctor, monkeypatch):
    # Judge calls time out at 30 s; generation asks for thousands of tokens,
    # so it keeps the SDK's own timeout, as before.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = _local_judge()
    cfg.timeout = 30
    _call_both(cfg)
    for kwargs in openai_ctor:
        assert "timeout" not in kwargs


def test_no_base_url_builds_the_client_as_before(openai_ctor, monkeypatch):
    # Without base_url the SDK reads OPENAI_BASE_URL and OPENAI_API_KEY itself.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    _call_both(JudgeConfig(provider="openai", model="gpt-4o-mini", temperature=0.0))
    assert openai_ctor == [{}, {}]


def test_generate_adversarial_cases_reaches_the_local_server(openai_ctor, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    auto.generate_adversarial_cases(
        "Refunds within 30 days.", "ungrounded_claim", n=1, judge=_local_judge())
    assert openai_ctor and openai_ctor[0]["base_url"] == _LOCAL
