"""Case generation honours an explicit judge temperature, 0.0 included (E28).

Generation samples at 0.7 for diversity only when no temperature was set on
the judge passed in or on the global judge. ``resolve()`` turns an unset
temperature into 0.0, so the choice must be made before resolving.
"""
from __future__ import annotations

import sys
import types

import pytest

from multivon_eval import _anthropic_compat as compat
from multivon_eval import auto
from multivon_eval.judge import JudgeConfig, configure, get_global_judge

_JSONL = '{"input": "q", "expected_output": "a"}'


class _Messages:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        block = types.SimpleNamespace(type="text", text=_JSONL)
        return types.SimpleNamespace(content=[block], stop_reason="end_turn")


class _Completions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        message = types.SimpleNamespace(content=_JSONL, refusal=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


@pytest.fixture
def anthropic_messages(monkeypatch):
    import anthropic

    messages = _Messages()
    monkeypatch.setattr(compat, "sdk_major", lambda: 0)
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: types.SimpleNamespace(messages=messages))
    return messages


@pytest.fixture
def openai_completions(monkeypatch):
    completions = _Completions()
    fake = types.ModuleType("openai")
    fake.OpenAI = lambda *a, **k: types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
    monkeypatch.setitem(sys.modules, "openai", fake)
    return completions


@pytest.fixture(autouse=True)
def restore_global_judge():
    saved = get_global_judge()
    yield
    configure(saved)


def _generate(judge):
    return auto.generate_adversarial_cases("Refunds within 30 days.", "ungrounded_claim", n=1, judge=judge)


@pytest.mark.parametrize("value", [0.0, 0.3])
def test_explicit_temperature_reaches_anthropic(anthropic_messages, value):
    _generate(JudgeConfig(provider="anthropic", model="claude-haiku-4-5", temperature=value))
    assert anthropic_messages.kwargs["temperature"] == value


def test_unset_temperature_samples_at_0_7(anthropic_messages):
    configure(JudgeConfig())
    _generate(JudgeConfig(provider="anthropic", model="claude-haiku-4-5"))
    assert anthropic_messages.kwargs["temperature"] == 0.7


def test_global_temperature_applies_when_the_judge_sets_none(anthropic_messages):
    configure(JudgeConfig(temperature=0.0))
    _generate(JudgeConfig(provider="anthropic", model="claude-haiku-4-5"))
    assert anthropic_messages.kwargs["temperature"] == 0.0


def test_judge_temperature_wins_over_global(anthropic_messages):
    configure(JudgeConfig(temperature=0.9))
    _generate(JudgeConfig(provider="anthropic", model="claude-haiku-4-5", temperature=0.0))
    assert anthropic_messages.kwargs["temperature"] == 0.0


def test_model_without_temperature_still_sends_none(anthropic_messages):
    _generate(JudgeConfig(provider="anthropic", model="claude-opus-5-5", temperature=0.0))
    assert "temperature" not in anthropic_messages.kwargs


@pytest.mark.parametrize("value, expected", [(0.0, 0.0), (0.4, 0.4), (None, 0.7)])
def test_openai_chat_model_gets_the_same_temperature(openai_completions, monkeypatch, value, expected):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    configure(JudgeConfig())
    _generate(JudgeConfig(provider="openai", model="gpt-4o-mini", temperature=value))
    assert openai_completions.kwargs["temperature"] == expected


def test_openai_reasoning_model_sends_no_temperature(openai_completions, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    _generate(JudgeConfig(provider="openai", model="gpt-5-mini", temperature=0.0))
    assert "temperature" not in openai_completions.kwargs
