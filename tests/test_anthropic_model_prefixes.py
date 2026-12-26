"""Bedrock and Vertex model ids get the same sampling rule as first-party ids.

Bedrock ids put ``anthropic.`` before the model name, and cross-region
inference profiles put a region group (``us.``, ``global.``) before that.
Bedrock also accepts an ARN ending in such an id. Vertex uses the bare id,
or ``@<date>`` for older models (covered in test_anthropic_sdk2_compat.py).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from multivon_eval import _anthropic_compat as compat
from multivon_eval.adapters import AnthropicAdapter


@pytest.mark.parametrize("model", [
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-5-5",
    "us.anthropic.claude-sonnet-5-5-v1:0",
    "global.anthropic.claude-fable-5-2",
    "eu.anthropic.claude-haiku-5-5",
    "US.ANTHROPIC.CLAUDE-OPUS-4-8",
    "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-5-5",
])
def test_routed_ids_of_new_models_reject_temperature_on_sdk_1(model):
    assert compat.accepts_temperature(model, major=1) is False


@pytest.mark.parametrize("model", [
    "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "global.anthropic.claude-sonnet-4-6",
    "anthropic.claude-opus-4-6-v1",
    "anthropic.claude-sonnet-4-20250514-v1:0",
])
def test_routed_ids_of_older_models_accept_temperature_on_sdk_1(model):
    assert compat.accepts_temperature(model, major=1) is True


def test_routed_ids_never_accept_temperature_on_sdk_2():
    assert compat.accepts_temperature("anthropic.claude-sonnet-4-5-20250929-v1:0", major=2) is False


@pytest.mark.parametrize("model", ["notanthropic.claude-opus-4-7", "anthropic-claude-opus-4-7", "my.custom.anthropic.claude-opus-4-7"])
def test_only_a_routing_prefix_is_stripped(model):
    # Not a Bedrock id shape, so it is not read as Claude 4.7.
    assert compat.accepts_temperature(model, major=1) is True


class _Messages:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def test_adapter_with_a_bedrock_id_of_a_new_model_sends_no_temperature(monkeypatch):
    monkeypatch.setattr(compat, "sdk_major", lambda: 1)
    messages = _Messages()
    a = AnthropicAdapter(model="us.anthropic.claude-sonnet-5-5-v1:0", client=SimpleNamespace(messages=messages))
    assert a("hi") == "ok"
    assert "temperature" not in messages.kwargs
    assert "temperature" not in (messages.kwargs.get("extra_body") or {})


def test_adapter_with_a_bedrock_id_of_an_older_model_keeps_temperature(monkeypatch):
    monkeypatch.setattr(compat, "sdk_major", lambda: 1)
    messages = _Messages()
    a = AnthropicAdapter(model="anthropic.claude-sonnet-4-5-20250929-v1:0", client=SimpleNamespace(messages=messages),
                         temperature=0.2)
    assert a("hi") == "ok"
    assert messages.kwargs["extra_body"] == {"temperature": 0.2}
