"""Catalog prices for current Claude models (E34 b).

Expected values are copied from https://platform.claude.com/docs/en/about-claude/pricing
as read on 2026-12-26 (base input / output, USD per million tokens), not from
the catalog under test.
"""
from __future__ import annotations

import pytest

from multivon_eval._cost_models import estimate_cost_usd, get_pricing


@pytest.mark.parametrize("model, input_rate, output_rate", [
    ("claude-opus-5-5", 4.0, 20.0),
    ("claude-sonnet-5-5", 2.0, 10.0),
    ("claude-fable-5-2", 8.0, 40.0),
])
def test_current_claude_models_are_priced(model, input_rate, output_rate):
    pricing = get_pricing(model)
    assert pricing is not None
    assert (pricing.input_per_million, pricing.output_per_million) == (input_rate, output_rate)


def test_sonnet_5_5_cost_for_one_million_each():
    assert estimate_cost_usd("claude-sonnet-5-5", input_tokens=1_000_000, output_tokens=1_000_000) == pytest.approx(12.0)


def test_haiku_5_5_stays_unpriced():
    # Its rate depends on prompt length (up to 100,000 tokens vs over), which a
    # flat per-model rate cannot express; unknown is better than a wrong price.
    assert get_pricing("claude-haiku-5-5") is None
