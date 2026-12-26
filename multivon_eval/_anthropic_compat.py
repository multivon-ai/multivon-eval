"""Compatibility rules for Anthropic's Messages API, shared by every call site.

Two things changed under the library in late 2026:

* Sampling parameters. Claude 4.7 and later models (Opus 4.7+, Sonnet 5+,
  Haiku 5.5, Fable, Mythos) accept only the default ``temperature``, and the
  Python SDK from 2.0.0 sends API version 2026-10-21, on which *any*
  ``temperature`` is a 400 on every model. Sending it is never safe there.
* Response shape. With adaptive thinking on by default, ``content`` can hold
  ``thinking`` blocks before the answer, so ``content[0].text`` is not the
  reply. The reply is the concatenation of the ``text`` blocks.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

# Claude 4.7+ (and 5+, two-digit versions included). The version must end at "-", "@" (Vertex ids) or the
# end of the id, so a dated id such as claude-sonnet-4-20250514 (Sonnet 4, which accepts temperature) does not match.
_NO_SAMPLING = re.compile(
    r"^claude-(fable|mythos)"
    r"|^claude-(opus|sonnet|haiku)-(?:(?:[5-9]|[1-9]\d)(?:-\d{1,2})?|4-(?:[7-9]|[1-9]\d))(?=-|@|$)"
)

# Bedrock ids: "anthropic.<id>", optionally behind a cross-region group ("us.", "global.").
_BEDROCK_PREFIX = re.compile(r"^(?:[a-z]{2,7}\.)?anthropic\.")


def base_model_id(model: str) -> str:
    """The first-party model id inside a Bedrock id or ARN, lowercased.

    ``us.anthropic.claude-sonnet-5-5`` and an inference-profile ARN ending in
    it both give ``claude-sonnet-5-5``. A version suffix (``-v1:0``) stays;
    the family rule allows anything after a ``-``.
    """
    m = (model or "").strip().lower()
    if m.startswith("arn:"):
        m = m.rsplit("/", 1)[-1]
    return _BEDROCK_PREFIX.sub("", m, count=1)


@lru_cache(maxsize=1)
def sdk_major() -> int | None:
    """Major version of the installed ``anthropic`` SDK, or None if it cannot be read."""
    try:
        from importlib.metadata import version

        return int(version("anthropic").split(".")[0])
    except Exception:
        pass
    try:
        import anthropic

        return int(str(anthropic.__version__).split(".")[0])
    except Exception:
        return None


def accepts_temperature(model: str, *, major: int | None = -1) -> bool:
    """Whether a request for ``model`` may carry ``temperature`` at all.

    False on SDK 2.x (API 2026-10-21 rejects it everywhere), when the SDK
    version cannot be read (sending it is never safe then), and for models
    that accept only the default. ``major`` overrides the installed version.
    """
    m = sdk_major() if major == -1 else major
    if m is None or m >= 2:
        return False
    return not _NO_SAMPLING.match(base_model_id(model))


def temperature_kwargs(model: str, value: float, *, major: int | None = -1) -> dict[str, Any]:
    """Keyword arguments that carry ``temperature`` the way the installed SDK accepts it.

    SDK 0.x takes ``temperature=`` directly; 1.x dropped the keyword, so the
    value travels in ``extra_body``; 2.x and unknown versions get nothing.
    """
    m = sdk_major() if major == -1 else major
    if not accepts_temperature(model, major=m):
        return {}
    return {"temperature": value} if m == 0 else {"extra_body": {"temperature": value}}


def response_text(response: Any) -> str:
    """The reply text: every ``text`` block joined, thinking blocks skipped."""
    parts = []
    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", "text") == "text":
            parts.append(getattr(block, "text", "") or "")
    return "".join(parts)


def require_text(response: Any, *, model: str = "", max_tokens: int | None = None) -> str:
    """Judge reply text; a reply with no text is an error naming why, never an empty verdict."""
    text = response_text(response)
    if text.strip():
        return text
    from .exceptions import JudgeUnavailable

    stop = getattr(response, "stop_reason", None) or "unknown"
    hint = ""
    if stop == "max_tokens":
        budget = " at max_tokens=%s" % max_tokens if max_tokens is not None else ""
        hint = "%s before any text (thinking used the budget); raise the token budget" % budget
    elif stop == "refusal":
        hint = "; the model declined the request"
    raise JudgeUnavailable("the judge reply had no text (stop_reason=%s)%s" % (stop, hint), provider="anthropic", model=model)
