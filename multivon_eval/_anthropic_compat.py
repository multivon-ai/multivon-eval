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
from typing import Any

_NO_SAMPLING = re.compile(r"^claude-(fable|mythos)|^claude-(opus|sonnet|haiku)-(4-[7-9]|[5-9])")


def sdk_major() -> int:
    """Major version of the installed ``anthropic`` SDK (0 if unknown)."""
    try:
        from importlib.metadata import version

        return int(version("anthropic").split(".")[0])
    except Exception:
        return 0


def accepts_temperature(model: str, *, major: int | None = None) -> bool:
    """Whether a request for ``model`` may carry ``temperature`` at all.

    False on SDK 2.x (API 2026-10-21 rejects it everywhere) and for models
    that accept only the default. ``major`` overrides the installed SDK
    version, for tests.
    """
    if (sdk_major() if major is None else major) >= 2:
        return False
    return not _NO_SAMPLING.match((model or "").lower())


def response_text(response: Any) -> str:
    """The reply text: every ``text`` block joined, thinking blocks skipped."""
    parts = []
    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", "text") == "text":
            parts.append(getattr(block, "text", "") or "")
    return "".join(parts)


def cut_off_without_text(response: Any) -> bool:
    """True when the token budget ran out before any reply text was written."""
    return getattr(response, "stop_reason", None) == "max_tokens" and not response_text(response).strip()
