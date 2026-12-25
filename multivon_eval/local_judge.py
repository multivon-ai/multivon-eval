"""Find a model a local Ollama server has actually pulled.

Used by the keyless demo (``python -m multivon_eval``) and by the projects
``multivon-eval init`` generates. Hardcoding ``llama3`` fails with a 404 for
anyone who pulled a different model, so ask the server what it has.
"""
from __future__ import annotations

import json
import urllib.request

OLLAMA_BASE_URL = "http://localhost:11434/v1"
_DEPRIORITIZED = ("embed", "vision", "vl", "moondream", "llava")


def ollama_model(base_url: str = OLLAMA_BASE_URL, timeout: float = 0.5) -> str:
    """Name of a model pulled on the Ollama server behind ``base_url``.

    ``base_url`` is the OpenAI-compatible endpoint (``.../v1``); the model
    list is read from ``/api/tags`` on the same host and port. Instruction
    text models come before embedding and vision models; otherwise Ollama's
    order is kept. Returns "" when the server is unreachable, is not Ollama,
    or has no models pulled.
    """
    tags = base_url.rstrip("/").rsplit("/v1", 1)[0] + "/api/tags"
    try:
        with urllib.request.urlopen(tags, timeout=timeout) as resp:
            models = json.load(resp).get("models", [])
        names = [m.get("name", "") for m in models if isinstance(m, dict)]
    except Exception:
        return ""
    names = [n for n in names if isinstance(n, str) and n]
    names.sort(key=lambda n: any(d in n.lower() for d in _DEPRIORITIZED))
    return names[0] if names else ""
