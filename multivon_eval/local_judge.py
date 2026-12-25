"""Find a model a local Ollama server has actually pulled.

Used by the keyless demo (``python -m multivon_eval``) and by the projects
``multivon-eval init`` generates. Hardcoding ``llama3`` fails with a 404 for
anyone who pulled a different model, so ask the server what it has.
"""
from __future__ import annotations

import json
import os
import urllib.request

OLLAMA_BASE_URL = "http://localhost:11434/v1"
_DEPRIORITIZED = ("vision", "vl", "moondream", "llava")


def _pulled(base_url: str, timeout: float) -> list[str]:
    """Names Ollama's ``/api/tags`` lists, or [] when it cannot be read."""
    tags = base_url.rstrip("/").rsplit("/v1", 1)[0] + "/api/tags"
    try:
        with urllib.request.urlopen(tags, timeout=timeout) as resp:
            models = json.load(resp).get("models", [])
        names = [m.get("name", "") for m in models if isinstance(m, dict)]
    except Exception:
        return []
    return [n for n in names if isinstance(n, str) and n]


# Embedding-only families in Ollama's library whose names lack "embed".
_EMBEDDING_PREFIXES = ("bge-", "all-minilm", "paraphrase-multilingual")


def _is_embedding(name: str) -> bool:
    """True for names of embedding-only models: any name containing "embed",
    plus the bge, all-minilm and paraphrase-multilingual families. An
    embedding model named otherwise is not detected."""
    base = name.lower().split(":", 1)[0].rsplit("/", 1)[-1]
    return "embed" in base or base.startswith(_EMBEDDING_PREFIXES)


def ollama_model(base_url: str = OLLAMA_BASE_URL, timeout: float = 0.5) -> str:
    """Name of a model pulled on the Ollama server behind ``base_url``.

    ``base_url`` is the OpenAI-compatible endpoint (``.../v1``); the model
    list is read from ``/api/tags`` on the same host and port. Embedding
    models are never returned, because they cannot answer a chat call.
    Instruction text models come before vision models; otherwise Ollama's
    order is kept. Returns "" when the server is unreachable, is not Ollama,
    or has no chat model pulled.
    """
    return _choose(_pulled(base_url, timeout))


def _choose(names: list[str]) -> str:
    chat = [n for n in names if not _is_embedding(n)]
    chat.sort(key=lambda n: any(d in n.lower() for d in _DEPRIORITIZED))
    return chat[0] if chat else ""


_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY")


def judge_status() -> tuple[str, str]:
    """Status and detail for the judge row of ``multivon-eval doctor``.

    OK when a provider key is set, when OPENAI_BASE_URL names a custom
    server (not contacted), or when the local Ollama server has a chat
    model pulled. Otherwise WARN: deterministic evaluators still run, but
    every judge-based evaluator will fail.
    """
    keys = [k for k in _KEYS if os.environ.get(k)]
    if keys:
        return "OK", ", ".join(keys) + " set"
    if os.environ.get("OPENAI_BASE_URL"):
        return "OK", "OPENAI_BASE_URL set (server not checked)"
    pulled = _pulled(OLLAMA_BASE_URL, 0.5)
    model = _choose(pulled)
    if pulled and not model:
        return "WARN", (
            f"Ollama has only embedding models pulled ({', '.join(pulled)}), "
            "which cannot judge: judge-based evaluators will fail. Run "
            "`ollama pull <model>` for a chat model, or set a provider key"
        )
    if model:
        return "OK", (
            f"Ollama has {model!r} pulled: JudgeConfig(provider='openai', "
            f"model={model!r}, base_url='{OLLAMA_BASE_URL}')"
        )
    return "WARN", (
        "none reachable: judge-based evaluators will fail. Set "
        "ANTHROPIC_API_KEY, OPENAI_API_KEY or GOOGLE_API_KEY, or run Ollama "
        "and `ollama pull <model>`"
    )
