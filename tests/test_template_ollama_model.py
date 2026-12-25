"""`init` templates pick a model Ollama has actually pulled (E32).

Each template's judge-detection function is pulled out of the generated
eval.py with ast and run against a fake Ollama /api/tags reply. Before the
fix every template configured model="llama3" whenever Ollama answered, so a
newcomer who had pulled anything else got a 404 from the judge on first run.
"""
from __future__ import annotations

import ast
import io
import json
import os
import urllib.request

import pytest

from multivon_eval import JudgeConfig
from multivon_eval.local_judge import ollama_model
from multivon_eval.templates import TEMPLATES

# template -> name of its judge-detection function
DETECTORS = {
    "rag": "_auto_judge",
    "regulated": "_auto_judge",
    "conversation": "_auto_judge",
    "agent": "_have_judge",
}


class _Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _fake_tags(names):
    def urlopen(url, timeout=None):
        assert str(url).endswith("/api/tags")
        return _Reply(json.dumps({"models": [{"name": n} for n in names]}).encode())
    return urlopen


def _unreachable(url, timeout=None):
    raise OSError("connection refused")


def _detect(template, monkeypatch, urlopen):
    """Run the template's detector; return the JudgeConfig it chose (or None)."""
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    tree = ast.parse(TEMPLATES[template]["eval.py"])
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == DETECTORS[template])
    configured = []
    ns = {"os": os, "JudgeConfig": JudgeConfig, "configure": configured.append}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), template, "exec"), ns)
    result = ns[DETECTORS[template]]()
    if template == "agent":
        return configured[-1] if result else None
    return result


@pytest.mark.parametrize("template", sorted(DETECTORS))
def test_uses_a_pulled_model_when_llama3_is_absent(template, monkeypatch):
    cfg = _detect(template, monkeypatch, _fake_tags(["nomic-embed-text:latest", "qwen2.5:0.5b"]))
    assert cfg is not None
    assert cfg.model == "qwen2.5:0.5b"
    assert cfg.base_url == "http://localhost:11434/v1"


@pytest.mark.parametrize("template", sorted(DETECTORS))
def test_ollama_with_no_models_does_not_configure_llama3(template, monkeypatch):
    cfg = _detect(template, monkeypatch, _fake_tags([]))
    if template == "agent":
        assert cfg is None  # judge-based evaluators stay off; offline path runs
    else:
        # placeholder config: suite.run() raises JudgeUnavailable with a setup hint
        assert cfg.model != "llama3" and not cfg.base_url


@pytest.mark.parametrize("template", sorted(DETECTORS))
def test_unreachable_ollama_is_unchanged(template, monkeypatch):
    cfg = _detect(template, monkeypatch, _unreachable)
    if template == "agent":
        assert cfg is None
    else:
        assert cfg.model == "gpt-4o-mini" and not cfg.base_url


@pytest.mark.parametrize("template", sorted(DETECTORS))
def test_llama3_is_still_used_when_pulled(template, monkeypatch):
    cfg = _detect(template, monkeypatch, _fake_tags(["llama3:latest"]))
    assert cfg is not None and cfg.model == "llama3:latest"


def test_ollama_model_prefers_text_models(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen",
                        _fake_tags(["llava:7b", "nomic-embed-text", "mistral:7b"]))
    assert ollama_model() == "mistral:7b"


def test_ollama_model_reads_tags_from_the_base_url_host(monkeypatch):
    seen = []

    def urlopen(url, timeout=None):
        seen.append(url)
        return _fake_tags(["phi3"])(url)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert ollama_model("http://127.0.0.1:11500/v1") == "phi3"
    assert seen == ["http://127.0.0.1:11500/api/tags"]


@pytest.mark.parametrize("reply", [b"not json", b"[]", b'{"models": "x"}', b'{"models": [1, {}]}'])
def test_ollama_model_returns_empty_on_odd_replies(monkeypatch, reply):
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: _Reply(reply))
    assert ollama_model() == ""
