"""`multivon-eval doctor` must say when no judge is reachable (P18).

Before this, a machine with no API key and no local model got
"evaluations should work; some optional features unavailable", though
every judge-based evaluator fails there. Ollama was never checked.
"""
from __future__ import annotations

import io
import json
import types
from unittest.mock import patch

import pytest

from multivon_eval import local_judge
from multivon_eval.cli import cmd_doctor

KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "OPENAI_BASE_URL")


def _tags(names):
    def fake_urlopen(url, timeout=None):
        assert url == "http://localhost:11434/api/tags"
        return io.BytesIO(json.dumps({"models": [{"name": n} for n in names]}).encode())
    return fake_urlopen


def _refused(url, timeout=None):
    raise OSError("connection refused")


def _run(monkeypatch, capsys, urlopen, env=None, as_json=True):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    with patch.object(local_judge.urllib.request, "urlopen", urlopen):
        code = cmd_doctor(types.SimpleNamespace(no_ping=True, json=as_json))
    out = capsys.readouterr().out
    return code, out


def _judge_row(out):
    rows = [c for c in json.loads(out)["checks"] if c["category"] == "judge"]
    assert len(rows) == 1, rows
    return rows[0]


def test_no_key_and_no_ollama_is_a_warning_naming_the_fix(monkeypatch, capsys):
    code, out = _run(monkeypatch, capsys, _refused)
    row = _judge_row(out)
    assert row["status"] == "WARN"
    assert "none reachable" in row["detail"]
    assert "ANTHROPIC_API_KEY" in row["detail"] and "ollama pull" in row["detail"]
    assert code == 2


def test_ollama_up_but_nothing_pulled_is_still_a_warning(monkeypatch, capsys):
    _, out = _run(monkeypatch, capsys, _tags([]))
    assert _judge_row(out)["status"] == "WARN"


def test_ollama_with_a_pulled_model_is_ok_and_names_it(monkeypatch, capsys):
    _, out = _run(monkeypatch, capsys, _tags(["nomic-embed-text", "qwen2.5:7b"]))
    row = _judge_row(out)
    assert row["status"] == "OK"
    assert "qwen2.5:7b" in row["detail"]
    assert "http://localhost:11434/v1" in row["detail"]


@pytest.mark.parametrize("names", [
    ["nomic-embed-text"],
    ["nomic-embed-text:latest", "mxbai-embed-large:latest"],
    ["bge-m3:latest"],
    ["all-minilm"],
    ["bge-large:335m", "paraphrase-multilingual"],
    ["library/all-minilm:33m"],
])
def test_ollama_with_only_embedding_models_is_a_warning(monkeypatch, capsys, names):
    # An embedding model cannot answer a chat call, so it is no judge.
    code, out = _run(monkeypatch, capsys, _tags(names))
    row = _judge_row(out)
    assert row["status"] == "WARN"
    assert "only embedding models" in row["detail"]
    assert "ollama pull" in row["detail"]
    assert code == 2


def test_ollama_model_never_returns_an_embedding_model(monkeypatch):
    with patch.object(local_judge.urllib.request, "urlopen", _tags(["nomic-embed-text:latest"])):
        assert local_judge.ollama_model() == ""
    with patch.object(local_judge.urllib.request, "urlopen", _tags(["nomic-embed-text", "llava:7b"])):
        assert local_judge.ollama_model() == "llava:7b"
    with patch.object(local_judge.urllib.request, "urlopen", _tags(["bge-m3", "all-minilm", "qwen2.5:7b"])):
        assert local_judge.ollama_model() == "qwen2.5:7b"


@pytest.mark.parametrize("key", ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"])
def test_a_provider_key_is_ok_without_asking_ollama(monkeypatch, capsys, key):
    _, out = _run(monkeypatch, capsys, _refused, env={key: "sk-ant-x" * 4})
    row = _judge_row(out)
    assert row["status"] == "OK"
    assert key in row["detail"]


def test_custom_base_url_is_ok_but_says_it_was_not_checked(monkeypatch, capsys):
    _, out = _run(monkeypatch, capsys, _refused, env={"OPENAI_BASE_URL": "http://localhost:1234/v1"})
    row = _judge_row(out)
    assert row["status"] == "OK"
    assert "not checked" in row["detail"]


def test_summary_line_no_longer_says_evaluations_should_work(monkeypatch, capsys):
    pytest.importorskip("rich")
    _, out = _run(monkeypatch, capsys, _refused, as_json=False)
    assert "evaluations should work" not in out
    assert "no judge reachable: judge-based evaluators will fail" in out
