"""`suite.run(verbose=False)` with save_* arguments prints nothing.

The README quickstart passes `save_json`, `save_html` and `verbose=False`
and shows only its own summary line as output. Paths set by the CLI through
MULTIVON_JSON_OUTPUT / MULTIVON_HTML_OUTPUT are still announced, because
the person running the CLI did not write the run() call.
"""
from __future__ import annotations

import pytest

from multivon_eval import EvalCase, EvalSuite, ExactMatch


def _suite() -> EvalSuite:
    suite = EvalSuite("quiet")
    suite.add_cases([EvalCase(input="a", expected_output="A")])
    suite.add_evaluators(ExactMatch())
    return suite


def _run(tmp_path, **kwargs):
    return _suite().run(
        lambda s: s.upper(),
        save_json=str(tmp_path / "r.json"),
        save_html=str(tmp_path / "r.html"),
        save_junit_xml=str(tmp_path / "r.xml"),
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _no_cli_env(monkeypatch):
    monkeypatch.delenv("MULTIVON_JSON_OUTPUT", raising=False)
    monkeypatch.delenv("MULTIVON_HTML_OUTPUT", raising=False)


def test_quiet_run_prints_nothing_but_still_saves(tmp_path, capsys):
    report = _run(tmp_path, verbose=False)
    assert capsys.readouterr().out == ""
    assert report.passed == 1
    for name in ("r.json", "r.html", "r.xml"):
        assert (tmp_path / name).stat().st_size > 0


def test_verbose_run_announces_saved_files(tmp_path, capsys):
    _run(tmp_path, verbose=True)
    out = capsys.readouterr().out
    assert "JSON report saved" in out
    assert "HTML report saved" in out
    assert "JUnit XML saved" in out


def test_cli_env_paths_are_announced_even_when_quiet(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MULTIVON_JSON_OUTPUT", str(tmp_path / "cli.json"))
    _suite().run(lambda s: s.upper(), verbose=False)
    assert "JSON report saved" in capsys.readouterr().out
    assert (tmp_path / "cli.json").stat().st_size > 0
