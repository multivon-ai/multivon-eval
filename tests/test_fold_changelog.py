"""scripts/fold_changelog.py folds changelog.d/ fragments into a dated section."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "fold_changelog.py"
_spec = importlib.util.spec_from_file_location("fold_changelog", _SCRIPT)
fc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc)

HEAD = "# Changelog\n\nIntro.\n\n"
OLD = "## [0.20.0] \u2014 2026-09-21\n\n### Old\n\n- old entry\n"


def _repo(tmp_path: Path, unreleased: str, fragments: dict[str, str]) -> Path:
    (tmp_path / "CHANGELOG.md").write_text(
        HEAD + "## [Unreleased]\n\n" + unreleased + OLD, encoding="utf-8"
    )
    d = tmp_path / "changelog.d"
    d.mkdir()
    (d / "README.md").write_text("# how to\n", encoding="utf-8")
    for name, text in fragments.items():
        (d / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_folds_unreleased_and_fragments_in_name_order(tmp_path):
    root = _repo(
        tmp_path,
        "### Legacy entry\n\n- written before fragments\n\n",
        {"b-second.md": "### B\n\n- b\n", "a-first.md": "### A\n\n- a\n"},
    )
    assert fc.main(["0.20.2", "2026-12-22", "--root", str(root)]) == 0
    expected = (
        HEAD
        + "## [Unreleased]\n\n"
        + "## [0.20.2] \u2014 2026-12-22\n\n"
        + "### Legacy entry\n\n- written before fragments\n\n"
        + "### A\n\n- a\n\n"
        + "### B\n\n- b\n\n"
        + OLD
    )
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == expected
    left = sorted(p.name for p in (root / "changelog.d").iterdir())
    assert left == ["README.md"]


def test_fragments_only(tmp_path):
    root = _repo(tmp_path, "", {"x.md": "### X\n\n- x\n"})
    assert fc.main(["0.21.0", "2027-01-05", "--root", str(root)]) == 0
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [Unreleased]\n\n## [0.21.0] \u2014 2027-01-05\n\n### X\n\n- x\n\n## [0.20.0]" in text


def test_nothing_to_release_changes_nothing(tmp_path):
    root = _repo(tmp_path, "", {})
    before = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert fc.main(["0.20.2", "2026-12-22", "--root", str(root)]) == 1
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == before


def test_existing_version_is_refused_and_fragments_kept(tmp_path):
    root = _repo(tmp_path, "", {"x.md": "### X\n\n- x\n"})
    assert fc.main(["0.20.0", "2026-12-22", "--root", str(root)]) == 1
    assert (root / "changelog.d" / "x.md").exists()


@pytest.mark.parametrize(
    "text",
    ["", "- a bullet with no heading\n", "### Ok\n\n## [0.1.0]\n", "# Title\n"],
)
def test_check_rejects_malformed_fragments(tmp_path, text):
    root = _repo(tmp_path, "", {"bad.md": text})
    before = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert fc.main(["--check", "--root", str(root)]) == 1
    assert fc.main(["0.20.2", "2026-12-22", "--root", str(root)]) == 1
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == before


@pytest.mark.parametrize("name", ["topic.txt", "topic", "topic.MD.bak"])
def test_non_md_file_in_fragments_dir_is_refused(tmp_path, name, capsys):
    # A misnamed fragment must fail --check, not vanish from the release.
    root = _repo(tmp_path, "", {"x.md": "### X\n\n- x\n", name: "### Y\n\n- y\n"})
    before = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert fc.main(["--check", "--root", str(root)]) == 1
    assert name in capsys.readouterr().err
    assert fc.main(["0.20.2", "2026-12-22", "--root", str(root)]) == 1
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == before
    assert (root / "changelog.d" / "x.md").exists()


@pytest.mark.parametrize("broken", [False, True])
def test_symlinked_fragment_is_refused(tmp_path, capsys, broken):
    # A link could pull a file from outside changelog.d/ into the changelog and
    # then unlink it; a broken link must not be told to rename itself.
    root = _repo(tmp_path, "", {"x.md": "### X\n\n- x\n"})
    target = tmp_path / "outside.md"
    if not broken:
        target.write_text("### Outside\n\n- o\n", encoding="utf-8")
    (root / "changelog.d" / "link.md").symlink_to(target)
    before = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert fc.main(["--check", "--root", str(root)]) == 1
    err = capsys.readouterr().err
    assert "link.md: is a symlink" in err
    assert "name it" not in err
    assert fc.main(["0.20.2", "2026-12-22", "--root", str(root)]) == 1
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == before
    assert target.exists() is not broken


def test_missing_fragments_dir_is_refused(tmp_path, capsys):
    root = _repo(tmp_path, "### Legacy\n\n- l\n\n", {})
    shutil.rmtree(root / "changelog.d")
    assert fc.main(["--check", "--root", str(root)]) == 1
    assert "changelog.d" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["v0.20.2", "2026-12-22"],
        ["0.20.2", "22-12-2026"],
        ["0.20.2", "20261222"],  # date.fromisoformat accepts this on 3.11+
        ["0.20.2", "2026-W52-2"],  # ISO week date, also accepted on 3.11+
        ["0.20.2", "2026-02-30"],
    ],
)
def test_bad_version_or_date_writes_nothing(tmp_path, argv):
    root = _repo(tmp_path, "", {"x.md": "### X\n\n- x\n"})
    before = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        fc.main(argv + ["--root", str(root)])
    assert exc.value.code == 2  # argparse usage error, not a traceback
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == before
    assert (root / "changelog.d" / "x.md").exists()


def test_missing_readme_is_refused(tmp_path, capsys):
    # A PR that deletes changelog.d/README.md must fail --check, not pass it.
    root = _repo(tmp_path, "", {"x.md": "### X\n\n- x\n"})
    (root / "changelog.d" / "README.md").unlink()
    assert fc.main(["--check", "--root", str(root)]) == 1
    assert "README.md" in capsys.readouterr().err


@pytest.mark.parametrize("version", ["0.20.2\n", "0.20.2 ", " 0.20.2"])
def test_version_with_surrounding_whitespace_is_refused(tmp_path, version):
    # re.match with $ accepted a trailing newline.
    root = _repo(tmp_path, "", {"x.md": "### X\n\n- x\n"})
    before = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        fc.main([version, "2026-12-22", "--root", str(root)])
    assert exc.value.code == 2
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == before


def test_repo_fragments_are_valid():
    # Every fragment committed to this repo must fold cleanly at release time.
    assert fc.main(["--check"]) == 0


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_two_fragment_only_branches_merge_without_conflict(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=test",
             "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    _repo(tmp_path, "### Legacy\n\n- l\n\n", {})
    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "base")
    for name in ("one", "two"):
        git("switch", "-qc", name, "main")
        (tmp_path / "changelog.d" / f"{name}.md").write_text(f"### {name}\n\n- {name}\n")
        git("add", "-A")
        git("commit", "-qm", name)
    git("switch", "-q", "main")
    git("merge", "-q", "--no-edit", "one")
    git("merge", "-q", "--no-edit", "two")  # check=True: a conflict raises
    names = sorted(p.name for p in (tmp_path / "changelog.d").glob("*.md"))
    assert names == ["README.md", "one.md", "two.md"]
