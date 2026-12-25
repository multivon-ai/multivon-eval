"""Fold changelog.d/ fragments into a dated CHANGELOG.md section.

Every PR adds one file under changelog.d/ instead of editing the top of
`[Unreleased]`, so two open PRs never touch the same lines. The release PR
runs this script once:

    python3 scripts/fold_changelog.py 0.20.2 2026-12-22

It moves whatever is under `## [Unreleased]` (older entries written before
fragments existed) plus every fragment, in file-name order, into a new
`## [0.20.2] — 2026-12-22` section, leaves `[Unreleased]` empty and deletes
the folded fragments. `--check` only validates the fragments.

A fragment is Markdown: one or more `### Heading` blocks, each followed by
bullets, the same shape as an entry under `[Unreleased]`.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNRELEASED = "## [Unreleased]"
_VERSION = re.compile(r"\d+\.\d+\.\d+(?:[.-]?(?:a|b|rc|post|dev)\d+)?")


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def fragment_paths(fragments_dir: Path) -> tuple[list[Path], list[str]]:
    """Return the fragments in name order and the problems with the directory.

    Anything in changelog.d/ other than README.md and *.md fragments is an
    error: a misnamed fragment would otherwise be left out of the release.
    """
    if not fragments_dir.is_dir():
        return [], [f"{fragments_dir.name}/ is missing"]
    paths, problems = [], []
    if not (fragments_dir / "README.md").is_file():
        problems.append(f"{fragments_dir.name}/README.md is missing; restore it from main")
    for p in sorted(fragments_dir.iterdir()):
        if p.name == "README.md":
            continue
        if p.is_symlink():
            problems.append(f"{p.name}: is a symlink; commit the fragment as a file")
        elif p.is_file() and p.suffix == ".md":
            paths.append(p)
        else:
            problems.append(f"{p.name}: not a fragment; name it <topic>.md")
    return paths, problems


def check_fragment(path: Path) -> list[str]:
    """Return the problems with one fragment; an empty list means it is valid."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return [f"{path.name}: empty"]
    problems = []
    if not text.startswith("### "):
        problems.append(f"{path.name}: must start with a '### Heading' line")
    for line in text.splitlines():
        if line.startswith("## ") or line.startswith("# "):
            problems.append(f"{path.name}: only '###' headings are allowed: {line!r}")
    return problems


def fold(changelog: str, fragments: list[str], version: str, day: str) -> str:
    """Return the changelog text with a new dated section below [Unreleased]."""
    start = changelog.find(UNRELEASED + "\n")
    if start < 0:
        raise ValueError(f"no '{UNRELEASED}' line in the changelog")
    body_start = start + len(UNRELEASED) + 1
    nxt = re.search(r"^## \[", changelog[body_start:], re.M)
    body_end = body_start + nxt.start() if nxt else len(changelog)
    if re.search(rf"^## \[{re.escape(version)}\]", changelog, re.M):
        raise ValueError(f"the changelog already has a [{version}] section")
    parts = [changelog[body_start:body_end].strip()] + [f.strip() for f in fragments]
    entries = "\n\n".join(p for p in parts if p)
    if not entries:
        raise ValueError("nothing to release: [Unreleased] and changelog.d/ are empty")
    section = f"## [{version}] \u2014 {day}\n\n{entries}\n\n"
    rest = changelog[body_end:]
    return changelog[:body_start] + "\n" + section + rest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("version", nargs="?")
    ap.add_argument("date", nargs="?", help="YYYY-MM-DD (default: today)")
    ap.add_argument("--check", action="store_true", help="validate fragments only")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    frag_dir = args.root / "changelog.d"
    paths, problems = fragment_paths(frag_dir)
    problems += [p for path in paths for p in check_fragment(path)]
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if args.check:
        print(f"{len(paths)} fragment(s) OK")
        return 0
    if not args.version or not _VERSION.fullmatch(args.version):
        ap.error("give a version such as 0.20.2")
    day = args.date or date.today().isoformat()
    # The regex first: on 3.11+ fromisoformat also takes 20261222 and 2026-W52-2.
    try:
        valid_day = bool(_DATE.fullmatch(day)) and date.fromisoformat(day) is not None
    except ValueError:
        valid_day = False
    if not valid_day:
        ap.error(f"date must be YYYY-MM-DD, got {day!r}")

    changelog_path = args.root / "CHANGELOG.md"
    old = changelog_path.read_text(encoding="utf-8")
    try:
        new = fold(old, [p.read_text(encoding="utf-8") for p in paths], args.version, day)
    except ValueError as e:
        print(f"fold_changelog: {e}", file=sys.stderr)
        return 1
    changelog_path.write_text(new, encoding="utf-8")
    for p in paths:
        p.unlink()
    print(f"folded {len(paths)} fragment(s) into [{args.version}] \u2014 {day}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
