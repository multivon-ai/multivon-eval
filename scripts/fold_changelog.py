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
_VERSION = re.compile(r"^\d+\.\d+\.\d+(?:[.-]?(?:a|b|rc|post|dev)\d+)?$")


def fragment_paths(fragments_dir: Path) -> list[Path]:
    return sorted(
        p for p in fragments_dir.glob("*.md") if p.name.lower() != "readme.md"
    )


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
    paths = fragment_paths(frag_dir)
    problems = [p for path in paths for p in check_fragment(path)]
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if args.check:
        print(f"{len(paths)} fragment(s) OK")
        return 0
    if not args.version or not _VERSION.match(args.version):
        ap.error("give a version such as 0.20.2")
    day = args.date or date.today().isoformat()
    date.fromisoformat(day)  # rejects a malformed date before anything is written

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
