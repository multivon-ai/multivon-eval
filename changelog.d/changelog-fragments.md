### Changelog entries live in `changelog.d/` until release

- Contributors: each PR now adds its changelog entry as one file under
  `changelog.d/` instead of editing the top of `[Unreleased]` in
  CHANGELOG.md, so open PRs no longer conflict with each other on the
  changelog. The release PR runs `python3 scripts/fold_changelog.py
  <version> <date>` to move the fragments into the dated section. No change
  to the package.
