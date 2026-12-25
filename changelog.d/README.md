# Changelog fragments

Each PR with a user-visible change adds one file here instead of editing
`CHANGELOG.md`. Two PRs that each add their own file cannot conflict.

- Name: `<short-topic>.md`, for example `pairwise-judge-errors.md`. Use the
  branch topic so names do not collide.
- Content: one or more `### Heading` blocks with bullets, the same shape as an
  entry under `[Unreleased]` in `CHANGELOG.md`. No `#` or `##` headings.

The release PR runs `python3 scripts/fold_changelog.py <version> <YYYY-MM-DD>`,
which moves `[Unreleased]` and every fragment (in file-name order) into a dated
section and deletes the fragments. `python3 scripts/fold_changelog.py --check`
validates the fragments without changing anything.
