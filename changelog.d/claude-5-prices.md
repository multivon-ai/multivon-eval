### Cost estimates for Claude Opus 5.5, Sonnet 5.5 and Fable 5.2

- The basic-text price catalog had no Claude 5.x entries, so `report.costs`
  and pdfhell's usage block showed an unknown cost for judges and models on
  them. Added `claude-opus-5-5` ($4 / $20 per million input / output
  tokens), `claude-sonnet-5-5` ($2 / $10) and `claude-fable-5-2` ($8 / $40),
  read from Anthropic's pricing page on 2026-12-26. Like the other catalog
  rows, these are base rates for uncached text, with no batch, cache or
  regional pricing.
- `claude-haiku-5-5` stays unpriced: its rate depends on whether the prompt
  is up to or over 100,000 tokens, and one flat rate would be wrong for one
  of the two. Use `register_pricing` for it.
  Tests: `tests/test_claude5_prices.py`.
