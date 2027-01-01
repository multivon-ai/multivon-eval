### Cost estimates for Claude Opus 5.6 and Sonnet 5.6

- Added `claude-opus-5-6` ($4 / $20 per million input / output tokens) and
  `claude-sonnet-5-6` ($2 / $10) to the basic-text price catalog, so
  `report.costs` and pdfhell's usage block no longer show an unknown cost for
  the current Opus and Sonnet. Id and price come from the "Latest models"
  table of Anthropic's models overview page, read on 2027-01-01. Base rates
  for uncached text only, like the other rows.
- The `multivon_eval.vision` module docstring listed Claude 3 and 4 models
  as the supported set. It now states the rule the code applies: known
  text-only names are refused, every other model name is sent to the
  provider.
