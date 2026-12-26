### Bedrock model ids get the same temperature rule as first-party ids

- On the `anthropic` SDK 0.x and 1.x, the check that keeps `temperature` off
  Claude 4.7 and later models read only first-party ids such as
  `claude-sonnet-5-5`. A Bedrock id (`anthropic.claude-opus-4-7`,
  `us.anthropic.claude-sonnet-5-5`, or an inference-profile ARN ending in
  one) did not match, so `AnthropicAdapter`, case generation and `discover`
  sent `temperature` for those models and got a 400. (Anthropic judges send
  no sampling parameters on any SDK, so they were not affected.) The
  `anthropic.` prefix, a cross-region group before it (`us.`, `global.`)
  and an ARN up to its last `/` are now removed before the check. Older
  models on Bedrock (`anthropic.claude-sonnet-4-5-20250929-v1:0`) still get
  `temperature` on SDK 0.x and 1.x. SDK 2.x sends it for no model, as
  before. Tests: `tests/test_anthropic_model_prefixes.py`.
