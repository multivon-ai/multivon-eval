### Vision calls report token usage

- `call_vision` (used by the multimodal evaluators and by pdfhell) now
  reports each call's input and output tokens to the active `CostTracker`,
  as text judge calls already did. Before, vision calls recorded nothing, so
  a run that used them showed no usage for those calls. Fields read:
  Anthropic `usage.input_tokens`/`output_tokens`, OpenAI
  `usage.prompt_tokens`/`completion_tokens`, Google
  `usage_metadata.prompt_token_count` and, as output,
  `candidates_token_count` plus `thoughts_token_count` (Google prices
  thinking tokens at the output rate), and Ollama `prompt_eval_count`/`eval_count`.
  A response with no usage records nothing. Cost stays unknown for models
  without a catalog price (Google and local models included); register one
  with `register_pricing`.
