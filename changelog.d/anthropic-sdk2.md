### Anthropic judges failed on the current `anthropic` SDK

- Correction: since the `anthropic` SDK 2.0.0 (2026-10-21), every Anthropic
  judge call failed with `400 temperature: Extra inputs are not permitted`, on
  every Claude model, old and new: SDK 2.x sends API version 2026-10-21, which
  rejects `temperature` everywhere, and Claude 4.7 and later models accept only
  the default on any version. `multivon-eval` requires `anthropic>=0.40.0`, so a
  fresh install got SDK 2.x and an LLM judge that could not run. Anthropic judges
  (text and vision) now send no sampling parameters and sample with the provider
  default, so a case can get a different verdict on another run; the judge docs
  say how to measure that. Found by the 2026-12-20 pdfhell model-refresh pilot:
  every `claude-sonnet-5-5` call errored, and pdfhell reported an API error rate
  of 1.0 rather than a score.
- Anthropic replies are read from their `text` blocks. The old code read
  `content[0].text`, which raised when a model thought before answering, so such
  calls failed as judge errors. A judge reply with no text (cut off by
  `max_tokens`, a refusal, or any other stop reason) is now a judge error that
  names the stop reason, not an empty verdict, in the text and vision judges, case
  generation and `discover`.
- The Anthropic model adapter, case generation and `discover` send `temperature`
  only where the API still accepts it (an older model on SDK 0.x or 1.x; on 1.x it
  travels in `extra_body`, because 1.x has no keyword for it), and never when the
  SDK version cannot be read. They and `doctor` read replies from their text
  blocks; `doctor` sends no `temperature` and now allows 64 tokens.
