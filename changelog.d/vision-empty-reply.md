### Vision calls with no text in the reply raise instead of returning ""

- `call_vision` returned an empty string when the Google, OpenAI or Ollama
  reply had no text, so callers scored "" as the model's answer and a run
  could report an API error rate of 0 while many answers were empty. Such a
  reply now raises `JudgeUnavailable` naming
  the provider's finish reason, Google's block reason or OpenAI's refusal
  text; when the output budget ran out (`MAX_TOKENS`, `length`) the message
  says to raise `max_tokens`. Token usage is still recorded first, because
  the call was billed. pdfhell records the error as an `[error]` row, which
  it counts as an API error and keeps out of accuracy. The multimodal
  evaluators already raised `JudgeUnavailable` for an empty verdict; the
  message now gives the reason. Tests: `tests/test_vision_empty_reply.py`.
