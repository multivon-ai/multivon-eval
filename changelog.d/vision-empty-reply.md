### Vision calls with no text in the reply raise instead of returning ""

- `call_vision` returned an empty string when the Google, OpenAI or Ollama
  reply had no text, so callers scored "" as the model's answer and a run
  could report an API error rate of 0 while many answers were empty. Such a
  reply now raises `JudgeUnavailable` naming the provider's finish reason or
  Google's block reason; when the output budget ran out (`MAX_TOKENS`,
  `length`) the message says to raise `max_tokens`. An OpenAI reply with no
  choices raises the same way. Token usage is still recorded first, because
  the call was billed.
- An OpenAI refusal (`message.refusal` set, no content) is the model's
  answer, not a failed call: `call_vision` returns the refusal text.
- What changes in pdfhell: an empty reply used to count as a refusal (its
  refusal check treats output under 4 characters as one). It now becomes an
  `[error]` row and counts in the API error rate instead. Either way the row
  is a miss in the pass rate. The multimodal evaluators already raised
  `JudgeUnavailable` for an empty verdict; the message now gives the reason.
  Tests: `tests/test_vision_empty_reply.py`.
