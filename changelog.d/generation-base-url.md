### Case generation and `discover` use the judge's `base_url`

- With a judge set as `JudgeConfig(provider="openai", base_url=...)`, the
  way a local Ollama, LM Studio or vLLM judge is configured (and what the
  `init` templates set up for Ollama), judging went to that server but
  `generate_adversarial_cases` and `discover` built a plain `openai.OpenAI()`
  and sent their calls to api.openai.com. They now use the judge's
  `base_url`, and the same placeholder key judging uses when
  `OPENAI_API_KEY` is not set. They keep the SDK's own timeout rather than
  the judge's 30 s, because a generation reply can run to 4000 tokens.
  Without a `base_url` the client is built as before.
  Tests: `tests/test_openai_base_url_generation.py`.
