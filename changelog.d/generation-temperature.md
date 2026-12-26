### Case generation honours an explicit judge temperature of 0

- `generate_adversarial_cases` sampled at 0.7 even when the judge was
  configured with `temperature=0.0`: the Anthropic path used
  `temperature or 0.7`, and the OpenAI chat path always sent 0.7. It now
  sends the temperature set on the `judge` argument, or else on the global
  judge from `configure(...)`, including 0.0. It falls back to 0.7, as
  before, only when neither sets one. Models that accept no temperature
  (OpenAI reasoning models, Claude models that reject it) still get none.
  Google, ollama and litellm generation calls are unchanged.
  Tests: `tests/test_generation_temperature.py`.
