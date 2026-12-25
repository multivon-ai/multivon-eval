### `multivon-eval doctor` says when no judge is reachable

- `doctor` has a new "judge" row. It is OK when a provider key is set,
  when `OPENAI_BASE_URL` names a custom server (not contacted), or when a
  local Ollama server has a model pulled; the Ollama row names the model and
  the `JudgeConfig` to use it. With none of these it is a WARN that names
  the fix: set a key, or run Ollama and `ollama pull <model>`.
- With no judge, the summary line now says judge-based evaluators will
  fail. It used to say "evaluations should work; some optional features
  unavailable", although every judge-based evaluator fails on such a
  machine.
