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
- An Ollama server with only embedding models pulled counts as no judge:
  the row is a WARN that says so. Embedding models are recognised by name:
  any name containing "embed" (`nomic-embed-text`, `mxbai-embed-large`)
  and the `bge-`, `all-minilm` and `paraphrase-multilingual` families.
  An embedding model named otherwise is not detected.
  `local_judge.ollama_model()` no longer returns an embedding model, so the
  `init` templates and the keyless demo do not configure one as the judge
  either; before, such a model failed on the first chat call.
