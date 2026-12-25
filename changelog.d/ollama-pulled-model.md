### Fixed

- Projects from `multivon-eval init -t rag`, `agent`, `regulated` and
  `conversation` configured the judge as `model="llama3"` whenever a local
  Ollama answered, even if llama3 was not pulled, so the first judge call
  failed. They now ask Ollama's `/api/tags` for a pulled model (text models
  before embedding and vision ones) and use it. An Ollama with no models
  pulled counts as no judge: the `agent` template keeps its offline path, and
  the others raise `JudgeUnavailable` with the setup hint at `suite.run()`.

### Added

- `multivon_eval.local_judge.ollama_model(base_url, timeout)`: name of a model
  the Ollama server behind an OpenAI-compatible `base_url` has pulled, or "".
  The keyless demo (`python -m multivon_eval`) uses it too.
