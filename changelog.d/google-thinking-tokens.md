### Google text judges count thinking tokens

- The Google text judge (sync and async) recorded only
  `usage_metadata.candidates_token_count` as output tokens and dropped
  `thoughts_token_count`, so a thinking model's judge calls were undercounted
  in `report.costs` and their estimated cost was too low. Both counts are now
  recorded as output tokens, as the vision path does, because Google bills
  thinking tokens at the output rate. A missing or `None` count is treated as
  0. Tests: `tests/test_google_judge_usage.py`.
