### ToolCallAccuracy says "called out of order" instead of "missing"

- With `require_order=True`, an expected tool that the agent called, but in
  the wrong order, was listed under `Missing tools`. For calls
  `[lookup_order, refund_order]` against expected
  `[refund_order, lookup_order]` the reason said
  `Missing tools: ['lookup_order']`. It now says
  `Called out of order: ['lookup_order']`, and `Missing tools` lists only
  expected tools with no unused call in the trace (repeated tools are counted
  per occurrence). Scores are unchanged.
  Tests: `tests/test_tool_call_order_reason.py`.
