# Compact tool-description usage hints

## User journey

As a health-data subagent, I need each available tool description to state briefly when to use it, so I can distinguish overlapping tools without expanding the prompt significantly.

## RED / GREEN evidence

| Guarantee | Test | Type | Result |
|---|---|---|---|
| Every tool exposed to a subagent contains exactly one `Use when` hint | `tests/wearable/test_wearable.py::test_exposed_tool_descriptions_add_one_compact_usage_hint` | Unit | PASS |
| Each exposed description stays within 60 words | Same test | Context-budget regression | PASS |

The focused test initially failed because none of the descriptions had the required usage hint. After updating only the exposed tool descriptions, the focused test passed, the wearable suite produced `26 passed`, and the full suite produced `254 passed, 1 warning`.

## Scope

Only descriptions of tools currently assigned to subagents were changed. Benchmark-calibrated tools excluded by `EXCLUDED_BENCHMARK_TOOLS` were left unchanged. The remaining warning is the existing Windows asyncio closed-pipe warning in a pipeline error-path test.
