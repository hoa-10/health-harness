# Gemini tool-schema compatibility and benchmark resume

## Source and user journey

This change was derived from the live 9Router benchmark failure rather than a separate plan file.

As a benchmark operator, I want provider-specific tool-schema rejection to be avoided and recovered through the configured fallback chain, so that a long resumable run is not interrupted by one incompatible upstream model.

## RED / GREEN evidence

| Guarantee | Test | Type | Result |
|---|---|---|---|
| Model-facing wearable schemas contain no empty enum member rejected by Gemini | `tests/wearable/test_wearable.py::test_model_facing_tool_schemas_do_not_contain_empty_enum_values` | Unit | PASS |
| A 9Router HTTP 400 function-schema rejection falls back to the next configured model | `tests/orchestration/test_router.py::test_make_llm_falls_back_after_upstream_tool_schema_rejection` | Unit | PASS |

RED command: `python -m pytest <the two tests above> -q` produced two intended failures: the empty comparator enum was present and HTTP 400 did not fall back.

GREEN command: the same focused command produced `2 passed`. Related suites produced `102 passed`; after the launcher and provider-exhaustion regression tests were added, the full suite produced `253 passed, 1 warning`.

## Implementation

- `QueryArgs.comparator` now represents absence as null/omitted instead of an empty-string enum member.
- 9Router classifies HTTP 400 function/tool-schema dialect rejection as eligible for the existing per-role model fallback chain. Authentication and ordinary malformed-request failures remain non-retryable.
- The Windows launcher now validates that a Python candidate can actually execute and accepts an explicit `-Python` override, instead of trusting a stale `.venv\\Scripts\\python.exe` merely because the file exists.
- Upstream 402/429/503, depleted credit, quota, and timed-reset failures are treated as infrastructure outages. The current item is not appended as a wrong answer, and `-RerunFailed` can revisit previously saved answerless rows after service returns.

## Coverage and known gaps

The repository has no configured coverage command or threshold report. The full existing suite passed. The remaining warning is an existing Windows asyncio closed-pipe warning in a tool-pipeline error-path test and is unrelated to this change.
