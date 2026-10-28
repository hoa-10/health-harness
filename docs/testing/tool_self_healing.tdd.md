# Tool self-healing TDD evidence

## Contract

- A successful tool result remains a normal model-visible `tool` observation.
- A retryable failure (`UNKNOWN_TOOL`, `INVALID_ARGUMENTS`, `TOOL_TIMEOUT`, or `TOOL_ERROR`)
  is returned as structured evidence containing the failed tool, cause, available alternatives,
  and an instruction to analyze before choosing another tool or corrected arguments.
- One recovery round is allowed by default. The exact failed name/argument call remains blocked,
  and a second failed round forces a tool-free final response.
- Terminal policy/abort/budget failures are never self-healed.

## RED

The initial focused tests failed because `LoopBudget` had no `max_recovery_attempts` and the
first easy-level tool failure immediately exhausted both error and no-progress budgets.

## GREEN

- `test_retryable_tool_failure_is_returned_to_model_then_alternative_tool_recovers`
- `test_self_healing_stops_after_recovery_budget_is_exhausted`
- Updated the unknown-tool observation contract and the existing repeated-call audit test.

Verification: `uv run pytest -q` -> **214 passed**.

Coverage tooling is not installed in the project environment (`pytest-cov` and the `coverage`
command are unavailable), so no new coverage percentage is claimed for this change.
