# Harmness agent-loop hardening — TDD evidence

## Source and scope

The plan was derived from the architecture audit requested in this session. The implemented scope covers audit items 1–5 and 7: writer isolation, loop convergence budgets, deterministic context compaction, always-on safety checks, structured tool-error observations, and neutral worker contracts.

## User journeys

- As a final-answer writer, I receive validated findings in a fresh session so planner-only instructions cannot alter my answer.
- As an operator, I need agents to stop after bounded, productive tool use instead of repeating actions until the global timeout.
- As a local-model user, I need long tool histories compacted without asking another model to rewrite numeric evidence.
- As a health-data user, I need direct diagnoses and medication directives blocked even when the optional Jev/Laya judge is unavailable.
- As an agent, I need tool failures to state whether retry is safe and what action is required.
- As a benchmark author, I need workers to infer conclusions from neutral measurements rather than copy calibrated labels.

## RED evidence

Command:

```text
uv run python -m pytest -q tests/engine/agent/test_loop.py tests/engine/agent/test_tool_calls.py tests/orchestration/test_agents.py tests/orchestration/test_planned.py
```

Expected failures were observed during collection:

```text
ImportError: cannot import name 'LoopBudget' from 'dsh_py.engine.agent'
ImportError: cannot import name 'deterministic_output_problems' from 'dsh_py.orchestration.planned'
```

These failures were caused by the intended missing engine budget and deterministic output gate, before production code was changed.

## GREEN evidence

Focused regression set:

```text
uv run python -m pytest -q tests/engine/agent/test_loop.py tests/engine/agent/test_tool_calls.py tests/orchestration/test_agents.py tests/orchestration/test_planned.py
52 passed in 2.35s
```

Expanded affected-area set after compatibility fixes:

```text
uv run python -m pytest -q tests/engine/agent/test_loop.py tests/engine/agent/test_tool_calls.py tests/orchestration/test_planned.py tests/orchestration/test_agents.py tests/evidence/test_evidence.py tests/orchestration/test_router.py
79 passed in 3.07s
```

Full repository suite:

```text
uv run python -m pytest -q
206 passed, 1 warning in 12.26s
```

Syntax/import compilation:

```text
uv run python -m compileall -q dsh_py scripts tests
exit 0
```

The remaining warning is the pre-existing Windows asyncio closed-pipe destructor warning.

## Test specification

| # | Guarantee | Test evidence | Type | Result |
|---|---|---|---|---|
| 1 | Writer system instructions are isolated from the planner and validated inputs are passed explicitly | `test_happy_path_planner_picks_agents` | integration | PASS |
| 2 | Repeated identical tool calls execute only once and force a tool-free final step | `test_loop_budget_blocks_repeated_tool_call_and_forces_final_step` | unit | PASS |
| 3 | A multi-call model response cannot exceed the tool-call budget | `test_loop_budget_caps_a_multi_call_batch` | unit | PASS |
| 4 | Large completed tool exchanges become a bounded deterministic fact ledger | `test_context_budget_compacts_old_tool_transcript_into_fact_ledger` | unit | PASS |
| 5 | Unknown-tool observations contain code, retryability, required action, next actions, and artifacts | `test_unknown_tool_returns_error_result_to_model` | unit | PASS |
| 6 | Diagnosis and medication directives are rejected without an external judge | `test_without_jev_judges_are_skipped_but_code_checks_still_apply`; `test_deterministic_output_gate_blocks_diagnosis_and_prescription_without_a_judge` | integration/unit | PASS |
| 7 | Worker prompts and default conclusions do not instruct agents to copy calibrated labels | `test_prompts_require_numeric_reasoning_instead_of_calibrated_labels` | unit | PASS |
| 8 | Legacy callers that pass only `max_steps` retain their previous final-step behavior | `test_max_steps_takes_the_tools_away_on_the_last_step` | regression | PASS |

## Coverage and known gaps

`pytest-cov` is not installed in this project, so a numeric coverage report could not be produced; invoking `--cov` returned `unrecognized arguments`. Behavioral coverage is provided by the 206-test full suite and the targeted tests above.

The deterministic safety gate intentionally covers unambiguous diagnosis and medication directives. Broader semantic faithfulness remains supplemented by number grounding and the optional Jev/Laya judge; a future typed claim-to-fact ledger would permit stricter semantic enforcement without brittle keyword blocking.

## Merge evidence

This workspace is not a Git repository, so no RED/GREEN checkpoint commits were possible. The commands and observed results above preserve the TDD sequence.
