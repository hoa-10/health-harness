# Jev/Laya-only routing — TDD evidence

## User journey

As a benchmark operator, tier selection is made only by Jev or local Laya, never by the executor model being evaluated.

## RED

`uv run --offline python -m pytest tests/orchestration/test_router.py -q`

Three intended failures proved that configured Laya overrode Jev, a missing decision backend silently selected `medium`, and `use_jev=False` invoked executor self-routing.

`uv run --offline python -m pytest tests/wearable/test_vague_qa.py -q`

The benchmark configuration still had `USE_JEV=False`, contrary to the Jev-first policy.

## Guarantees

| Guarantee | Test | Type |
|---|---|---|
| A real Jev key is preferred even when Laya is configured | `test_jev_key_is_not_overridden_by_configured_laya` | integration |
| Missing Jev and Laya fails before any executor request | `test_runner_without_jev_or_laya_fails_before_executor_llm` | integration |
| Explicitly disabling Jev forces Laya and never self-routes | `test_runner_without_jev_forces_laya_and_never_self_routes` | integration |
| Automatic routing selects Jev first and Laya when the Jev key is absent | `test_runner_prefers_jev_then_falls_back_to_laya` | integration |
| A Jev HTTP failure falls back to configured Laya | `test_jev_runtime_failure_falls_back_to_laya` | integration |
| If both decision backends fail, execution stops before the executor LLM runs | `test_runner_stops_when_both_decision_backends_fail` | integration |
| Vague-QA enables the Jev-first policy | `test_neutral_harmness_run_uses_an_isolated_result_file` | unit |

## GREEN and regression

- Focused: `uv run --offline python -m pytest tests/orchestration/test_router.py tests/wearable/test_vague_qa.py tests/test_scripts_layout.py -q` → `33 passed`.
- Full suite: `uv run --offline python -m pytest -q` → `233 passed, 1 warning`.
- Coverage: focused router/runner coverage → `93%` total (`router.py` 97%, `runner.py` 90%).

The warning is the existing Windows asyncio closed-pipe cleanup warning and does not fail the suite.
