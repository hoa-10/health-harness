# 9Router provider — TDD evidence

## User journey

As a benchmark operator, I can select a local 9Router OpenAI-compatible endpoint without putting its API key in source code.

## RED

`uv run --offline python -m pytest tests/orchestration/test_router.py -q`

Test collection failed because `nine_router` and `provider_by_name` did not yet exist.

A second RED test showed that the `.sh` entrypoint could not import because it still depended on the archived `scripts/run_wearableqa.py`; the shared two-line configuration was made local to the current entrypoint.

## Test specification

| Guarantee | Test | Type |
|---|---|---|
| 9Router reads URL, key, and model from environment and supplies every harness role | `test_nine_router_provider_reads_environment_without_hardcoding_secret` | unit |
| Both common 9Router names resolve and unknown provider names fail clearly | `test_provider_by_name_supports_nine_router_aliases` | unit |
| The active E2E entrypoint imports without depending on archived scripts | `test_current_e2e_entrypoint_does_not_import_archived_scripts` | integration |
| `HARNESS_PROVIDER` loaded at runtime can select 9Router for Vague-QA | `test_runtime_environment_can_select_nine_router` | integration |

## GREEN and regression

- Focused after wiring both entrypoints: `uv run --offline python -m pytest tests/wearable/test_vague_qa.py tests/test_scripts_layout.py tests/orchestration/test_router.py -q` → `29 passed`.
- Full suite: `uv run --offline python -m pytest -q` → `229 passed, 1 warning`.
- Coverage: `uv run --offline --with pytest-cov python -m pytest tests/orchestration/test_router.py --cov=dsh_py.llm.providers --cov-report=term-missing -q` → `95%` provider coverage.

The warning is the existing Windows asyncio closed-pipe cleanup warning; it does not fail the suite.
