# Neutral SDK tools v2 — TDD evidence

## Source and user journey

No plan file was supplied. The journey was derived from the benchmark review:
as a benchmark author, I want both SDK agents to receive only neutral wearable
calculations so their score measures tool selection and reasoning rather than an
answer oracle.

## Task report

| Guarantee | Test | Type | Result |
|---|---|---|---|
| Only `inspect_data`, `analyze_metric`, and `analyze_relationship` are exposed | `test_toolbox_exposes_only_neutral_calculation_tools` | unit | PASS |
| Analysis outputs do not expose pre-interpreted labels or descriptions | `test_analysis_tools_remove_preinterpreted_labels_and_descriptions` | unit | PASS |
| Tool-call and duplicate-call limits still apply | `test_toolbox_hard_limits_calls_and_repeated_arguments` | unit | PASS |
| Legacy oracle-assisted results are not resumed as neutral-tool results | `test_resume_keys_only_skip_successful_rows` | unit | PASS |
| The neutral protocol writes to a distinct output file | `test_default_configuration_targets_full_wearableqa_benchmark` | unit | PASS |

## RED and GREEN evidence

- RED: `uv run python -m pytest tests/sdk_agents/test_run_sdk_agents.py -q`
  produced 3 intended failures because five tools were still exposed and
  interpreted fields were still returned. A second RED run produced 2 intended
  failures before the protocol identifier and isolated output were implemented.
- GREEN: the same targeted command completed with `13 passed`.
- Regression: `uv run python -m pytest -q` completed with `194 passed` and one
  pre-existing Windows asyncio closed-pipe warning.

## Coverage and known gaps

The environment does not include `pytest-cov`, so line coverage could not be
measured (`--cov` was reported as an unrecognized argument). The complete test
suite and the focused unit suite both pass. Live SDK/llama.cpp calls remain an
HPC integration check and are intentionally not exercised by local unit tests.

