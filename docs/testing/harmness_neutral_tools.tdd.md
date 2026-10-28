# Harmness neutral tools — TDD evidence

## User journey

No plan file was supplied. As a benchmark author, I want Harmness agents to
receive neutral calculations rather than tools fitted on WearableQA answers, so
their score reflects data retrieval and reasoning.

## Guarantees

| Guarantee | Test | Type | Result |
|---|---|---|---|
| No Harmness agent or writer receives calibrated, health-oracle, or option-matching tools | `test_agents_do_not_receive_benchmark_calibrated_or_answer_matching_tools` | unit | PASS |
| Prompts tell agents to interpret numbers rather than copy labels | `test_prompts_require_numeric_reasoning_instead_of_calibrated_labels` | unit | PASS |
| Raw lagged and pairwise Spearman tools return coefficients and overlap counts without fitted judgements | `test_raw_relationship_tools_return_numbers_without_calibrated_judgements` | unit | PASS |
| The raw relationship tools are available through the normal tool registry | `test_raw_relationship_tools_are_exposed_by_the_registry` | integration | PASS |
| Neutral Harmness runs write to a distinct protocol/output instead of resuming legacy results | `test_neutral_harmness_run_uses_an_isolated_result_file` | unit | PASS |

## RED and GREEN evidence

- RED: `uv run python -m pytest tests/orchestration/test_agents.py tests/wearable/test_wearable.py -q`
  produced four intended failures: the exclusion contract and raw relationship
  functions/tools did not yet exist, and prompts still advertised label matching.
- GREEN: the same focused command completed with `22 passed`.
- A second RED/GREEN cycle isolated benchmark output: the new test first failed
  because no neutral protocol existed, then passed after adding the protocol and
  distinct result path.
- Regression: `uv run python -m pytest -q` completed with `199 passed` and one
  pre-existing Windows asyncio closed-pipe warning.

## Coverage and known gaps

The project environment does not include `pytest-cov`, so line coverage was not
measured. Live model quality is intentionally not claimed by these deterministic
tests; it requires a fresh benchmark run under the new tool protocol.

