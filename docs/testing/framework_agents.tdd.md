# Framework agents TDD evidence

## Source

User request on 2026-10-23 to add tool-using MetaGPT and InfiAgent runners for
the wearable retrieval benchmark. No external plan file was supplied.

## User journeys

- As a benchmark author, I can give either framework the same question and Parquet tools.
- As an evaluator, I can verify that gold labels never enter the agent prompt.
- As an operator, I receive structured JSON or an actionable error.
- As a maintainer, I can test the harness without installing either external framework or calling an LLM.
- As an evaluator, I can inspect MetaGPT's answer, metric, and inferred date ranges.

## RED/GREEN evidence

| Behavior | RED evidence | GREEN evidence |
|---|---|---|
| Tool and prompt modules | `uv run pytest tests\\framework_agents -q` failed during collection with `ModuleNotFoundError: dsh_py.framework_agents` | Same command: 28 passed |
| Unified CLI | Targeted CLI test failed because `scripts/run_framework_agent.py` did not exist | Dry-run test passes and verifies no `answer`/`gold_query` leakage |
| Windows Unicode output | CLI test exposed `UnicodeEncodeError` under CP1252 | Runner reconfigures stdout/stderr to UTF-8; framework-agent suite passes |
| Fixed-path execution | New test failed because `QUESTIONS_FILE` did not exist and `argparse` remained in the runner | Runner now has top-level fixed constants, no CLI arguments, and runs both frameworks |
| Local OpenAI-compatible endpoint | Adapter test initially failed because no endpoint configuration helper existed | Both modern and legacy OpenAI environment names are set; MetaGPT receives a native runtime LLM config |
| Simple answer protocol | Tests initially failed because `parse_answer` did not exist and adapters still expected `FINAL_JSON` | Agents now emit `ANSWER: <label>`; Python validates the label and builds JSON |
| Direct Parquet batch | Tests initially failed because the runner required nonexistent per-user CSV files | Tools now filter `daily.parquet` by `user_id`; the runner processes every JSONL question and appends resumable results |
| Three-field MetaGPT result | Targeted tests failed to import the missing `parse_agent_output` function | The prompt and parser require `ANSWER`, `METRIC`, and `DATE_RANGE`; comparison ranges become a list |
| Retry incomplete old results | The resume test failed because every old `success` record was skipped | Only success records containing all three parsed fields are skipped |

## Guarantees

| # | Guarantee | Test file | Type | Result |
|---|---|---|---|---|
| 1 | Parquet inspection reports per-user schema and date coverage | `test_wearable_parquet_tools.py` | Unit | PASS |
| 2 | Parquet aggregation supports all benchmark operations and monthly grouping | `test_wearable_parquet_tools.py` | Unit | PASS |
| 3 | Non-Parquet inputs and unknown users/metrics are rejected | `test_wearable_parquet_tools.py` | Security/unit | PASS |
| 4 | Gold fields are removed before prompt construction | `test_runner_support.py`, `test_cli.py` | Unit/integration | PASS |
| 5 | Answer, metric, and one or more inclusive date ranges are parsed from plain key-value output | `test_runner_support.py` | Unit | PASS |
| 6 | MetaGPT adapter uses the narrow tool file and reads structured memory output | `test_adapters.py` | Adapter integration with fake | PASS |
| 7 | InfiAgent adapter uploads only the Parquet and helper module | `test_adapters.py` | Adapter integration with fake | PASS |
| 8 | Runner accepts no `--...` arguments, uses fixed paths, and defaults to MetaGPT only | `test_cli.py` | Integration | PASS |
| 9 | Local base URL, API key, model, and reasoning flag are read without CLI arguments | `test_adapters.py`, `test_cli.py` | Unit/integration | PASS |
| 10 | Invalid labels, missing metrics, malformed dates, and reversed ranges are rejected | `test_runner_support.py`, `test_adapters.py` | Unit/integration | PASS |
| 11 | One run processes all questions for the configured framework and writes JSONL records | `test_cli.py` | Integration | PASS |
| 12 | Old success records missing metric or date ranges are retried | `test_cli.py` | Integration | PASS |

## Coverage and gaps

`uv run --with pytest-cov pytest --cov=dsh_py.framework_agents
--cov-report=term-missing tests/framework_agents -q` passes 31 tests with 81%
statement coverage. `uv run pytest -q` passes the full suite: 170 tests.

Live framework calls were not run because MetaGPT and InfiAgent are
intentionally not installed in the current environment and no paid API call was
authorized. Framework version drift remains an integration risk, especially
for the older InfiAgent pipeline.
