# SDK benchmark Codex timeout cleanup — TDD evidence

## User journey

No plan file was supplied. As a benchmark operator, I want an ambiguous model
response to be rejected without scanning reasoning text, and I want a timed-out
Codex turn explicitly interrupted so it cannot keep MCP/model work alive behind
subsequent benchmark items.

## Guarantees

| Guarantee | Test | Type | Result |
|---|---|---|---|
| Markdown output such as `Answer: **B**` is parsed even if reasoning mentions another option letter | `test_parse_answer_accepts_concise_output_and_rejects_ambiguity` | unit | PASS |
| Reasoning text containing option letters but no final answer is rejected | `test_parse_answer_accepts_concise_output_and_rejects_ambiguity` | unit | PASS |
| A Codex turn exceeding its deadline receives `interrupt()` before the timeout is surfaced | `test_codex_turn_is_explicitly_interrupted_on_timeout` | async unit | PASS |

## RED and GREEN evidence

- RED: `uv run python -m pytest tests/sdk_agents/test_run_sdk_agents.py -q`
  produced two intended failures: incidental option letters were accepted and
  no interruptible Codex-turn helper existed.
- GREEN: the same focused command completed with `14 passed`.
- Regression: `uv run python -m pytest -q` completed with `200 passed` and one
  pre-existing Windows asyncio closed-pipe warning.

## Design evidence and known gaps

The implementation uses the Codex SDK turn handle rather than only cancelling
the local await: start with `thread.turn()`, await `handle.run()`, and call
`handle.interrupt()` on timeout. This follows the official lifecycle surface for
streaming and interruption. A persistent model that never concludes may still
be scored as a timeout; the fix guarantees cleanup rather than inflating the
deadline or converting a timeout into a guessed answer.

The environment does not include `pytest-cov`, so line coverage was not measured.

