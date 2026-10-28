# Parallel tool scheduler — TDD evidence

## Source and user journey

No external plan file was supplied. The journey was derived from the approved
Harness9-style scheduler design:

> As a Harmness subagent, I want independent blocking wearable calculations to
> execute concurrently with bounded resource use, so that I receive all tool
> observations faster without changing their model-requested order.

## Task report

| Behaviour | RED evidence | GREEN evidence | Guarantee |
|---|---|---|---|
| Blocking synchronous tools run off the event loop | `pytest ... -k sync_thread` failed because `define_tool` had no `execution_kind` | The same target passed `2 passed` | Two independent blocking calls overlap; timeout of one call does not discard its sibling |
| Wearable calculations declare the bounded thread contract | `test_read_only_wearable_tools_use_bounded_thread_execution` failed because tools used the default async kind | The same target passed | Read-only wearable tools use thread dispatch and a 10-second individual timeout |
| Local analysis uses a bounded pool | `test_default_parallel_tool_pool_is_bounded_for_local_analysis` failed with `10 == 4` | The same target passed | Agent and subagent defaults permit at most four simultaneous tool calls |
| Models batch only independent calls | Prompt contract test failed for the light effort prompt | The same target passed for all effort levels | Prompts request independent calls together and dependent calls sequentially |
| Scheduler timings remain observable | Parallel overlap test failed because result metadata was `None` | The same target passed | Every dispatched result records queue time, execution time, execution kind, mode, and batch index |

## Validation

Targeted integration tests:

```text
uv run --extra dev python -m pytest -q \
  tests/wearable/test_wearable.py tests/engine/agent/test_tool_calls.py
25 passed in 1.19s
```

Full regression suite:

```text
uv run --extra dev python -m pytest -q
212 passed, 1 warning in 12.11s
```

The remaining warning is the pre-existing Windows Proactor closed-pipe cleanup
warning; it is not a test failure and is unrelated to tool scheduling.

Coverage for the changed scheduler/tool modules:

```text
tool_calls.py 96%
registry.py 89%
schema.py 93%
wearable/tools.py 86%
TOTAL 91%
```

Actual wearable microbenchmark (12 paired repetitions, four independent
calculations from `Lit_user_2_2025-06-26_1`):

```text
pool=1 median 0.680 ms
pool=4 median 0.398 ms
speedup 1.709x
outputs identical: true
```

The absolute tool-time saving is small compared with local-model inference;
the scheduler primarily prevents slow or I/O-backed tool batches from becoming
serial bottlenecks while preserving correctness.

## Known limits

- Timing out an `asyncio.to_thread` await does not forcibly stop the underlying
  OS thread. Wearable calculations are bounded to small in-memory inputs and
  have a 10-second observation timeout, but truly non-cooperative long-running
  native calls would require process isolation.
- Parallel execution activates only when the model emits multiple independent
  calls in the same assistant step.
- No Git checkpoints were created because this workspace is not a Git working
  tree.
