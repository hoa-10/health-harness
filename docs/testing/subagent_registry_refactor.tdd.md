# Subagent registry refactor — TDD evidence

## User journeys

- The planner receives a short capability catalog without metric or tool identifiers.
- The executor resolves the same exact registered agent contract used by planning.
- Internal visibility rules for planner, plan validation, and offline literature mode come
  from one registry rather than duplicated filtering functions.
- Unknown or duplicate agent names fail with actionable typed errors.

## RED evidence

Command:

```text
uv run --offline python -m pytest tests/orchestration/test_subagent_registry.py -q
```

Initial result: collection failed with `ModuleNotFoundError` for the intentionally missing
`dsh_py.orchestration.subagent_registry` module.

## GREEN evidence

| Guarantee | Test level | Result |
|---|---|---|
| Register, exact get, and stable ordered list | unit | PASS |
| Duplicate and unknown names produce typed errors | unit | PASS |
| Planner/plan/offline visibility uses centralized policy | unit | PASS |
| Markdown and structured renderers contain only name and general role | unit | PASS |
| Existing health catalog wrappers use the canonical registry | integration | PASS |
| Planned orchestration remains compatible | integration | PASS |

Validation:

```text
uv run --offline python -m pytest tests/orchestration -q
59 passed

uv run --offline python -m pytest -q
225 passed
```

The active, unreferenced `dsh_py/orchestration/hard.py` legacy implementation was removed after
repository-wide search found no imports. The main medium/hard path remains `planned.py`.

## Coverage and gaps

The project environment does not include `coverage`/`pytest-cov`, so no new numeric coverage
claim is made. The registry's public branches and the main orchestration integration are directly
covered. One pre-existing Windows asyncio transport cleanup warning remains unrelated to this work.
