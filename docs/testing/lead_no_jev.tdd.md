# Lead routing without Jev — TDD evidence

Source: the repository lead-agent refactor plan, amended by the request to remove Jev entirely.

User journey: run the health harness with one lead response choosing SELF or PLAN, without an external difficulty router or output judge. Preserve existing result files so previous runs remain auditable.

| Guarantee | Test or check | Evidence |
|---|---|---|
| `routing="jev"` is rejected before any model call | `test_legacy_jev_routing_is_not_available` | RED: expected removal message, got old router-key error; GREEN: passes. |
| An old router key in the environment does not change the default lead path | `test_jev_environment_key_does_not_enable_legacy_router` | GREEN: passes. |
| The lead can answer directly or delegate a validated plan | `tests/orchestration/test_lead.py` | GREEN: passes. |
| Planned output checks remain deterministic and may revise or withhold unsupported answers | `tests/orchestration/test_planned.py` | GREEN: passes after removal of the external judge. |
| The no-argument benchmark launcher cannot reactivate Jev | `tests/test_run_harness.py` | GREEN: passes. |

Validation: `.venv\Scripts\python.exe -m pytest -q` → 294 passed, 1 Windows asyncio transport warning. `git diff --check` found only trailing blank lines, which were removed. The existing benchmark output files were not deleted or rewritten.

The old router-specific tests were retired with their removed implementation; the remaining provider and harness tests still run. No live 30-question accuracy or latency comparison has been completed yet. Coverage percentage was not measured; this is an outstanding verification gap.
