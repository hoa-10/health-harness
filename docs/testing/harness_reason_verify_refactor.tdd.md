# Harness reasoning and verification refactor: TDD evidence

## Source and user journey

Source plan: `docs/HARNESS_REASON_VERIFY_REFACTOR.md`.

As a harness operator, I want every effort tier to use one bounded analysis protocol, produce
independent worker evidence, and recover from provider/tool failures without benchmark-specific
rules, so that quality, latency and failures can be compared reproducibly.

## Recent task evidence

| Guarantee | RED evidence | GREEN evidence | Test type |
|---|---|---|---|
| `Artifact: none` and `Artifacts: N/A` do not become missing file paths | Targeted test failed with `['none'] != []` at commit `b2e732e` | Targeted test passed; full suite passed at commit `1dde82b` | Unit/regression |
| Worker tasks cannot be delegated answer selection by option label or copied option text | Targeted test failed because `agent_problems` did not accept/check options at commit `477ad77` | Targeted test passed; full suite passed at commit `0875f43` | Unit/contract |
| Analysis workers do not receive the multiple-choice options, while planner/verifier/writer retain them | Targeted test failed because `analysis_request` did not exist at commit `3cfaed6` | Targeted test passed; full suite passed at commit `6598db1` | Unit/interface |
| Worker prompts request neutral findings rather than labels from an answer list | Prompt-contract test failed on the label cue at commit `63d9383` | Targeted test passed; full suite passed at commit `b837e8c` | Prompt regression |
| Planner tasks name required signals/scope without prescribing tools, thresholds or label scales | Prompt-contract test failed on the contradictory “name no metrics” instruction at commit `fd90c60` | Targeted test passed; full suite passed at commit `4725820` | Prompt regression |

Validation command for each GREEN checkpoint:

```text
.venv\Scripts\python.exe -m pytest -q
```

Latest result: `281 passed, 1 warning in 11.55s`. The warning is the existing Windows asyncio
`_ProactorBasePipeTransport.__del__` unraisable warning in `tests/evidence/test_evidence.py`; no test
is skipped or disabled.

## Product-eval evidence and gaps

- Clean pinned legacy pilot: 11/16 correct, 0 unanswered, mean 18.2 seconds/question.
- A repeat has only 7/16 rows because GitHub rate-limited the account; it is not treated as a
  completed comparison.
- 9Router alternatives were rejected by quota/auth/balance preflight failures before evaluation.
- Local Qwen 3.5 9B cannot be evaluated until an actual model weight file and endpoint are present.
- The three recent protocol fixes therefore remain behind the same acceptance rule: rerun the pinned
  legacy/reasoning/verify/full protocols, compare paired fixes and regressions against the completed
  legacy-repeat noise floor, and retain only improvements that generalize to the local 9B backend.

Coverage was not reported because this repository does not currently configure a coverage runner;
the complete 280-test regression suite is the recorded evidence. Adding coverage infrastructure is
a follow-up, not a fabricated result.
