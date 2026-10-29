# Harness reasoning and verification refactor: TDD evidence

## Source and user journey

Source plan: `docs/HARNESS_REASON_VERIFY_REFACTOR.md`.

As a harness operator, I want routing to select a bounded execution policy: direct execution for
easy/medium requests and planned, independently verified work for hard requests. The policies must
remain general, observable, and free of benchmark-specific rules.

## Recent task evidence

| Guarantee | RED evidence | GREEN evidence | Test type |
|---|---|---|---|
| `Artifact: none` and `Artifacts: N/A` do not become missing file paths | Targeted test failed with `['none'] != []` at commit `b2e732e` | Targeted test passed; full suite passed at commit `1dde82b` | Unit/regression |
| Worker tasks cannot be delegated answer selection by option label or copied option text | Targeted test failed because `agent_problems` did not accept/check options at commit `477ad77` | Targeted test passed; full suite passed at commit `0875f43` | Unit/contract |
| Analysis workers do not receive the multiple-choice options, while planner/verifier/writer retain them | Targeted test failed because `analysis_request` did not exist at commit `3cfaed6` | Targeted test passed; full suite passed at commit `6598db1` | Unit/interface |
| Worker prompts request neutral findings rather than labels from an answer list | Prompt-contract test failed on the label cue at commit `63d9383` | Targeted test passed; full suite passed at commit `b837e8c` | Prompt regression |
| Planner tasks name required signals/scope without prescribing tools, thresholds or label scales | Prompt-contract test failed on the contradictory “name no metrics” instruction at commit `fd90c60` | Targeted test passed; full suite passed at commit `4725820` | Prompt regression |
| Easy and medium skip planner/writer round trips while hard retains the planned pipeline | Three direct-policy tests failed and the hard control passed at commit `e3cea4c` | Targeted tests and the full suite passed at commit `ba6cce8` | Unit/integration |
| Direct response limits respect routed effort and never exceed the provider cap | Three output-budget tests failed at commit `592b251` | Targeted tests and the full suite passed at commit `7b9dff8` | Unit/integration |
| A capped direct multiple-choice response exposes its answer before an explanation can be truncated | Prompt-contract test failed at commit `46e6953` | Targeted test and the full suite passed at commit `c1a429f` | Prompt regression |

Validation command for each GREEN checkpoint:

```text
.venv\Scripts\python.exe -m pytest -q
```

Latest result: `282 passed, 1 warning in 12.38s`. The warning is the existing Windows asyncio
`_ProactorBasePipeTransport.__del__` unraisable warning in `tests/evidence/test_evidence.py`; no test
is skipped or disabled.

## Product-eval evidence and gaps

- Clean pinned legacy pilot: 11/16 correct, 0 unanswered, mean 18.2 seconds/question.
- A repeat has only 7/16 rows because GitHub rate-limited the account; it is not treated as a
  completed comparison.
- 9Router alternatives were rejected by quota/auth/balance preflight failures before evaluation.
- Local Qwen 3.5 9B Q4_K_M was found in the Hugging Face cache and served with llama.cpp at a stable
  16,384-token context on the 6 GB GPU (about 6-7 generated tokens/second).
- Six-question tier-policy smoke: 4/6 correct. Before convergence fixes it had one unanswered run and
  averaged 186 seconds/question. Reusing the unchanged two hard results and the latest four direct
  results gives 4/6 correct, zero unanswered runs, and about 136 seconds/question. Easy fell from
  227 to 58 seconds/question. The sample is diagnostic only, not an accuracy estimate.
- The remaining acceptance gate is a larger paired run on both the pinned strong backend and local
  Qwen; hard quality (1/2 in this smoke) and medium latency remain open problems.

Coverage was not reported because this repository does not currently configure a coverage runner;
the complete 282-test regression suite is the recorded evidence. Adding coverage infrastructure is
a follow-up, not a fabricated result.
