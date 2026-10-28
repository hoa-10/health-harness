# Harness reasoning and verification refactor

Status: implemented (steps 0-5 of the sequence below); experiments partly run - see "Progress" at the end.

## General principles

- Improve the protocol, not benchmark-specific calculations. The neutral tool set and the
  exclusion of calibrated answer tools remain unchanged.
- Keep model work semantic and keep control flow deterministic: the model proposes and
  critiques; code owns phases, budgets, retries, validation, and stopping.
- Do not request or persist private chain-of-thought. Persist only a compact decision record:
  required evidence, tool observations, verification issues, confidence, and the answer.
- Use the same short protocol for strong models and local 9B models.

## Problem -> change -> expected effect

| Problem | Change | Expected effect |
|---|---|---|
| Different tiers currently enter different pipelines | Use one `plan -> analyze -> verify -> synthesize` state machine for every tier | Routing changes effort, never reasoning semantics |
| A text-only reply currently ends the loop immediately | Add typed `analyze -> verify -> synthesize` transitions | Answers cannot bypass the configured verification policy |
| Recovery only reacts to tool exceptions | Let verification return bounded semantic repair feedback | Repair unsupported, contradictory, or incomplete conclusions |
| Final writer cannot repair a bad worker conclusion | Verify the evidence ledger before synthesis and rerun only affected work | Correct the source conclusion rather than polishing it |
| 9Router model fallback never leaves 9Router | One resilient client owns 9Router and local-Qwen candidates | Automatic provider fallback with one policy and one log |
| Token/backend/verification behavior is not measurable | Add run-level usage and phase/backend events | Reproducible ablations and failure diagnosis |

## Target protocol

```text
route/assess (selects effort only)
    |
    v
plan -> analysis DAG -> evidence ledger -> verifier -> synthesis
          ^                                  |
          |----------- bounded repair -------|
```

The routing agent estimates difficulty from the requested reasoning and available evidence,
never from a dataset category name. Every tier uses the same phases and implementation. The tier
only changes model/effort prompt and bounded resources (for example, task/step/token budgets), so
easy work stays fast without becoming a separate direct path. When verification is enabled, every
tier reaches the verifier; its effort prompt determines how terse or thorough the check is.
Verification can request a bounded repair; it cannot create a new answer from no evidence.

### Verification contract

The verifier receives the request, candidate answer, compact tool evidence, missing items, and
worker conclusions. It returns a typed record:

- `status`: `pass`, `revise`, or `insufficient`;
- at most three concise issues;
- affected node IDs, when applicable;
- confidence: `low`, `medium`, or `high`.

It checks scope, evidence support, contradictions, missing dependencies, and plausible competing
interpretations. A `revise` result feeds the issues back to only the affected worker/writer.
The run stops on `pass`, on the configured verification-round limit, or on the global budget. At
the limit it returns the best supported answer with explicit uncertainty instead of looping.

## Configuration and ablations

Add configuration without changing data algorithms:

- `reasoning_enabled`
- `verification_enabled`
- `max_verification_rounds`
- `semantic_repair_enabled`
- `provider_fallback_enabled`

Frozen comparison modes:

| Mode | Reasoning | Verification |
|---|---:|---:|
| `legacy` | off | off |
| `reasoning_only` | on | off |
| `verify_only` | off | on |
| `full` | on | on |

The default stays `legacy` until the fixed evaluation set shows that `full` improves quality
without an unacceptable failure/latency regression.

## Backend policy

A single client tries the role's 9Router model chain first, then local Qwen 3.5 9B after retryable
transport, timeout, quota, rate-limit, or upstream-availability failures. A short circuit-breaker
prevents every subsequent call from retrying a known-dead backend immediately. Invalid requests
and context overflow are fixed or surfaced rather than hidden by provider fallback.

Every attempt logs provider, model, outcome, latency, and fallback reason. No credential is logged.

## Measurements

For every run record:

- final and pre-verification choices;
- accuracy and completion status;
- wrong-to-right self-corrections and right-to-wrong regressions;
- phase, LLM-call, tool-call, retry, and verification-round counts;
- input/output/total tokens, elapsed time, and backend/model attempts;
- timeout, budget, malformed-output, and non-convergence failures.

Use the frozen 15-question Step 1 set for iteration, then a larger untouched sample for confirmation.
Run the same modes through 9Router and local Qwen 3.5 9B.

## Rollback-sized implementation sequence

0. Initialize local Git and snapshot the current source/tests/docs while excluding secrets, data,
   environments, and generated evaluation outputs.
1. Add config, usage accounting, phase/backend events, and tests; behavior remains legacy.
2. Add the single resilient 9Router -> local-Qwen client and failure-injection tests.
3. Unify every tier on the planned state machine and add the compact reasoning/evidence contract,
   behind a flag.
4. Add verifier, bounded semantic repair, and synthesis transitions, behind a flag.
5. Add the ablation evaluator and run the frozen experiments.

Each step is a separate commit. A component that lowers accuracy or materially increases failures
is reverted independently and its result is retained in the experiment report.

## Progress

Implemented, each behind its `RunConfig` flag (default `legacy`): usage/backend accounting, the
9Router -> local-Qwen fallback client, one pipeline for every tier, the planner reasoning contract
(`WHY NEEDED` / `SUCCESS CHECK`), the fresh-context verifier and bounded semantic repair, and the
frozen ablation protocols in `eval_e2e.py --protocol`.

Corrected after review: semantic repair re-ran only the flagged task, so tasks that consumed its
rejected conclusion stayed stale. Repair now reruns the flagged tasks and all their descendants in
dependency order (`verification/repair` traces `nodes` and `rerun`).

### First results (strong model via 9Router, frozen 15-question set, temperature 0.7)

| Protocol | Accuracy | Unanswered | LLM calls | Tokens | s/question |
|---|---:|---:|---:|---:|---:|
| legacy | 9/15 | 2 | 5.7 | 33.3k | 17.1 |
| reasoning_only | 9/15 | 0 | 5.8 | 34.0k | 18.2 |

`reasoning_only` vs `legacy`: 2 fixes, 2 regressions (sign test p = 1.00). A second, unchanged
`legacy` run (Step 1 baseline) already differs from this one on 4 of 15 questions. **At this sample
size and temperature, run-to-run noise is as large as any component effect**, so no component can be
accepted or reverted on this set. `verify_only` and `full`, and every 9B run, are still to do (both
backends were offline when the work resumed).

### How the remaining experiments run

`eval/end2end/run_ablation.py` (no arguments) runs all four protocols plus a repeat of `legacy` on a
fixed 48-question sample (3 per category) into `eval/end2end/runs/<timestamp>-<provider>/`, then writes
the paired comparison (`compare_protocols.py`): accuracy, fixes/regressions with an exact sign test,
the noise floor, LLM calls, tools, tokens, time, stopped runs, verification rounds and repairs.

```
E2E_PROVIDER=9router python eval/end2end/run_ablation.py      # strong model
E2E_PROVIDER=local   python eval/end2end/run_ablation.py      # Qwen 3.5 9B (one request at a time)
```

Decision rule: a component is kept only if its net fixes exceed the noise floor on both backends
without a material rise in stopped/unanswered runs or cost; otherwise it stays off (flags remain, so
the experiment is reproducible) and the result is recorded here.
