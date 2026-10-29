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
| Planning overhead dominates small requests | Route easy/medium to one bounded direct ReAct turn; reserve `plan -> analyze -> verify -> synthesize` for hard | Small requests avoid planner/writer round trips while hard requests retain decomposition |
| A text-only reply currently ends the loop immediately | Add typed `analyze -> verify -> synthesize` transitions | Answers cannot bypass the configured verification policy |
| Recovery only reacts to tool exceptions | Let verification return bounded semantic repair feedback | Repair unsupported, contradictory, or incomplete conclusions |
| Final writer cannot repair a bad worker conclusion | Verify the evidence ledger before synthesis and rerun only affected work | Correct the source conclusion rather than polishing it |
| 9Router model fallback never leaves 9Router | One resilient client owns 9Router and local-Qwen candidates | Automatic provider fallback with one policy and one log |
| Token/backend/verification behavior is not measurable | Add run-level usage and phase/backend events | Reproducible ablations and failure diagnosis |

## Target protocol

```text
route/assess
    |-- easy   -> direct ReAct (light prompt, <=2 tool calls, 512 tokens/response)
    |-- medium -> direct ReAct (moderate prompt, <=4 tool calls, 768 tokens/response)
    `-- hard   -> plan -> analysis DAG -> evidence ledger -> verifier -> synthesis
                                      ^          |
                                      `-- repair-'
```

The router estimates difficulty from the requested reasoning and available evidence, never from a
dataset category name. Easy and medium share the same direct coordinator but receive different
system prompts and loop budgets. Hard alone pays for decomposition and bounded verification. All
policies retain the same state, tool registry, logging, backend fallback, and safety rules.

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
3. Add the compact reasoning/evidence contract and route only hard requests through the planned
   state machine; easy/medium use a bounded direct policy.
4. Add verifier, bounded semantic repair, and synthesis transitions, behind a flag.
5. Add the ablation evaluator and run the frozen experiments.

Each step is a separate commit. A component that lowers accuracy or materially increases failures
is reverted independently and its result is retained in the experiment report.

## Progress

Implemented, each behind its `RunConfig` flag (default `legacy`): usage/backend accounting, the
9Router -> local-Qwen fallback client, tier-specific execution policies, the planner reasoning contract
(`WHY NEEDED` / `SUCCESS CHECK`), the fresh-context verifier and bounded semantic repair, and the
frozen ablation protocols in `eval_e2e.py --protocol`.

Corrected after review: semantic repair re-ran only the flagged task, so tasks that consumed its
rejected conclusion stayed stale. Repair now reruns the flagged tasks and all their descendants in
dependency order (`verification/repair` traces `nodes` and `rerun`).

### Early exploratory results (not a causal ablation)

| Protocol | Accuracy | Unanswered | LLM calls | Tokens | s/question |
|---|---:|---:|---:|---:|---:|
| legacy | 9/15 | 2 | 5.7 | 33.3k | 17.1 |
| reasoning_only | 9/15 | 0 | 5.8 | 34.0k | 18.2 |

`reasoning_only` vs `legacy`: 2 fixes, 2 regressions (sign test p = 1.00). A second, unchanged
`legacy` run (Step 1 baseline) already differs from this one on 4 of 15 questions. These runs also
predate strict per-role model pinning, so they are useful diagnostics but not a causal ablation.
No component is accepted or reverted from this table.

### Pinned pilot and current experiment status (2026-10-28)

The clean pinned mapping uses `gh/gpt-4.1` for planning/verification/synthesis and
`gh/gpt-4o-mini` for workers. Its first legacy pass completed 16/16 with 11/16 correct (68.8%), no
unanswered runs, 5.5 LLM calls, 6.2 tool calls and 18.2 seconds per question. The repeat stopped
after 7/16 when GitHub imposed a global rate limit; its partial 3/7 score is not a noise estimate and
must not be compared as a completed protocol.

All alternative connected 9Router providers were screened without mixing them into the pinned run:
Antigravity returned an individual-quota 429, Cline returned an authentication 401, Kiro returned a
monthly-limit 402, and Xiaomi MiMo returned an insufficient-balance 402. Qwen 3.5 9B Q4_K_M was
subsequently found in the Hugging Face cache and served successfully with llama.cpp at 16k context.
The six-question local smoke scored 4/6; convergence changes removed the one unanswered result and
reduced the latest combined mean from 186 to about 136 seconds/question without changing accuracy.
This is smoke evidence only; it does not replace the frozen paired ablation.

### General protocol defects found after the pinned pilot

- Empty artifact sentinels such as `Artifact: none` were treated as file paths, causing a needless
  retry and a false worker failure. They are now normalized as no artifact.
- A planner could copy answer labels or answer text into a worker task. Plan validation now rejects
  that delegation and requests a neutral finding.
- Even a neutral worker task previously received the full `OPTIONS` section through the shared
  request context. Analysis workers now receive the question, compact data profile and clock without
  answer choices; planning, verification and synthesis retain the complete answer contract.
- Worker and planner wording now draws a clean boundary: tasks name the signals and scope they need,
  never the answer label, tool, method, threshold or calibrated scale; workers return neutral findings.

These changes enforce independent evidence production and reduce avoidable retries. They are not
category-, metric- or dataset-specific, and remain subject to the same pinned paired evaluation gate.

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
