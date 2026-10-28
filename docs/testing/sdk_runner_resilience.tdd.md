# SDK benchmark runner resilience

Scope: `scripts/run_sdk_agents.py` only. The Harmness engine and harness are unchanged.

## Previous failure

The runner counted any exception that was not literally a Python `TimeoutError` toward a
global consecutive-error breaker. Codex can wrap an upstream timeout as `InternalRpcError`
or `RuntimeError`; after three such rows the runner raised and stopped the entire benchmark.

## New contract

- Transient failures are recognized by exception type and bounded message markers, including
  wrapped timeouts, connection resets/refusals, temporary service errors and common transient
  HTTP status codes. A llama.cpp `exceed_context_size_error` is also retried in a fresh Codex
  thread.
- Each item/SDK pair receives at most two attempts: the initial attempt and one retry.
- Before every attempt, the runner waits for the llama.cpp slot to become idle.
- Only the final outcome is appended to JSONL, with `attempts`, `retryable`, and `error_type`
  on failures.
- A failed item never terminates the dataset loop. Successful records are still skipped on a
  resumed run; failed records remain eligible to run again.
- Startup preflight remains fail-fast for a missing SDK, missing dataset, or unreachable model
  endpoint, because those conditions make every row impossible.

## 32K context guard

The compact benchmark prompt for the reported failing item is only about 755 estimated tokens;
the overflow came from the Codex/ReAct transcript rather than the wearable data. The Codex config
now declares the llama.cpp window as 32,768 tokens and requests auto-compaction at 20,000 tokens,
leaving headroom for the next response. The system prompt also forbids narrated scratch work.
Startup prints `Runner: sdk-resilient-context-v3` so a stale HPC copy is immediately visible.

## Verification

- Wrapped Codex timeout classification.
- Timeout retry exhaustion across five rows without stopping.
- Same-row transient retry followed by success.
- Five consecutive non-retryable answer-format failures without stopping.
- Full suite before the context guard: **219 passed**; the SDK runner suite after the guard:
  **21 passed**.
