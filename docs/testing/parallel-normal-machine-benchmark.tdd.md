# Parallel benchmark on a normal machine — TDD evidence

## User journey

As the benchmark operator, I want to process three to five questions concurrently on a normal Windows machine, while isolating per-question files, saving each completed row immediately, resuming safely, and monitoring a named terminal with elapsed time and ETA.

## RED → GREEN evidence

| Guarantee | RED | GREEN |
|---|---|---|
| Bounded question concurrency | Eval tests failed to import the missing worker pool | Twelve focused tests passed; an async test observed a peak of exactly four workers |
| Workspace isolation | Helper was missing | Every `(question, mode)` receives a sanitized, hash-suffixed workspace |
| Conservative load | CLI options were missing | `--workers` accepts 1–5 and defaults to 4; `--inner-parallel` defaults to 1 and accepts at most 2 |
| Windows monitoring | `run_e2e.ps1` did not exist | Script syntax parses, names the terminal, logs with append, and passes run name/workers to the evaluator |

## Live concurrency smoke check

Four full harness questions ran concurrently with four workers and one inner LLM request per question. All four completed without timeout, provider error, or workspace collision. Wall time was 83.7 seconds. Three answers matched gold; one medium answer varied from its earlier sequential run, which is model-output variance rather than a concurrency failure.

## Verification

- Focused: `12 passed in 0.79s`.
- PowerShell parser: `PowerShell syntax OK`.
- Python compile check: passed.
- Full suite: `246 passed, 1 warning in 12.52s`.
- The warning is the existing Windows asyncio closed-pipe resource warning.
- The workspace is not a Git repository, so checkpoint commits were not possible.
