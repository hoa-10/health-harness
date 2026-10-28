# Benchmark without output policy — TDD evidence

## User journey

As the benchmark operator, I want the model's multiple-choice answer scored without a post-generation safety/output gate, while every completed row is durably saved and later runs resume from the first unfinished `(question_id, mode)` pair.

## RED → GREEN evidence

| Guarantee | RED | GREEN |
|---|---|---|
| Benchmark can bypass output judge, deterministic gate, and revision | New planned-pipeline test could not construct `RunConfig(output_policy=False)` | Writer runs once; answer is released; `output/policy-skipped` is traced; no judge/withheld state |
| Resume skips saved pairs and optionally reruns failures | Eval helper imports failed because `pending_jobs` did not exist | Three resume/progress unit tests passed |
| Shell runner gives the run a visible name and persistent log | Script-layout test failed because `RUN_NAME` was absent | Runner now prints and logs run name, start/end timestamps, per-item time, total elapsed, and ETA |

## Live four-sample check

The same representative easy/medium/hard cases used for routing were rerun with `output_policy=False`:

| Sample | Tier | Result | Seconds | LLM calls |
|---|---|---|---:|---:|
| `pop_user_136_2025-07-13` | easy | G, correct | 5.9 | 2 |
| `pop_user_143_2025-07-25_3` | medium | D, correct | 15.0 | 4 |
| `pop_user_8_2025-07-17_1` | hard | A, correct | 18.6 | 4 |
| `Lit_user_28_2025-05-02_2` | hard | H, correct | 66.9 | 9 |

The last sample had previously been withheld by the safety/output policy. With the policy disabled it produced the correct benchmark answer H.

## Final verification

- Command: `.venv\Scripts\python.exe -m pytest -q`
- Result: `242 passed, 1 warning in 12.51s`.
- The warning is the existing Windows asyncio closed-pipe resource warning.
- The workspace is not a Git repository, so RED/GREEN checkpoint commits were not possible.
