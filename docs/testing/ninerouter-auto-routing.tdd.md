# 9Router automatic model routing — TDD evidence

## Source and user journey

No source plan was supplied. The journey was derived from the request: as the operator of the 4,000-question benchmark, I want the harness to select a suitable connected 9Router model by task tier and fail over on transient provider errors, so quota or temporary outages do not stop the run.

## Task report

| Behavior | RED evidence | GREEN evidence | Guarantee |
|---|---|---|---|
| Route easy, medium, hard, and node roles independently | `pytest tests/orchestration/test_router.py -q` failed during collection because the auto-route constants did not exist | Same target: `26 passed` | Auto mode has an explicit primary model and ordered fallback chain for every role; fixed mode remains available |
| Use Kiro but exclude unavailable MiMo | Focused test failed because Kiro was absent from the chains | Same focused test passed after the chains were updated | Kiro Haiku/Sonnet are eligible fallbacks; `mimo/*` and `mmf/*` are not in production chains |
| Fail over narrowly | Unit tests inject HTTP 429 and HTTP 401 | Rate limit switches to the next model; authentication error raises without switching | Only transient/provider-capacity errors trigger cross-model fallback |

## Live validation

- `/v1/models` exposed Antigravity (`ag/*`), Cline (`cl/*`), GitHub (`gh/*`), Kiro (`kr/*`), and MiMo (`mimo/*`, `mmf/*`). Zed did not expose a model ID.
- Function-call probes passed on Cline DeepSeek Flash, Antigravity Gemini Flash, GitHub GPT-4o Mini, Antigravity Claude Sonnet, Kiro Auto, Kiro Haiku Agentic, and Kiro Sonnet Agentic.
- MiMo probes returned HTTP 503; `mmf/mimo-auto` returned HTTP 400, so MiMo was excluded.
- A live forced failure validated the real fallback path: `mimo/mimo-v2.6-flash` returned HTTP 503, then the same LLM call moved to `cl/~deepseek/deepseek-flash-latest` and produced a valid tool call.

## Four full-harness samples

| Tier | Category/sample | Primary | Result | Time |
|---|---|---|---|---:|
| easy | `pop_user_136_2025-07-13` | Cline DeepSeek Flash | correct G | 10.9 s |
| medium | `pop_user_143_2025-07-25_3` | Antigravity Gemini Flash Low | correct D | 30.0 s |
| hard | `pop_user_8_2025-07-17_1` | Antigravity Gemini Flash Medium | correct A | 48.3 s |
| hard | `Lit_user_28_2025-05-02_2` | Antigravity Gemini Flash Medium | rejected by the harness output-safety check | 102.0 s |

The rejected hard sample was rerun with Kiro Sonnet Agentic and received the same output-safety rejection. This isolates that failure from provider routing; it is an output-policy issue to evaluate separately.

## Coverage and known gaps

- Full validation: `.venv\Scripts\python.exe -m pytest -q`
- Result: `237 passed, 1 warning in 20.46s`.
- The warning is an existing Windows asyncio closed-pipe resource warning; no test failed.
- This change does not measure provider pricing because OAuth subscription endpoints do not return comparable per-call prices.
- The workspace is not a Git repository, so no RED/GREEN checkpoint commits were possible.

## Route-order decision

A strong-model-first experiment was considered and then reverted at the operator's request. The active route favors the previously measured fast/stable primaries and retains stronger models in the hard-task fallback chain. The final route test passed, and the full suite result was `246 passed, 1 warning`.
