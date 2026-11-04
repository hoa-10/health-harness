# dsh_py — health-data agent harness

A Python port of the DeepSeek Harness core, specialised for wearable health data (WearableQA format).
A tool-free lead agent plans each request as parallel tasks; specialist agents measure them with
neutral tools; the lead, in the same chat, receives their conclusions and decides the answer.

## Layout

```
dsh_py/
  runner.py           entry point: run_task(question, data=..., provider=...)
  state.py            RunState: the single in-memory state of one run
  llm/                OpenAI-compatible adapter; providers: local_qwen, iteracompute, openrouter, deepseek
  orchestration/      lead.py (lead chat, plan validation, fallback), dag.py (plan parsing + scheduler),
                      planned.py (tasks -> decision -> output check), agents.py (agent specs: prompt, tools, metrics)
  wearable/           WearableQA data (JSON split) + neutral analysis tools (numbers only, no labels)
  prompts/            lead.md, hard/ (node template, decide, verify), specialists/ (domain notes)
  engine/             harness core: agent loop, tool-call scheduler, session log,
                      tool registry/pipeline, system prompt, sandboxed fs/shell
scripts/
  split_wearableqa.py builds data/wearableqa_split.parquet (data / question / answer, lossless check)
  run_harness.py      the harness on WearableQA, one question after another
  run_vague_qa.py     the harness on the Vague-QA benchmark (data/vague_qa)
  run_sdk_agents.py   SDK agents (Codex, Claude Agent SDK, ...) as a baseline on the same benchmark
eval/
  end2end/            WearableQA end-to-end eval (eval_e2e.py: harness and model-only), loop ablations
                      (run_ablation.py, run_hpc.sh), paired comparison (compare_protocols.py)
  vague_qa/           Vague-QA scorer
data/                 WearableQA parquet (original + split), Vague-QA questions, per-user daily records
tests/                mirrors dsh_py/
```

## Providers

Chosen with `HARNESS_PROVIDER` (runner) or `E2E_PROVIDER` (eval): `local`, `itera`, `openrouter`, `deepseek`.
Keys come from `.env`. `HARNESS_THINKING=off` turns reasoning off for every role.

- `local_qwen()` — a model served by llama-server (`LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MAX_PARALLEL`).
- `iteracompute()` — Qwen3.8-27B on IteraCompute (`ITERACOMPUTE_API_KEY`).
- `openrouter()` — `OPENROUTER_API_KEY`, default Gemini Flash.
- `deepseek()` — `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL` (default `deepseek-flash`), `DEEPSEEK_THINKING`.

## Run

```
# WearableQA end-to-end: harness and the model-only baseline on the same questions
E2E_PROVIDER=deepseek python eval/end2end/eval_e2e.py --modes harness,direct --per-category 100000 --limit 30 \
    --results runs/<name>.jsonl

# Vague-QA benchmark
python scripts/run_vague_qa.py
```

```python
from dsh_py.runner import run_task
result = await run_task(question, data=row["data"])
result.state.choice, result.state.answer, result.state.plan.nodes
```

## Test

```
.venv/Scripts/python -m pytest -q
```
