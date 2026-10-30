# dsh_py — health-data agent harness

A Python port of the DeepSeek Harness core, specialised for wearable health data
(WearableQA format). The router picks an effort level; easy and medium run one bounded
tool-using agent, hard runs a planner -> task DAG of specialist agents -> decision.

## Layout

```
dsh_py/
  runner.py           entry point: run_task(question_and_data, provider=...)
  state.py            RunState: the single in-memory state of one run
  llm/                OpenAI-compatible adapter; iteracompute() / local_qwen()
  orchestration/      router.py (Jev tiers), dag.py (plan + scheduler), direct.py (easy / medium),
                      planned.py (hard pipeline), agents.py (agent specs: prompt, tools, metrics; run_agent)
  wearable/           WearableQA parser + neutral analysis tools
  evidence/           evidence agent: trusted search -> judge -> cited summary -> cache
  prompts/            all prompts as .md (levels, shared, hard, specialists, evidence)
  engine/             harness core: agent loop, tool-call scheduler, session log,
                      tool registry/pipeline, system prompt, sandboxed fs/shell
scripts/
  run_vague_qa.py     the harness on the Vague-QA benchmark (data/vague_qa)
  run_sdk_agents.py   SDK agents (Codex, Claude Agent SDK, ...) on the same benchmark
eval/
  end2end/            WearableQA end-to-end eval (eval_e2e.py), loop ablations (run_ablation.py,
                      run_hpc.sh), paired comparison (compare_protocols.py)
  vague_qa/           Vague-QA scorer
  router_results.csv  saved Jev tiers for the WearableQA questions (no live routing needed)
data/                 WearableQA parquet, Vague-QA questions, per-user daily records
tests/                mirrors dsh_py/
```

## Providers

- `iteracompute()` — Qwen3.8-27B on IteraCompute (`ITERACOMPUTE_API_KEY` in `.env`). The model thinks
  before replying (hidden reasoning, `ITERACOMPUTE_THINKING=off` to disable); replies follow the output template.
- `local_qwen()` — a model served by llama-server (`LOCAL_LLM_BASE_URL`, default `http://127.0.0.1:8080/v1`),
  e.g. on the HPC (`bash eval/end2end/run_hpc.sh`).

Tier routing is independent of the executor provider: Jev is used when `OPENROUTER_API_KEY` is set,
local Laya (`LAYA_MODEL_PATH`) otherwise; the WearableQA eval reuses the saved tiers in
`eval/router_results.csv`. The executor model never chooses its own tier.

## Run

```
# WearableQA end-to-end on IteraCompute (results in eval/end2end/runs/...)
E2E_PROVIDER=itera python eval/end2end/eval_e2e.py --results runs/<name>/legacy.jsonl --per-category 3 --offline

# Vague-QA benchmark (HARNESS_PROVIDER=itera or local)
python scripts/run_vague_qa.py

# SDK agents on the Vague-QA benchmark
python scripts/run_sdk_agents.py
```

```python
from dsh_py.runner import run_task, iteracompute
result = await run_task(text, provider=iteracompute())
result.state.choice, result.state.answer, result.state.plan.nodes
```

## Test

```
uv run --no-project --python 3.13 --with pydantic --with httpx --with pyarrow --with pytest --with pytest-asyncio \
    python -m pytest -q
```
