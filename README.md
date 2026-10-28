# dsh_py — health-data agent harness

A Python port of the DeepSeek Harness core, specialised for wearable health data
(IMU + pulse, WearableQA format). The router picks an effort level; easy runs one quick
tool-using agent, medium and hard run a planner -> task DAG of specialist agents -> decision.

## Layout

```
dsh_py/
  runner.py           entry point: run_task(question_and_data, provider=...)
  state.py            RunState: the single in-memory state of one run
  llm/                OpenAI-compatible adapter; local_qwen() / openrouter() / nine_router()
  orchestration/      router.py (Jev tiers), dag.py (plan + scheduler),
                      planned.py (medium / hard pipeline), agents.py (agent specs: prompt, tools, metrics; run_agent)
  wearable/           WearableQA parser + analysis tools, groups A-F (calibrated)
  evidence/           evidence agent: trusted search -> judge -> cited summary -> cache
  prompts/            all prompts as .md (levels, shared, hard, specialists, evidence)
  engine/             harness core: agent loop, tool-call scheduler, session log,
                      tool registry/pipeline, system prompt, sandboxed fs/shell
scripts/              current Vague-QA build, review, verification, and framework runners
archive/legacy_scripts/ older WearableQA/router/evidence utility scripts
tests/                mirrors dsh_py/ (engine, llm, orchestration, wearable, evidence)
docs/                 design notes and the local Qwen server guide
```

## Run

```
# DeepSeek Harness on data/vague_qa/all_users.jsonl + daily.parquet
uv run --no-project --python 3.13 --with pydantic --with httpx --with pyarrow \
    python scripts/run_vague_qa.py

# MetaGPT runner on the same benchmark inputs
python scripts/run_framework_agent.py
```

`.env` holds `OPENROUTER_API_KEY` (Jev routing; models too with `--provider openrouter`).
Optional: `DSH_PYTHON_DIR` (Python with pandas for `run_python`), `DSH_EVIDENCE_CACHE`,
`NCBI_API_KEY`.

To run through a local 9Router proxy, keep credentials out of source and set:

```dotenv
HARNESS_PROVIDER=9router
NINEROUTER_BASE_URL=http://127.0.0.1:20128/v1
NINEROUTER_API_KEY=<your-key>  # optional when 9Router's Require API key is off
NINEROUTER_MODEL=gh/gpt-4.1
```

`scripts/run_vague_qa.py` reads `HARNESS_PROVIDER`; `eval/end2end/run_e2e.sh`
reads `E2E_PROVIDER` instead. Set `E2E_PROVIDER=9router` for that `.sh` pipeline.

Tier routing is independent of the executor provider: Jev is preferred when
`OPENROUTER_API_KEY` is configured, with local Laya (`LAYA_MODEL_PATH`) as the
fallback. The executor model is never asked to choose its own tier.

```python
from dsh_py.runner import run_task, local_qwen
result = await run_task(text, provider=local_qwen())
result.state.choice, result.state.answer, result.state.plan.nodes
```

## Test

```
uv run --no-project --python 3.13 --with pydantic --with httpx --with pytest --with pytest-asyncio \
    python -m pytest -q
```
