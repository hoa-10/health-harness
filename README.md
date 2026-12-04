# dsh_py — health-data agent harness

A Python port of the DeepSeek Harness core, specialised for wearable health data (WearableQA format).
One lead agent works each request in a tool loop: it surveys the data with its own neutral tools, answers when
the results settle the request, and delegates parallel tasks to specialist agents (its `delegate` tool) when they
do not. Its final reply is checked by code (answer line, figures traceable to tool results, safety) and reviewed
once by an independent model call; on "revise" the lead re-checks with its tools.

## Layout

```
dsh_py/
  runner.py           entry point: run_task(question, data=..., provider=...)
  state.py            RunState: the single in-memory state of one run
  llm/                OpenAI-compatible adapter; providers: local_qwen, iteracompute, openrouter, deepseek
  orchestration/      lead.py (lead loop, delegate tool, final check and review), planned.py (delegated tasks,
                      answer checks, RunConfig), agents.py (agent specs: prompt, tools, metrics)
  wearable/           WearableQA data (JSON split) + neutral analysis tools (numbers only, no labels)
  prompts/            lead.md, delegate.md (the delegate tool), answer.md (multiple choice), hard/ (worker, review),
                      specialists/ (domain notes)
  engine/             harness core: agent loop, tool-call scheduler, session log,
                      tool registry/pipeline, system prompt, sandboxed fs/shell
scripts/
  split_wearableqa.py builds data/wearableqa_split.parquet (data / question / answer, lossless check)
  run_harness.py      the harness on WearableQA, one question after another
  run_vague_qa.py     the harness on the Vague-QA benchmark (data/vague_qa)
eval/                 our harness's evaluation and benchmark code (no outputs)
  end2end/            WearableQA end-to-end eval (eval_e2e.py: harness and model-only), loop and lead-design
                      protocols, paired comparison (compare_protocols.py)
  sensorqa/           SensorQA-MC build, verification and runner
  vague_qa/           Vague-QA scorer
  hpc/                HPC launchers: run_hpc.sh (WearableQA), run_survey.sh (lead-design ablation),
                      run_plan_ablation.sh, run_hpc_vague.sh (Vague-QA), run_all_*.sh (harness + baselines)
  colab/              Colab notebooks (vLLM server + runs)
baselines/            every system we compare against (same model, same questions)
  phia/               PHIA: phia_wearableqa.py, run_phia.sh, setup_offline.sh (+ requirements.txt),
                      upstream/ = the official repo (git-ignored)
  pha/                PHA: pha_wearableqa.py, run_pha.sh, upstream/ = the official repo (git-ignored)
  sdk/                Codex / Antigravity SDK agents: run_sdk_agents.py (WearableQA), run_sdk_vague.py (Vague-QA)
  common/             vague_rows.py: Vague-QA inputs and records shared by the baselines
tests/                mirrors dsh_py/
data/                 inputs only (git-ignored): WearableQA parquet (original + split), Vague-QA questions,
                      per-user daily records
results/              every run output (git-ignored)
  wearableqa/         <run>.jsonl + <run>_report.txt + <run>_traces/, work/ (per-question workspaces)
  sdk_baselines/      SDK agent baselines (Antigravity, Codex)
  vague_qa/           Vague-QA results and scores
```

## Providers

Chosen with `HARNESS_PROVIDER` (runner) or `E2E_PROVIDER` (eval): `local`, `itera`, `openrouter`, `deepseek`.
Keys come from `.env`. No role thinks by default; `HARNESS_THINKING=on` lets the lead think.

- `local_qwen()` — a model served by llama-server (`LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MAX_PARALLEL`).
- `iteracompute()` — Qwen3.8-27B on IteraCompute (`ITERACOMPUTE_API_KEY`).
- `openrouter()` — `OPENROUTER_API_KEY`, default Gemini Flash.
- `deepseek()` — `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL` (default `deepseek-flash`), `DEEPSEEK_THINKING`.
- `google()` — `GOOGLE_API_KEY`, default `gemini-3.5-flash-lite`.

Ablations (`eval_e2e.py --protocol`): `full` (default), `single` (no delegation), `force_plan` (must delegate),
`no_verify` (no final review).

## Run

```
# On the HPC, against the llama-server already running there (HPC_LIMIT=300 for a trial)
bash eval/hpc/run_hpc.sh
bash eval/hpc/run_plan_ablation.sh      # single, then force_plan
bash eval/hpc/run_hpc_vague.sh          # Vague-QA

# WearableQA end-to-end: harness and the model-only baseline on the same questions
# (--results is a file name inside results/wearableqa/)
E2E_PROVIDER=deepseek python eval/end2end/eval_e2e.py --modes harness,direct --per-category 100000 --limit 30 \
    --results <name>.jsonl

# Vague-QA benchmark
python scripts/run_vague_qa.py
```

```python
from dsh_py.runner import run_task
result = await run_task(question, data=row["data"])
result.state.choice, result.state.answer, result.state.plan.nodes, result.state.findings
```

## Test

```
.venv/Scripts/python -m pytest -q
```
