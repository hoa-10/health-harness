<p align="center">
  <img src="docs/assets/logo.svg" alt="HealthHarness logo" width="96">
</p>

<h1 align="center">HealthHarness</h1>

<p align="center">
  <b>A tool-grounded multi-agent harness for question answering over personal wearable and sensor data</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-1F3A5F" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/WearableQA-77.2%25-0b5394" alt="WearableQA 77.2%">
  <img src="https://img.shields.io/badge/Vague--QA%20ALL-86.7%25-0b5394" alt="Vague-QA ALL 86.7%">
  <img src="https://img.shields.io/badge/paper-under%20review-lightgrey" alt="Paper under review">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#chat-demo">Chat demo</a>
</p>

---

HealthHarness answers questions such as *"Has my resting heart rate changed this month?"* from a person's own
wearable records. Instead of letting a language model read and reason over long numeric series directly, an
orchestrator agent plans the work, specialist agents measure the data with deterministic, numbers-only tools,
and every answer states the metric and the period it was computed from, so that each number can be traced back
to a measurement.

<p align="center">
  <img src="docs/assets/architecture.png" alt="HealthHarness architecture" width="100%">
</p>

---

## Highlights

- **Tool-grounded measurements.** The model never reads raw records. Tools return numbers only (levels, cohort
  percentiles, trends, out-of-range days, lagged correlations, blood-derived indices), and judging them is left
  to the agents.
- **Orchestrator and specialists.** An orchestrator turns each question into a small plan of tasks for five
  specialists (activity, sleep, cardiovascular, correlation, clinical), with an optional code agent for
  computations outside the tool catalogue. Independent tasks run in parallel.
- **Shared, guarded tool loop.** All specialists run the same engine: each tool call passes a guard (own tools
  and metrics only, no repeated calls), results are kept in a fact ledger, and replies must follow a
  conclusion-plus-evidence contract.
- **Verifiable answers.** Code checks that every number in an answer appears in the tool results, and each
  answer declares its metric and period.
- **Benchmarks.** Evaluation on WearableQA and on two benchmarks we introduce: SensorQA-MC (label-verified
  multiple-choice questions over ExtraSensory activity labels) and Vague-QA (questions with vague time
  expressions, scored on whether the answer used the intended data).

## How it works

A question is processed in three stages.

| Stage | What happens |
|---|---|
| **1. Data collection and processing** | The raw daily records are parsed into a structured table (one column per metric, missing days marked as missing). Tool functions compute what the agents need; the orchestrator only sees a short description of the recordings. |
| **2. Delegation and verification** | The orchestrator understands the request, identifies the data it needs and writes one task per specialist. Each specialist measures its part of the data in the shared tool loop and replies with a conclusion and the tool results it rests on. |
| **3. Output** | The orchestrator combines the conclusions into an answer that states its metric and period. Every number is checked against the tool results, and an independent model call reviews the answer once. |

<p align="center">
  <img src="docs/assets/tool_loop.png" alt="Shared tool loop of the specialist agents" width="62%">
</p>

## Results

All agent systems use the same open model, **Qwen3.8-27B** with thinking disabled.

| Benchmark | HealthHarness | PHIA | PHA | Model alone |
|---|---|---|---|---|
| **WearableQA** (4,084 questions), accuracy | **77.2%** | 64.2% | 62.6% | 39.1% |
| **SensorQA-MC** (1,360 questions), accuracy | **98.2%** | 96.4% | 92.2% | 98.1% |
| **SensorQA-MC hard subset** (576), accuracy | **97.4%** | 94.4% | 88.4% | 96.7% |
| **Vague-QA** (390 questions), accuracy | **95.4%** | 84.9% | 94.6% | — |
| **Vague-QA**, correct *and* based on the intended data (ALL) | **86.7%** | 34.9% | 79.0% | — |

- On WearableQA, HealthHarness also exceeds the best proprietary model reported for the benchmark with
  chain-of-thought prompting (Gemini 3.1 Pro, 72.9%). With **Gemma-4-26B-A4B** as backbone it reaches 72.2%,
  against 42.5% reported for the same model with chain-of-thought prompting.
- The largest gains are on questions that require exact computation, such as counting days outside a usual
  range or estimating recovery times.

### Example answer

A HealthHarness answer to a Vague-QA question, shown in conversational form. The numbers, the metric and the
period come from an actual run.

<p align="center">
  <img src="docs/assets/output_example.png" alt="Example answer of HealthHarness" width="70%">
</p>

## Repository layout

```
dsh_py/                 the harness
  runner.py             entry point: run_task(prompt, provider=...)
  orchestration/        orchestrator (lead), delegation and task execution, answer checks, agent specs
  engine/               agent loop, tool scheduler, session log, tool registry, sandboxed fs/shell
  wearable/             WearableQA data model and numbers-only measurement tools
  sensor/               minute-level activity-label tools (SensorQA-MC)
  prompts/              orchestrator, specialist, reviewer and output-contract prompts
  llm/                  OpenAI-compatible adapters and providers
eval/                   evaluation code
  end2end/              WearableQA end-to-end evaluation and paired comparisons
  sensorqa/             SensorQA-MC construction, verification and runner
  vague_qa/             Vague-QA scoring
  hpc/, colab/          launch scripts for HPC and Colab
baselines/              PHIA, PHA and SDK-agent baselines (same model, same questions)
apps/chat/              a small chat demo over Vague-QA records (see below)
data_processing/        Pulse Sensor + IMU raw signals -> per-minute rows (session.py), benchmark and validation
apps/live/              the deployed chat: device data in, one row per minute, free-text answers with charts (README there)
scripts/                data preparation and single-run scripts
tests/                  unit tests, mirroring dsh_py/
```

Benchmark data (`data/`) and run outputs (`results/`) are not included in the repository.

## Getting started

```bash
# 1. environment (Python 3.11+)
python -m venv .venv
.venv/Scripts/python -m pip install -e .          # Linux/macOS: .venv/bin/python

# 2. credentials: create a .env file with the key of the provider you use, e.g.
#    DEEPSEEK_API_KEY=...        or   LOCAL_LLM_BASE_URL=http://127.0.0.1:8080/v1

# 3. run the tests
.venv/Scripts/python -m pytest -q
```

### Running the harness

```python
from dsh_py.runner import run_task
from dsh_py.llm.providers import deepseek

# `prompt` is a WearableQA-style text: profile, daily records, blood panel, question and options
result = await run_task(prompt, provider=deepseek())
print(result.state.choice, result.state.answer)
```

Evaluation on WearableQA (harness and the model-only baseline on the same questions):

```bash
E2E_PROVIDER=deepseek python eval/end2end/eval_e2e.py --modes harness,direct --limit 30 --results trial.jsonl
```

Providers are selected with `HARNESS_PROVIDER` (runner) or `E2E_PROVIDER` (evaluation): `local` (a model
served by llama.cpp or vLLM), `deepseek`, `openrouter`, `google`.

### Chat demo

`apps/chat` is a minimal web chat over the daily records of one Vague-QA user. Every question goes through the
full harness with a DeepSeek model: the orchestrator plans, the specialists measure, and the page shows the
natural-language answer, a chart of the metric it is based on, and a panel listing the plan and tool calls.

▶ **[Watch the demo video](docs/assets/demo.mp4)**

```bash
export DEEPSEEK_API_KEY=...
.venv/Scripts/python apps/chat/server.py     # then open http://127.0.0.1:8765
```

## Citation

The paper describing HealthHarness is under review. Citation details will be added on publication.

## Authors

Hoale Duc and Minhhuy Le, Intelligent Communication System Laboratory (ICSLab), Phenikaa University, Hanoi,
Vietnam.
