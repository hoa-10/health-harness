"""PHIA (Merrill et al., Nature Communications 2026) as a baseline on WearableQA.

    .venv/Scripts/python baselines/phia/phia_wearableqa.py          # settings by env, see below

The official PHIA agent from baselines/phia/upstream/ (its ReAct loop, tool_code Python tool, few-shot
exemplars and prompts) is used as released. Only three things are adapted, as its README asks for other data:
- the data: a question's daily records become `summary_df` (one row per date, the WearableQA metric ids as
  columns); the profile becomes `profile`; `activities_df` is empty (WearableQA has no per-session table);
- the dataframe description in the preamble: the WearableQA columns instead of the Fitbit ones;
- web search is off (mock), since the harness has none.
The blood panel and cohort reference, which PHIA has no dataframe for, are given in the question text, as the
original WearableQA prompt gives them. The final reply must end with `Answer: <letter>`.

Env: PHIA_LIMIT (questions, categories interleaved as in eval_e2e; default 2, 0 = all), PHIA_IDS (comma-separated ids),
PHIA_WORKERS (questions at once, default 1), PHIA_OUT (results file name inside results/wearableqa/),
PHIA_BACKEND (gemini: onetwo's Gemini backend, PHIA_MODEL default models/gemini-3.5-flash-lite; chat: an OpenAI-compatible
Chat Completions endpoint, PHIA_BASE_URL/PHIA_API_KEY/PHIA_MODEL, defaulting to the LOCAL_LLM_* llama-server settings),
PHIA_EXTRA_BODY (JSON request fields, e.g. {"reasoning_effort": "none"}), PHIA_SHOTS (exemplars, default 10),
PHIA_DEBUG (print each LLM reply), PHIA_DIR (the PHIA clone).
Results: results/wearableqa/phia_<model>.jsonl (+ _report.txt); finished ids are skipped on a rerun.

PHIA_DATASET=sensorqa runs SensorQA-MC (data/sensorqa_mc.jsonl) instead, results in results/sensorqa/: the user's
recording becomes `summary_df` (minutes of each label per local day) and `activities_df` (one row per run of a
reported label, the table PHIA keeps sessions in); the question already carries its time frame and options.
"""

from __future__ import annotations

import glob
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PHIA_DIR = Path(os.environ.get("PHIA_DIR", ROOT / "baselines" / "phia" / "upstream"))
sys.path.insert(0, str(PHIA_DIR))

import pandas as pd  # noqa: E402
from onetwo.core.content import ChunkList  # noqa: E402,F401  (the chat backend's prompt annotation)

from dsh_py.wearable.data import METRICS  # noqa: E402
from eval.end2end.eval_e2e import load_env, load_sample, parse_letter, report  # noqa: E402

RESULTS = ROOT / "results" / "wearableqa"
DATASET = os.environ.get("PHIA_DATASET", "wearableqa")
if DATASET == "sensorqa":
    RESULTS = ROOT / "results" / "sensorqa"
    sys.path.insert(0, str(ROOT / "eval" / "sensorqa"))
if DATASET == "vague_qa":   # Vague-QA: the WearableQA path on the user's records up to today, scored by vague_qa/score.py
    RESULTS = ROOT / "results" / "vague_qa"
ACTIVITY_COLUMNS = ["startTime", "endTime", "activityName", "distance", "duration", "elevationGain",
                    "averageHeartRate", "calories", "steps", "activeZoneMinutes", "speed"]
# the model server was unreachable or failing: not the agent's answer, so the question is retried on a rerun
INFRA_ERRORS = ("APIConnectionError", "APITimeoutError", "InternalServerError", "RateLimitError",
                "Connection refused", "Error code: 502", "Error code: 503", "Error code: 504")
ANSWER_RULE ="\n\nThis is a multiple-choice question. End your final answer with a line `Answer: <letter>`."


def dataframes_preamble() -> str:
    """PHIA's preamble with the dataframe section describing the WearableQA data instead of Fitbit's."""
    import prompt_templates as pt
    head = pt.AGENT_PREAMBLE.split("#### You have access to the two dataframes below:")[0]
    cols = "\n".join(f"    - `{m.id}`: {m.display} ({m.unit}) (float64)." for m in METRICS.values())
    return head + (
        "#### You have access to the two dataframes below:\n\n"
        "- `summary_df`: This is a summary of the user's daily wearable data. It's a pandas DataFrame indexed by "
        "the date of the record (DatetimeIndex), one row per recorded day, with the following columns (a column "
        "is absent or NaN where the device recorded nothing):\n" + cols + "\n\n"
        "- `activities_df`: The user's individual activity sessions. It is empty for this user; daily exercise "
        "totals are in `summary_df`.\n\n"
        "#### You also have access to a profile dataframe:\n\n"
        "The profile dataframe contains the user's profile keys (e.g., age, sex, bmi) when supplied.\n"
    )


def sensor_preamble() -> str:
    """PHIA's preamble with the dataframe section describing a SensorQA recording."""
    import prompt_templates as pt
    from sensorqa_frames import COLUMNS
    head = pt.AGENT_PREAMBLE.split("#### You have access to the two dataframes below:")[0]
    return head + (
        "#### You have access to the two dataframes below:\n\n"
        "- `summary_df`: The user's phone and watch recording, one row per local day, indexed by the date "
        "(DatetimeIndex). Columns (float64): `recorded_minutes` (minutes the phone recorded that day) and, for each "
        "activity or context label, the minutes the user reported it that day: "
        + ", ".join(f"`{c}`" for c in COLUMNS.values()) + ".\n\n"
        "- `activities_df`: One row per run of a reported label (reported minutes joined across gaps of up to 5 "
        "minutes), indexed by its start time in local time (DatetimeIndex). Columns: `startTime` and `endTime` "
        "(datetime64, local time), `activityName` (the label, one of the summary_df label columns) and `duration` "
        "(the minutes reported within the run, float64).\n\n"
        "#### You also have access to a profile dataframe:\n\n"
        "The profile dataframe is empty for this user.\n"
    )


def sensor_frames(user: str):
    from data_utils import ChiaDataFrame
    from sensorqa_frames import daily_minutes, label_runs
    runs = label_runs(user).rename(columns={"start": "startTime", "end": "endTime", "label": "activityName",
                                            "minutes": "duration"})
    runs["duration"] = runs["duration"].astype(float)
    runs.index = pd.DatetimeIndex(runs["startTime"], name="startTime")
    return ChiaDataFrame(daily_minutes(user).astype(float)), ChiaDataFrame(runs), pd.DataFrame([{}])


def frames(data: dict):
    """summary_df (ChiaDataFrame by date), an empty activities_df, and the profile as a one-row frame."""
    from data_utils import ChiaDataFrame
    daily = pd.DataFrame(data.get("daily") or [{"date": None}])
    daily = daily.dropna(subset=["date"]) if "date" in daily else daily
    daily.index = pd.DatetimeIndex(pd.to_datetime(daily.pop("date")), name="datetime")
    activities = pd.DataFrame(columns=ACTIVITY_COLUMNS)
    activities.index = pd.DatetimeIndex([], name="startTime")
    return ChiaDataFrame(daily), ChiaDataFrame(activities), pd.DataFrame([data.get("profile") or {}])


def question_text(row: dict, data: dict) -> str:
    """The WearableQA question with its options, plus the context PHIA has no dataframe for."""
    fmt = lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)  # noqa: E731
    parts = []
    if data.get("blood"):
        parts.append("=== BLOOD BIOMARKER PANEL ===\n " + ", ".join(f"{k}: {fmt(v)}" for k, v in data["blood"].items()))
    if data.get("cohort"):
        parts.append("=== COHORT REFERENCE (population percentiles) ===\n" + "\n".join(
            f"  {m}: " + ", ".join(f"{k}={fmt(v)}" for k, v in refs.items()) for m, refs in data["cohort"].items()))
    daily = data.get("daily") or []
    parts.append("=== SENSOR DATA ===\n" + (f"Daily records from {daily[0]['date']} to {daily[-1]['date']} are in "
                                            "`summary_df`." if daily else "No daily sensor data is recorded."))
    q = row["question"]
    at = q.find("=== QUESTION")
    context = "\n\n".join(parts) + "\n\n"
    return (q[:at] + context + q[at:] if at >= 0 else context + q) + ANSWER_RULE


def register_chat_backend() -> str:
    """onetwo's generate_text through an OpenAI-compatible Chat Completions endpoint (llama-server, Gemini's
    OpenAI endpoint, ...): onetwo's own OpenAI backend uses the Responses API, which llama-server lacks.
    The whole ReAct prompt goes as one user message; PHIA's stop sequences are passed through."""
    from onetwo.builtins import llm
    from openai import OpenAI
    base = os.environ.get("PHIA_BASE_URL") or os.environ.get("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    key = os.environ.get("PHIA_API_KEY") or os.environ.get("LOCAL_LLM_API_KEY", "sk-1")
    model = os.environ.get("PHIA_MODEL") or os.environ.get("LOCAL_LLM_MODEL", "local")
    # a synchronous client: every ot.run (one per question) runs on a new event loop, so an async client made
    # here would be bound to the first, closed loop
    client = OpenAI(base_url=base, api_key=key, timeout=600)
    extra = json.loads(os.environ.get("PHIA_EXTRA_BODY") or "{}")   # e.g. {"reasoning_effort": "none"}

    # onetwo checks the implementation's `prompt` annotation (resolved in this module: ChunkList is imported at the
    # top); the other generate_text arguments arrive as keyword arguments.
    async def generate_text(prompt: str | ChunkList, **kwargs):
        stop, temperature = kwargs.get("stop"), kwargs.get("temperature")
        reply = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": str(prompt)}],
            temperature=0.0 if temperature is None else temperature, max_tokens=kwargs.get("max_tokens") or 4096,
            stop=list(stop)[:4] if stop else None, extra_body=extra or None)
        text = reply.choices[0].message.content or ""
        if os.environ.get("PHIA_DEBUG"):
            print(f"[llm] finish={reply.choices[0].finish_reason} prompt_chars={len(str(prompt))} "
                  f"stop={stop} reply={text[:400]!r}")
        return (text, {}) if kwargs.get("include_details") else text

    llm.reset_defaults()
    llm.generate_text.configure(generate_text)
    return model


def register_backend() -> str:
    backend = os.environ.get("PHIA_BACKEND", "gemini")
    if backend == "chat":
        return register_chat_backend()
    if backend != "gemini":
        raise SystemExit(f"PHIA_BACKEND={backend!r}: use gemini or chat")
    from onetwo.backends import gemini_api
    model = os.environ.get("PHIA_MODEL", "models/gemini-3.5-flash-lite")
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("google_api_key")
    # chat_model_name defaults to a retired model that the backend checks for at start-up
    gemini_api.GeminiAPI(generate_model_name=model, chat_model_name=model, api_key=key, temperature=0.0).register()
    return model


def run_one(row: dict, exemplars: list[str]) -> dict:
    from onetwo import ot
    import phia_agent
    if DATASET == "sensorqa":
        summary, activities, profile = sensor_frames(row["user"])
        text, preamble, letters = row["question"] + ANSWER_RULE, sensor_preamble(), "".join(row["options"])
    else:
        data = json.loads(row["data"])
        summary, activities, profile = frames(data)
        text, preamble, letters = question_text(row, data), dataframes_preamble(), "ABCDEFGHIJ"
    agent = phia_agent.get_react_agent(summary_df=summary, activities_df=activities, profile_df=profile,
                                       example_files=exemplars, use_mock_search=True)
    agent.prompt.text = preamble + phia_agent.PHIA_REACT_PROMPT_TEXT
    t0 = time.time()
    answer, state, failure = "", None, None
    try:
        answer, state = ot.run(agent(inputs=phia_agent.QUESTION_PREFIX + text, return_final_state=True))
    except Exception as error:  # an agent or backend failure is recorded, not fatal
        failure = f"{type(error).__name__}: {error}"
    choice = parse_letter(str(answer or ""), letters)
    steps = [{"thought": s.thought, "action": str(s.action), "observation": str(s.observation)[:2000]}
             for s in (state.updates if state else [])]
    # onetwo turns some backend errors into an '#ERROR#' reply instead of raising: look for them there too
    seen = " ".join([failure or "", str(answer or "")] + [s["observation"] for s in steps])
    infra = any(name in seen for name in INFRA_ERRORS)
    if DATASET == "vague_qa":
        from baselines.common.vague_rows import record
        return record(row, choice, str(answer or ""), failure, time.time() - t0, mode="phia", n_steps=len(steps),
                      steps=steps, infra=infra)
    labels =({"kind": row["kind"], "split": row["split"], "scope": row["scope"], "n_options": len(row["options"]),
               "agent_mode": "phia"} if DATASET == "sensorqa" else
              {"category": row["category"], "reasoning_group": row["reasoning_group"], "signal": row["signal"]})
    return {"id": row["id"], **labels, "truth": row["answer"], "mode": "phia", "choice": choice,
            "correct": choice == row["answer"], "seconds": round(time.time() - t0, 1), "n_steps": len(steps),
            "answer": str(answer or ""), "steps": steps, "failure": failure, "infra": infra}


def few_shot_files() -> list[str]:
    """PHIA_SHOTS exemplars (default 10) drawn once with a fixed seed: PHIA's own evaluations used 10 shots
    (random or kNN; data/auto_eval), and all 46 make a ~48k-token prompt that a 25k-token server slot cannot hold."""
    every = sorted(glob.glob(str(PHIA_DIR / "few_shots" / "*.ipynb")))
    shots = int(os.environ.get("PHIA_SHOTS", "10"))
    return sorted(random.Random(0).sample(every, shots)) if 0 < shots < len(every) else every


def main() -> None:
    load_env()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    model = register_backend()
    ids = [i for i in os.environ.get("PHIA_IDS", "").split(",") if i]
    if DATASET == "sensorqa":
        from run_sensorqa import load_questions
        sample = load_questions()
    elif DATASET == "vague_qa":
        from baselines.common.vague_rows import as_rows
        sample = as_rows(int(os.environ.get("PHIA_LIMIT", "2")))   # the first N with question types interleaved
    else:
        sample = load_sample(100_000)
    limit = int(os.environ.get("PHIA_LIMIT", "2"))   # 0 = every question
    sample = [r for r in sample if r["id"] in ids] if ids else (sample[:limit] if limit else sample)
    out = RESULTS / os.environ.get("PHIA_OUT", f"phia_{model.split('/')[-1]}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
    todo = [r for r in sample if r["id"] not in done]
    exemplars = few_shot_files()
    workers = max(1, int(os.environ.get("PHIA_WORKERS", "1")))
    print(f"PHIA on WearableQA | model {model} | {len(todo)} to run ({len(done)} already in {out.name}) | "
          f"{len(exemplars)} exemplars | {workers} at once")
    failed_in_a_row = 0
    # one thread per question at a time: each ot.run gets its own event loop; results are written here, in order
    # of completion. A question that met a server failure (unreachable, 5xx) is not saved, so a rerun
    # retries it; three in a row stop the run.
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(run_one, row, exemplars): row for row in todo}
        for i, future in enumerate(as_completed(futures), 1):
            row, rec = futures[future], future.result()
            print(f"[{i}/{len(todo)}] {row['id']} {row.get('category') or row.get('kind') or row.get('type')}: {rec['choice']} (truth {rec['truth']}) "
                  f"{'OK' if rec['correct'] else 'X'} {rec['seconds']}s {rec['n_steps']} steps"
                  + (f" | NOT SAVED (server): {(rec['failure'] or rec.get('answer') or rec.get('answer_text'))[:200]}" if rec["infra"]
                     else f" | {rec['failure'][:200]}" if rec["failure"] else ""))
            if rec["infra"]:
                failed_in_a_row += 1
                if failed_in_a_row >= 3:
                    for f in futures:
                        f.cancel()
                    sys.exit("three questions in a row failed (is the model server up?); rerun to resume")
                continue
            failed_in_a_row = 0
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if not out.exists():
        return
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    if DATASET == "sensorqa":
        from run_sensorqa import report as sensorqa_report
        text = sensorqa_report(rows, f"phia ({model})")
    elif DATASET == "vague_qa":
        from eval.vague_qa.score import main as score_main
        sys.argv = [sys.argv[0], str(out)]
        score_main()   # prints the score and writes <out>_score.txt
        return
    else:
        text = report(rows, ["phia"], model)
    out.with_name(out.stem + "_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
