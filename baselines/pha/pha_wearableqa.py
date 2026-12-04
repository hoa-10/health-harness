"""PHA, the Personal Health Agent (Heydari et al., Nature 2026), as a baseline on WearableQA.

    .venv/Scripts/python baselines/pha/pha_wearableqa.py          # settings by env, see below

The released multi-agent system (Google-Health/consumer-health-research, personal_health_agent/) is built exactly
as its own web portal builds it (api/main.py, baseline "pha"): a DataScienceAgent, a DomainExpertAgent (onetwo
ReAct), a HealthCoachAgent(simple_mode=True) given the user context, and create_orchestrator() over the three, each
with its own default temperature (0.7; 0.6 for the domain expert). One question is one fresh conversation:
orchestrator.respond(question). Its prompts, routing, reflection and retry logic are untouched. Adapted only:
- the data: a question's daily records become `summary_df` (one row per date, indexed by `datetime`, the WearableQA
  metric ids as columns); the profile becomes `profile_df` (age, gender, bmi, ethnicity); `activities_df` is empty
  (WearableQA has no per-session table); the cohort reference, when given, becomes `population_df` (its percentiles,
  not stratified by age or gender); no date shifting (PHA's temporal localisation is a load_persona option, not used);
- the dataframe descriptions the data science agent sees (its schema list and the schema block of its code prompts):
  the WearableQA columns instead of the Fitbit ones;
- the domain expert's health record is the portal's (profile + the first 30 days) plus the blood panel;
- web search and Data Commons are off (offline: they answer that the service is unavailable), as for PHIA;
- the model: an OpenAI-compatible Chat Completions endpoint (the local llama-server) through PHA's own OpenAI
  backend, and, for the ReAct domain expert, onetwo's generate_text routed to the same endpoint (onetwo's OpenAI
  backend uses the Responses API, which llama-server lacks).
The question text is the one every system gets (baselines.phia.phia_wearableqa.question_text: options, blood panel,
cohort reference), ending in "End your final answer with a line `Answer: <letter>`".

Each question runs in its own worker process (PHA's code sandbox redirects the process's stdout, so questions must
not share a process); PHA's own log of a question goes to results/wearableqa/pha_logs/<id>.log.

Env: PHA_LIMIT (questions, categories interleaved as in eval_e2e; default 2, 0 = all), PHA_IDS (comma-separated ids),
PHA_WORKERS (questions at once, default 1), PHA_OUT (results file name inside results/wearableqa/),
PHA_BASE_URL/PHA_API_KEY/PHA_MODEL (default: the LOCAL_LLM_* llama-server settings), PHA_EXTRA_BODY (JSON request
fields added to every call, e.g. {"chat_template_kwargs": {"enable_thinking": false}}), PHA_DIR (the PHA code).
Results: results/wearableqa/pha_<model>.jsonl (+ _report.txt); finished ids are skipped on a rerun.

PHA_DATASET=sensorqa runs SensorQA-MC (data/sensorqa_mc.jsonl) instead, results in results/sensorqa/: the user's
recording becomes `summary_df` (minutes of each label per local day) and `activities_df` (one row per run of a
reported label: start_time, end_time, activity_name, duration, PHA's own session columns); there is no profile,
blood panel or population reference; the question already carries its time frame and options.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PHA_DIR = Path(os.environ.get("PHA_DIR", ROOT / "baselines" / "pha" / "upstream" / "personal_health_agent"))
sys.path.insert(0, str(PHA_DIR))

import pandas as pd  # noqa: E402
from onetwo.core.content import ChunkList  # noqa: E402,F401  (the ReAct backend's prompt annotation)

from dsh_py.wearable.data import METRICS  # noqa: E402
from baselines.phia.phia_wearableqa import ANSWER_RULE, INFRA_ERRORS, question_text  # noqa: E402
from eval.end2end.eval_e2e import load_env, load_sample, parse_letter, report  # noqa: E402

RESULTS = ROOT / "results" / "wearableqa"
DATASET = os.environ.get("PHA_DATASET", "wearableqa")
if DATASET == "sensorqa":
    RESULTS = ROOT / "results" / "sensorqa"
    sys.path.insert(0, str(ROOT / "eval" / "sensorqa"))
if DATASET == "vague_qa":   # Vague-QA: the WearableQA path on the user's records up to today, scored by vague_qa/score.py
    RESULTS = ROOT / "results" / "vague_qa"
LOGS =RESULTS / "pha_logs"
DE_TEMPERATURE = 0.6            # DomainExpertAgent.get_agent's default
OFFLINE = "Web search is not available in this environment."
ACTIVITY_COLUMNS = ["start_time", "end_time", "activity_name", "distance", "duration", "calories", "steps",
                    "active_zone_minutes"]
METRIC_LINES = "\n".join(f"- {m.id}: {m.display} ({m.unit}) (float64)." for m in METRICS.values())
SCHEMAS = f"""
# summary_df: Summary DataFrame
This is a summary of the user's daily wearable data. Each row in the summary dataframe represents a single day.
The dataframe is indexed by the date of the record (datetime64[ns]), the index name is `datetime`.
The dataframe has the following columns (absent, or NaN, where the device recorded nothing):
{METRIC_LINES}

# activities_df: Activities DataFrame
It is empty for this user (there are no per-session records); daily exercise totals are the exercise_* columns of
summary_df.

# profile_df: User Profile Dataframe
The profile dataframe is a single row dataframe that contains the following information:
- age: The age of the user in years (float64).
- gender: The gender of the user as a lowercase string ("male" or "female").
- bmi: The body mass index of the user (float64).
- ethnicity: The user's ethnicity (object).

# population_df: Population DataFrame
Reference percentiles of the daily metrics in the study cohort; it is empty when no reference is supplied for this
user. The dataframe has the following columns:
- percentile: An integer: 10, 25, 50, 75 or 90; 0 is the cohort minimum and 100 the cohort maximum.
- age: "all" (the reference is not stratified by age).
- gender: "all" (the reference is not stratified by gender).
- one float64 column per summary_df metric that has a reference (for example rhr, steps, hrv, sleep_duration).
"""

def sensor_schemas() -> str:
    from sensorqa_frames import COLUMNS
    return f"""
# summary_df: Summary DataFrame
The user's phone and watch recording, one row per local day. The dataframe is indexed by the date (datetime64[ns]),
the index name is `datetime`. The dataframe has the following columns (float64):
- recorded_minutes: The minutes the phone recorded that day.
- for each activity or context label, the minutes the user reported it that day: {", ".join(COLUMNS.values())}.

# activities_df: Activities DataFrame
Each row is one run of a reported label (reported minutes joined across gaps of up to 5 minutes), in local time.
The dataframe is indexed by the start time of the run (datetime64[ns]), the index name is `start_time`.
The dataframe has the following columns:
- start_time: The start of the run (datetime64[ns], local time).
- end_time: The end of the run (datetime64[ns], local time).
- activity_name: The label (object), one of the summary_df label columns.
- duration: The minutes reported within the run (float64).

# profile_df: User Profile Dataframe
Not available for this user (a single empty row).

# population_df: Population DataFrame
Not available (empty).
"""


# per worker process: one question at a time, so these totals belong to the question being run
USAGE: dict = {}
_LOCK = threading.Lock()
_SERVER: tuple[str, str, str] = ("", "", "")


def server() -> tuple[str, str, str]:
    base = os.environ.get("PHA_BASE_URL") or os.environ.get("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    key = os.environ.get("PHA_API_KEY") or os.environ.get("LOCAL_LLM_API_KEY", "sk-1")
    model = os.environ.get("PHA_MODEL") or os.environ.get("LOCAL_LLM_MODEL", "local")
    return base, key, model


def reset_usage() -> None:
    USAGE.update(calls=0, prompt_tokens=0, completion_tokens=0, server_errors=[])


def count_calls(extra: dict) -> None:
    """Every Chat Completions call (PHA's backends and the ReAct one) gets PHA_EXTRA_BODY and is counted;
    a server failure is noted so the question is not saved."""
    from openai.resources.chat import completions
    inner = completions.Completions.create

    def create(self, *args, **kwargs):
        if extra:
            kwargs["extra_body"] = {**extra, **(kwargs.get("extra_body") or {})}
        try:
            reply = inner(self, *args, **kwargs)
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
            if any(name in text for name in INFRA_ERRORS):
                with _LOCK:
                    USAGE["server_errors"].append(text[:300])
            raise
        usage = getattr(reply, "usage", None)
        with _LOCK:
            USAGE["calls"] += 1
            USAGE["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            USAGE["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        return reply

    completions.Completions.create = create


def register_react_backend(base: str, key: str, model: str) -> None:
    """onetwo's generate_text (the domain expert's ReAct loop) through the Chat Completions endpoint."""
    from onetwo.builtins import llm
    from openai import OpenAI
    client = OpenAI(base_url=base, api_key=key, timeout=600)

    # onetwo checks the `prompt` annotation (ChunkList is imported at the top of this module)
    async def generate_text(prompt: str | ChunkList, **kwargs):
        stop, temperature = kwargs.get("stop"), kwargs.get("temperature")
        reply = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": str(prompt)}],
            temperature=DE_TEMPERATURE if temperature is None else temperature,
            max_tokens=kwargs.get("max_tokens") or 4096, stop=list(stop)[:4] if stop else None)
        text = reply.choices[0].message.content or ""
        return (text, {}) if kwargs.get("include_details") else text

    llm.reset_defaults()
    llm.generate_text.configure(generate_text)


def use_wearableqa_schema() -> None:
    """The data science agent's schema list (DFS_INFO) and its code prompts' schema block describe WearableQA."""
    from pha.agents import data_science_agent as dsa
    from pha.prompts import data_science_prompts as dsp
    from pha.utils.data_schemas import ACTIVITIES_SCHEMA
    if DATASET == "sensorqa":
        from sensorqa_frames import COLUMNS
        cols = {"datetime": {"description": "The date of the record. This is the index column.",
                             "dtype": "datetime64[ns]"},
                "recorded_minutes": {"description": "Minutes the phone recorded that day.", "dtype": "float64"},
                **{c: {"description": f"Minutes the user reported '{label}' that day.", "dtype": "float64"}
                   for label, c in COLUMNS.items()}}
        runs = {"name": "Activities DataFrame", "variable_name": "activities_df",
                "description": "One row per run of a reported label (reported minutes joined across gaps of up to "
                               "5 minutes), local time.",
                "columns": {"start_time": {"description": "Start of the run.", "dtype": "datetime64[ns]"},
                            "end_time": {"description": "End of the run.", "dtype": "datetime64[ns]"},
                            "activity_name": {"description": "The label.", "dtype": "str"},
                            "duration": {"description": "Minutes reported within the run.", "dtype": "float64"}}}
        dsa.DFS_INFO = [{"name": "Summary DataFrame", "variable_name": "summary_df",
                         "description": "Minutes of each reported label per local day.", "columns": cols},
                        runs,
                        {"name": "User Profile DataFrame", "variable_name": "profile_df",
                         "description": "Not available.", "columns": {}},
                        {"name": "Population DataFrame", "variable_name": "population_df",
                         "description": "Not available.", "columns": {}}]
        for name in dir(dsp):
            value = getattr(dsp, name)
            if isinstance(value, str) and name != "DATAFRAME_SCHEMAS" and dsp.DATAFRAME_SCHEMAS in value:
                setattr(dsp, name, value.replace(dsp.DATAFRAME_SCHEMAS, sensor_schemas()))
        return
    summary = {"name": "Summary DataFrame", "variable_name": "summary_df",
               "description": "This is a summary of the user's daily wearable data. Each row in the summary "
                              "dataframe represents a single day.",
               "columns": {"datetime": {"description": "The date of the record. This is the index column.",
                                        "dtype": "datetime64[ns]"},
                           **{m.id: {"description": f"{m.display} ({m.unit}).", "dtype": "float64"}
                              for m in METRICS.values()}}}
    profile = {"name": "User Profile DataFrame", "variable_name": "profile_df",
               "description": "A single row with the user's profile.",
               "columns": {"age": {"description": "Age in years.", "dtype": "float64"},
                           "gender": {"description": '"male" or "female".', "dtype": "str"},
                           "bmi": {"description": "Body mass index.", "dtype": "float64"},
                           "ethnicity": {"description": "Ethnicity.", "dtype": "str"}}}
    population = {"name": "Population DataFrame", "variable_name": "population_df",
                  "description": "Reference percentiles of the daily metrics in the study cohort (not stratified "
                                 "by age or gender); empty when no reference is supplied.",
                  "columns": {"percentile": {"description": "10, 25, 50, 75 or 90; 0 = cohort minimum, 100 = "
                                                            "cohort maximum.", "dtype": "int"},
                              **{m.id: {"description": f"{m.display} ({m.unit}) at this percentile.",
                                        "dtype": "float64"} for m in METRICS.values()}}}
    dsa.DFS_INFO = [summary, ACTIVITIES_SCHEMA, profile, population]
    for name in dir(dsp):
        value = getattr(dsp, name)
        if isinstance(value, str) and name != "DATAFRAME_SCHEMAS" and dsp.DATAFRAME_SCHEMAS in value:
            setattr(dsp, name, value.replace(dsp.DATAFRAME_SCHEMAS, SCHEMAS))


def offline_domain_expert_class():
    """PHA's DomainExpertAgent with its web search and Data Commons tools answering that they are unavailable."""
    from onetwo.stdlib.tool_use import llm_tool_use
    from pha.agents import domain_expert_agent as dea

    class OfflineDomainExpertAgent(dea.DomainExpertAgent):
        def _setup_search_tool(self):
            def search_tool(query: str, max_results: int = 3) -> tuple:
                return [], [OFFLINE]
            return llm_tool_use.Tool(
                name="search", function=search_tool,
                description=("API for performing a web search, which provides a list of URLs and relevant snippets "
                             "for the given query. Given a search query, this tool finds authoritative health "
                             "information with URLs for citation."),
                example=dea.ORGANIC_SEARCH_TOOL_EXAMPLE, color="blue")

        def _setup_datacommons_tool(self):
            def datacommons_natural_language_query(query: str) -> dict:
                return {"error": OFFLINE}
            return llm_tool_use.Tool(
                name="datacommons_natural_language_query", function=datacommons_natural_language_query,
                description=("API for querying DataCommons. Given a natural language query, this tool queries "
                             "datacommons to find accurate statistics from authoritative sources like CDC, WHO, and "
                             "Census Bureau. Use this for population-level health statistics, mortality data, "
                             "disease prevalence, and demographic health information."),
                example=dea.DC_EXAMPLE_RESPONSE, color="blue")

    return OfflineDomainExpertAgent


def frames(data: dict):
    """summary_df, activities_df, profile_df and population_df in PHA's layout."""
    from pha.utils.data_schemas import PhdaDataFrame
    daily = [d for d in (data.get("daily") or []) if d.get("date")]
    summary = pd.DataFrame(daily) if daily else pd.DataFrame(columns=["date"])
    # the sandbox reloads the frames from CSV without the index and re-indexes on a `datetime` column, as PHA's
    # own persona files have it
    summary.insert(0, "datetime", pd.to_datetime(summary.pop("date")))
    summary.index = pd.DatetimeIndex(summary["datetime"], name="datetime")
    activities = pd.DataFrame(columns=ACTIVITY_COLUMNS)
    activities.index = pd.DatetimeIndex([], name="start_time")
    p = data.get("profile") or {}
    profile = pd.DataFrame([{"age": p.get("age"), "gender": {"f": "female", "m": "male"}.get(p.get("sex"), p.get("sex")),
                             "bmi": p.get("bmi"), "ethnicity": p.get("ethnicity")}])
    rows = {}
    for metric, refs in (data.get("cohort") or {}).items():
        for name, value in refs.items():
            pct = {"_min": 0, "_max": 100}.get(name) if name.startswith("_") else int(name.lstrip("p"))
            rows.setdefault(pct, {"percentile": pct, "age": "all", "gender": "all"})[metric] = value
    population = pd.DataFrame([rows[k] for k in sorted(rows)]) if rows else pd.DataFrame(
        columns=["percentile", "age", "gender"])
    return PhdaDataFrame(summary), PhdaDataFrame(activities), profile, PhdaDataFrame(population)


def sensor_frames(user: str):
    """summary_df, activities_df, profile_df and population_df of a SensorQA recording, in PHA's layout."""
    from pha.utils.data_schemas import PhdaDataFrame
    from sensorqa_frames import daily_minutes, label_runs
    summary = daily_minutes(user).astype(float)
    summary.insert(0, "datetime", summary.index)
    summary.index = pd.DatetimeIndex(summary["datetime"], name="datetime")
    runs = label_runs(user).rename(columns={"start": "start_time", "end": "end_time", "label": "activity_name",
                                            "minutes": "duration"})
    runs["duration"] = runs["duration"].astype(float)
    runs.index = pd.DatetimeIndex(runs["start_time"], name="start_time")
    profile = pd.DataFrame([{"age": None, "gender": None}])
    return PhdaDataFrame(summary), PhdaDataFrame(runs), profile, PhdaDataFrame(pd.DataFrame())


def user_context(profile: pd.DataFrame, summary: pd.DataFrame) -> str:
    """The portal's user context for the health coach (api/main.py: _create_user_context)."""
    row = profile.iloc[0]
    parts = ["[USER PROFILE]", f"Age: {row['age']} years old", f"Sex: {row['gender']}"] \
        if pd.notna(row.get("age")) else ["[USER PROFILE]", "Not available."]
    if len(summary):
        parts += ["\n[AVAILABLE DATA]", f"Health data: {len(summary)} days of records from "
                  f"{summary.index.min():%Y-%m-%d} to {summary.index.max():%Y-%m-%d}"]
    return "\n".join(parts)


def health_record(profile: pd.DataFrame, summary: pd.DataFrame, blood: dict | None) -> str:
    """The portal's health record for the domain expert (profile + first 30 days), plus the blood panel."""
    text = f"## User Profile\n{profile.to_string()}\n\n## Recent Health Summary\n{summary.head(30).to_string()}"
    if blood:
        text += "\n\n## Blood Test Results\n" + "\n".join(f"{k}: {v}" for k, v in blood.items())
    return text


def init_worker() -> None:
    """Once per worker process: environment, schema, offline tools, model endpoints."""
    global _SERVER
    load_env()
    base, key, model = _SERVER = server()
    os.environ["OPENAI_BASE_URL"], os.environ["OPENAI_API_KEY"] = base, key   # PHA's OpenAI backends read these
    import pha.agents  # noqa: F401  (imports onetwo and applies PHA's own OpenAI compatibility patch)
    use_wearableqa_schema()
    count_calls(json.loads(os.environ.get("PHA_EXTRA_BODY") or "{}"))
    register_react_backend(base, key, model)
    reset_usage()


def build(data: dict, user: str | None = None):
    """PHA as the portal builds it (api/main.py, baseline "pha"); `user` = a SensorQA recording instead of `data`."""
    from pha.agents import DataScienceAgent, HealthCoachAgent, create_orchestrator
    from pha.llm import get_llm_backend
    _, key, model = _SERVER
    summary, activities, profile, population = sensor_frames(user) if user else frames(data)
    ds = DataScienceAgent(llm_backend=get_llm_backend("openai", api_key=key, model_name=model, temperature=0.7),
                          summary_df=summary, activities_df=activities, profile_df=profile, population_df=population)
    de = offline_domain_expert_class()(search_backend="offline")
    de.setup_agent()
    de.set_user_health_data(health_record(profile, summary, data.get("blood")))
    coach = HealthCoachAgent(simple_mode=True)
    coach.configure(api_key=key, provider="openai", model_name=model)
    coach.initialize_context(user_context(profile, summary))
    return create_orchestrator(api_key=key, provider="openai", model_name=model, data_science_agent=ds,
                               domain_expert_agent=de, health_coach_agent=coach)


def run_one(row: dict) -> dict:
    reset_usage()
    sensor = DATASET == "sensorqa"
    data = {} if sensor else json.loads(row["data"])
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{row['id']}.log"
    t0 = time.time()
    answer, failure, orch = "", None, None
    with open(log, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            orch = build(data, row["user"] if sensor else None)
            answer = orch.respond(row["question"] + ANSWER_RULE if sensor else question_text(row, data)) or ""
        except Exception as error:  # an agent or backend failure is recorded, not fatal
            failure = f"{type(error).__name__}: {error}"
            traceback.print_exc()
    choice = parse_letter(answer, "".join(row["options"]) if sensor else "ABCDEFGHIJ")
    infra = bool(USAGE["server_errors"]) or any(name in (failure or "") for name in INFRA_ERRORS)
    insights = {k: str(v)[:3000] for k, v in (orch.get_agent_insights() if orch else {}).items()}
    if DATASET == "vague_qa":
        from baselines.common.vague_rows import record
        return record(row, choice, answer, failure, time.time() - t0, mode="pha", calls=USAGE["calls"],
                      prompt_tokens=USAGE["prompt_tokens"], completion_tokens=USAGE["completion_tokens"],
                      main_agent=getattr(orch, "main_agent", None),
                      supporting_agents=getattr(orch, "supporting_agents", None), insights=insights, infra=infra,
                      server_errors=USAGE["server_errors"][:5], log=str(log.relative_to(ROOT)))
    labels =({"kind": row["kind"], "split": row["split"], "scope": row["scope"], "n_options": len(row["options"]),
               "agent_mode": "pha"} if sensor else
              {"category": row["category"], "reasoning_group": row["reasoning_group"], "signal": row["signal"]})
    return {"id": row["id"], **labels, "truth": row["answer"], "mode": "pha", "choice": choice,
            "correct": choice == row["answer"], "seconds": round(time.time() - t0, 1),
            "calls": USAGE["calls"], "prompt_tokens": USAGE["prompt_tokens"],
            "completion_tokens": USAGE["completion_tokens"],
            "main_agent": getattr(orch, "main_agent", None), "supporting_agents": getattr(orch, "supporting_agents", None),
            "answer": answer, "insights": insights, "failure": failure, "infra": infra,
            "server_errors": USAGE["server_errors"][:5], "log": str(log.relative_to(ROOT))}


def main() -> None:
    load_env()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    model = server()[2]
    ids = [i for i in os.environ.get("PHA_IDS", "").split(",") if i]
    if DATASET == "sensorqa":
        from run_sensorqa import load_questions
        sample = load_questions()
    elif DATASET == "vague_qa":
        from baselines.common.vague_rows import as_rows
        sample = as_rows(int(os.environ.get("PHA_LIMIT", "2")))   # the first N with question types interleaved
    else:
        sample = load_sample(100_000)
    limit = int(os.environ.get("PHA_LIMIT", "2"))   # 0 = every question
    sample = [r for r in sample if r["id"] in ids] if ids else (sample[:limit] if limit else sample)
    out = RESULTS / os.environ.get("PHA_OUT", f"pha_{model.split('/')[-1]}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
    todo = [r for r in sample if r["id"] not in done]
    workers = max(1, int(os.environ.get("PHA_WORKERS", "1")))
    print(f"PHA on {DATASET} | model {model} | {len(todo)} to run ({len(done)} already in {out.name}) | "
          f"{workers} at once | logs in {LOGS.relative_to(ROOT)}")
    failed_in_a_row = 0
    # a question that met a server failure (unreachable, 5xx) is not saved, so a rerun retries it; three in a row
    # stop the run
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker) as pool:
        futures = {pool.submit(run_one, row): row for row in todo}
        for i, future in enumerate(as_completed(futures), 1):
            row, rec = futures[future], future.result()
            print(f"[{i}/{len(todo)}] {row['id']} {row.get('category') or row.get('kind') or row.get('type')}:{rec['choice']} (truth {rec['truth']}) "
                  f"{'OK' if rec['correct'] else 'X'} {rec['seconds']}s {rec['calls']} calls "
                  f"main={rec['main_agent']} support={rec['supporting_agents'] or '-'}"
                  + (f" | NOT SAVED (server): {(rec['server_errors'] or [rec['failure']])[0][:200]}" if rec["infra"]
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
        text = sensorqa_report(rows, f"pha ({model})")
    elif DATASET == "vague_qa":
        from eval.vague_qa.score import main as score_main
        sys.argv = [sys.argv[0], str(out)]
        score_main()   # prints the score and writes <out>_score.txt
        return
    else:
        text = report(rows, ["pha"], model)
    out.with_name(out.stem + "_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
