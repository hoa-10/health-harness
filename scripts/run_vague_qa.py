"""Run the harness on the Vague-QA set: each question gets only its user's daily records up to `today`.

    uv run --no-project --python 3.13 --with pydantic --with httpx --with pyarrow python scripts/run_vague_qa.py
    (HPC: bash eval/hpc/run_hpc_vague.sh; settings by env: VAGUE_OUT, VAGUE_WORKERS, VAGUE_LIMIT, HARNESS_PROVIDER)

No arguments: edit the settings below the imports. The agent sees the question, the options, the user's daily records up to `today` (read through the
harness tools, never pasted into the prompt) and a clock set to `today`. Gold fields (answer, gold_query,
gold_values, question_en) are never put into the input. One JSON line per question goes to OUT
(questions already there are skipped, so a stopped run can be resumed); the score is printed at the end and
saved next to OUT (eval/vague_qa/score.py).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from datetime import date, datetime, time as dtime
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsh_py.runner import provider_by_name, run_task  # noqa: E402
from dsh_py.wearable import METRICS  # noqa: E402
from eval.vague_qa.score import main as score_main  # noqa: E402
import dsh_py.orchestration.lead as lead  # noqa: E402

# Vague-QA asks about any calendar period, so its lead also gets the two date-range tools (WearableQA keeps the
# default five). This is the tool set the reported Vague-QA run used; main() applies it.
VAGUE_LEAD_TOOLS = (*lead.LEAD_TOOLS[:3], "compare_ranges", "trend_range", *lead.LEAD_TOOLS[3:])


def load_env(path: Path = ROOT / ".env") -> None:
    """Load missing environment variables from the project .env file."""
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

ITEMS = ROOT / "data" / "vague_qa" / "all_users.jsonl"
DAILY = ROOT / "data" / "wearable_users" / "daily.parquet"
PUBLIC = ("id", "user_id", "today", "question", "options")   # all the agent may see

# --- settings ------------------------------------------------------------------------------------------------
USERS: list[int] | None = None        # None = all 20 users; e.g. [1, 2] for a quick trial
PROVIDER = os.environ.get("HARNESS_PROVIDER", "local")  # local (llama-server), google, ...
BENCHMARK_PROTOCOL = "harness_lead_v3"
OUT = ROOT / os.environ.get("VAGUE_OUT", "results/vague_qa/results.jsonl")
WORKERS = int(os.environ.get("VAGUE_WORKERS", "1"))    # questions at once (= server slots on the HPC)
LIMIT = int(os.environ.get("VAGUE_LIMIT", "0"))        # 0 = all; N = the first N with question types interleaved
WORKSPACE = ROOT / "results" / "vague_qa" / "work"
# What the final answer must state besides the letter: the metric and the dates it was computed on.
OUTPUT_FORMAT = (
    "End your reply with these lines, the Answer line last:\n"
    "METRIC: <the metric id your answer is computed from, e.g. steps>\n"
    "DATE_RANGE: <YYYY-MM-DD> to <YYYY-MM-DD>\n"
    "Answer: <letter>\n"
    "DATE_RANGE gives the exact inclusive dates the answer is computed on. When the question compares two periods, "
    "give the period asked about first and the period it is compared with second, separated by a semicolon."
)
_METRIC_LINE = re.compile(r"(?im)^\s*\**METRIC\**\s*:\s*\**\s*([A-Za-z_ ()%0-9]+?)\s*\**\s*$")
_RANGE_LINE = re.compile(r"(?im)^\s*\**DATE_RANGE\**\s*:\s*(.+)$")
_RANGE = re.compile(r"(\d{4}-\d{2}-\d{2})\s*(?:to|-|–|\.\.)\s*(\d{4}-\d{2}-\d{2})")


def declared(text: str) -> dict:
    """The METRIC and DATE_RANGE lines of the final answer (None when missing)."""
    m, r = _METRIC_LINE.findall(text or ""), _RANGE_LINE.findall(text or "")
    return {"declared_metric": m[-1].strip() if m else None,
            "declared_ranges": [list(x) for x in _RANGE.findall(r[-1])] if r else None}


def load_daily(path: Path = DAILY) -> dict[int, list[dict]]:
    import pyarrow.parquet as pq
    by_user: dict[int, list[dict]] = {}
    for row in pq.read_table(path).to_pylist():
        by_user.setdefault(row["user_id"], []).append(row)
    for rows in by_user.values():
        rows.sort(key=lambda r: r["date"])
    return by_user


def task_text(item: dict, rows: list[dict]) -> str:
    """The question as harness input: daily records up to `today` in the WearableQA row format
    (the runner keeps them out of the prompt and serves them through the tools), then question and options."""
    today = date.fromisoformat(item["today"])
    lines = []
    for r in rows:
        if r["date"] > today:
            break
        pairs = [f"{METRICS[m].display}={r[m]:g}" for m in METRICS if r.get(m) is not None]
        if pairs:
            lines.append(f"{r['date']}: " + ", ".join(pairs))
    options = "\n".join(f"{k}. {v}" for k, v in item["options"].items())
    return f"=== SENSOR DATA ===\n" + "\n".join(lines) + f"\n\n=== QUESTION ===\n{item['question']}\n\n=== OPTIONS ===\n{options}\n"


def tool_calls(state) -> list[dict]:
    """Every tool call of the run (the lead's, then each delegated worker's), from the agents' traces: each agent
    loop keeps its own session, so the run's session holds none of them."""
    calls = []
    for node in state.nodes.values():
        for step in node.trace:
            if "call" not in step:
                continue
            try:
                args = json.loads(step["args"] or "{}")
            except json.JSONDecodeError:
                args = {"_raw": step["args"]}
            calls.append({"name": step["call"], "args": args, "agent": node.id})
    return calls


def configured_provider():
    """Resolve after load_env(), so HARNESS_PROVIDER in .env takes effect."""
    return provider_by_name(os.environ.get("HARNESS_PROVIDER", PROVIDER))


async def main() -> None:
    lead.LEAD_TOOLS = VAGUE_LEAD_TOOLS
    load_env()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)   # progress shows up at once in a nohup log
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    items = [i for i in items if not USERS or i["user_id"] in USERS]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()} if OUT.exists() else set()
    if LIMIT:   # the first LIMIT questions taken round-robin over the types, so a trial covers every type
        by_type: dict[str, list[dict]] = {}
        for i in items:
            by_type.setdefault(i["type"], []).append(i)
        mixed = [i for group in zip_longest(*by_type.values()) for i in group if i]
        items = mixed[:LIMIT]
    items = [i for i in items if i["id"] not in done]
    print(f"{len(items)} questions to run ({len(done)} already in {OUT}), {WORKERS} at once")
    daily = load_daily()
    provider = configured_provider()
    WORKSPACE.mkdir(parents=True, exist_ok=True)

    correct, finished = 0, 0
    gate = asyncio.Semaphore(max(1, WORKERS))

    async def one(gold: dict) -> None:
        nonlocal correct, finished
        async with gate:
            rec = await run_one(gold, daily, provider)
        correct += rec["correct"]
        finished += 1
        with OUT.open("a", encoding="utf-8") as f:   # one write per question, from the event loop thread
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(f"[{finished}/{len(items)}] {rec['id']} {rec['type']:7} {rec.get('mode') or '-':6} choice={rec['choice']} "
              f"truth={rec['truth']} {'OK' if rec['correct'] else 'WRONG'} {rec['seconds']:.0f}s "
              f"tools={[c['name'] for c in rec['tool_calls']]}"
              + (f" | {rec['failure']}" if rec.get("failure") else ""))

    await asyncio.gather(*(one(g) for g in items))
    print(f"\n{correct}/{len(items)} correct this run\n")
    if OUT.exists():
        sys.argv = [sys.argv[0], str(OUT)]
        score_main()   # prints the score and writes <OUT>_score.txt


async def run_one(gold: dict, daily: dict, provider) -> dict:
    """One question through the harness; any failure is recorded instead of stopping the batch."""
    item = {f: gold[f] for f in PUBLIC}
    today = date.fromisoformat(item["today"])
    t = time.time()
    rec = {"id": item["id"], "user_id": item["user_id"], "today": item["today"], "type": gold["type"],
           "protocol": BENCHMARK_PROTOCOL}
    try:
        res = await run_task(task_text(item, daily[item["user_id"]]), provider=provider, workspace=WORKSPACE,
                             now=datetime.combine(today, dtime(9, 0)), data_window=False,
                             output_format=OUTPUT_FORMAT)
        s = res.state
        rec |= {"model": provider.models.get("medium"), "mode": s.mode, "choice": s.choice, "tier": res.tier,
                "answer_text": s.answer, "failure": s.failure,
                "llm_calls": s.budget.llm_calls, "tool_calls": tool_calls(s),
                "plan": [(n["id"], n["agent"]) for n in s.plan.nodes] if s.plan.nodes else None,
                **declared(s.answer)}
    except Exception as exc:   # one broken run must not stop the batch
        rec |= {"choice": None, "failure": f"{type(exc).__name__}: {exc}", "tool_calls": []}
    rec |= {"truth": gold["answer"], "correct": rec["choice"] == gold["answer"], "seconds": round(time.time() - t, 1)}
    return rec


if __name__ == "__main__":
    asyncio.run(main())
