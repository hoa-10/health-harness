"""Run the harness on the Vague-QA set: each question gets only its user's daily records up to `today`.

    uv run --no-project --python 3.13 --with pydantic --with httpx --with pyarrow python scripts/run_vague_qa.py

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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsh_py.runner import provider_by_name, run_task  # noqa: E402
from dsh_py.wearable import METRICS  # noqa: E402
from eval.vague_qa.score import main as score_main  # noqa: E402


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
PROVIDER = os.environ.get("HARNESS_PROVIDER", "local")  # local (llama-server) or itera
TIER: str | None = None               # None = routed per question; or force "easy" / "medium" / "hard"
USE_JEV = True                        # True: Jev, falling back to Laya; False: force Laya (never executor routing)
BENCHMARK_PROTOCOL = "harmness_neutral_tools_v2"
OUT = ROOT / "eval" / "vague_qa" / "results_neutral_tools.jsonl"
WORKSPACE = ROOT / "work_runs"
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


def tool_calls(session) -> list[dict]:
    calls = []
    for e in session.events:
        if e.type == "tool/call":
            try:
                args = json.loads(e.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": e.arguments}
            calls.append({"name": e.name, "args": args})
    return calls


def configured_provider():
    """Resolve after load_env(), so HARNESS_PROVIDER in .env takes effect."""
    return provider_by_name(os.environ.get("HARNESS_PROVIDER", PROVIDER))


async def main() -> None:
    load_env()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)   # progress shows up at once in a nohup log
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    items = [i for i in items if not USERS or i["user_id"] in USERS]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()} if OUT.exists() else set()
    items = [i for i in items if i["id"] not in done]
    print(f"{len(items)} questions to run ({len(done)} already in {OUT})")
    daily = load_daily()
    provider = configured_provider()
    WORKSPACE.mkdir(parents=True, exist_ok=True)

    correct = 0
    for k, gold in enumerate(items, 1):
        item = {f: gold[f] for f in PUBLIC}
        today = date.fromisoformat(item["today"])
        t = time.time()
        rec = {
            "id": item["id"],
            "user_id": item["user_id"],
            "today": item["today"],
            "type": gold["type"],
            "protocol": BENCHMARK_PROTOCOL,
        }
        try:
            res = await run_task(task_text(item, daily[item["user_id"]]), provider=provider, tier=TIER,
                                 workspace=WORKSPACE, use_jev=USE_JEV,
                                 now=datetime.combine(today, dtime(9, 0)), data_window=False,
                                 output_format=OUTPUT_FORMAT)
            s = res.state
            rec |= {"choice": s.choice, "tier": res.tier, "answer_text": s.answer, "failure": s.failure,
                    "llm_calls": s.budget.llm_calls, "tool_calls": tool_calls(res.session),
                    "plan": [(n["id"], n["agent"]) for n in s.plan.nodes] if s.plan.nodes else None,
                    **declared(s.answer)}
        except Exception as exc:   # one broken run must not stop the batch
            rec |= {"choice": None, "failure": f"{type(exc).__name__}: {exc}", "tool_calls": []}
        rec |= {"truth": gold["answer"], "correct": rec["choice"] == gold["answer"], "seconds": round(time.time() - t, 1)}
        correct += rec["correct"]
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(f"[{k}/{len(items)}] {rec['id']} {rec['type']:7} choice={rec['choice']} truth={rec['truth']} "
              f"{'OK' if rec['correct'] else 'WRONG'} {rec['seconds']:.0f}s tools={[c['name'] for c in rec['tool_calls']]}"
              + (f" | {rec['failure']}" if rec.get("failure") else ""))
    print(f"\n{correct}/{len(items)} correct this run\n")
    if OUT.exists():
        sys.argv = [sys.argv[0], str(OUT)]
        score_main()   # prints the score and writes <OUT>_score.txt


if __name__ == "__main__":
    asyncio.run(main())
