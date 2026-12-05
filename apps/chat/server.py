"""HealthHarness chat demo: questions about one Vague-QA user's daily wearable records, answered by the harness.

    .venv/Scripts/python apps/chat/server.py          # then open http://127.0.0.1:8765

Every question goes through the full HealthHarness run (dsh_py.runner.run_task): the orchestrator reads a
description of the records and the question, plans tasks and delegates them to specialist agents, which measure
with the numbers-only tools, and the
answer is checked before it is returned. The page shows the answer, the metric and period it is based on, a chart
of that metric, and how the answer was made (the plan, the specialists and the tool calls).

Needs DEEPSEEK_API_KEY (environment or the repo's .env); DEEPSEEK_MODEL defaults to deepseek-chat here.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from datetime import date, datetime, time as dtime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ---- environment: the repo .env fills in what the environment does not set
for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines() if (ROOT / ".env").exists() else []:
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
os.environ.setdefault("DEEPSEEK_MODEL", "deepseek-chat")

from dsh_py.llm.providers import deepseek  # noqa: E402
from dsh_py.runner import run_task  # noqa: E402
from dsh_py.wearable import METRICS  # noqa: E402
from dsh_py.orchestration.planned import RunConfig  # noqa: E402

# As in the paper: the orchestrator has no measurement tools, it plans and must delegate; specialists measure.
CONFIG = RunConfig(lead_tools=(), force_plan=True)

# ---- data: one fixed Vague-QA user and reference date
USER, TODAY = 1, "2025-01-31"
DAILY = pd.read_parquet(ROOT / "data" / "wearable_users" / "daily.parquet")
DAILY["date"] = pd.to_datetime(DAILY["date"]).dt.date
ROWS = DAILY[(DAILY.user_id == USER) & (DAILY.date <= date.fromisoformat(TODAY))].sort_values("date")
WORKSPACE = ROOT / "results" / "chat_work"
PROVIDER = deepseek()

OUTPUT_FORMAT = (
    "Answer in natural language, in the language of the question, the way a knowledgeable friend would explain "
    "it: answer the question first, then say what the numbers mean for this person. Use Markdown (bold for key "
    "numbers, a short list when comparing periods) only where it helps, and mention the dates the numbers refer "
    "to. Do not give medical diagnoses.\n"
    "End your reply with these two lines:\n"
    "METRIC: <the metric id your answer is computed from, e.g. steps>\n"
    "DATE_RANGE: <YYYY-MM-DD> to <YYYY-MM-DD>"
)
_METRIC = re.compile(r"(?im)^\s*\**METRIC\**\s*:\s*\**\s*([A-Za-z_]+)\s*\**\s*$")
_RANGE = re.compile(r"(?im)^\s*\**DATE_RANGE\**\s*:\s*(\d{4}-\d{2}-\d{2})\s*(?:to|-|–)\s*(\d{4}-\d{2}-\d{2})")


def task_text(question: str) -> str:
    """The question as harness input: the daily records in the WearableQA row format (the runner serves them
    through the tools, never in the prompt), then the question."""
    lines = []
    for r in ROWS.to_dict("records"):
        pairs = [f"{METRICS[m].display}={r[m]:g}" for m in METRICS if m in r and pd.notna(r[m])]
        if pairs:
            lines.append(f"{r['date']}: " + ", ".join(pairs))
    return "=== SENSOR DATA ===\n" + "\n".join(lines) + f"\n\n=== QUESTION ===\n{question}\n"


def series(metric: str, start: str, end: str) -> list[tuple[str, float]]:
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    rows = ROWS[(ROWS.date >= s) & (ROWS.date <= e)][["date", metric]].dropna()
    return [(str(d), float(v)) for d, v in rows.itertuples(index=False)]


def how(state) -> dict:
    """How the answer was made: the plan and, per agent, its tool calls."""
    agents = []
    for node in state.nodes.values():
        calls = [{"tool": st["call"], "args": st.get("args", "")} for st in node.trace if "call" in st]
        agents.append({"agent": node.agent, "task": (node.question or "")[:400], "calls": calls})
    plan = [{"id": n["id"], "agent": n["agent"]} for n in state.plan.nodes] if state.plan.nodes else []
    return {"mode": state.mode, "plan": plan, "agents": agents, "llm_calls": state.budget.llm_calls}


def ask(question: str) -> dict:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(run_task(task_text(question), provider=PROVIDER, workspace=WORKSPACE,
                               now=datetime.combine(date.fromisoformat(TODAY), dtime(9, 0)), data_window=False, config=CONFIG,
                               output_format=OUTPUT_FORMAT))
    s = res.state
    text = s.answer or (f"(no answer: {s.failure})" if s.failure else "(no answer)")
    out = {"markdown": _RANGE.sub("", _METRIC.sub("", text)).strip(), "how": how(s)}
    m, r = _METRIC.findall(text), _RANGE.findall(text)
    if m and r and m[-1] in METRICS:
        out.update(metric=m[-1], start=r[-1][0], end=r[-1][1], series=series(m[-1], *r[-1]))
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code); self.send_header("Content-Type", kind); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/users":
            return self._send(200, json.dumps({"user": USER, "today": TODAY}).encode(), "application/json")
        return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/ask":
            return self._send(404, b"{}", "application/json")
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            out = ask(str(req["question"]))
            print(f"[ask] {req['question']!r}: mode={out['how']['mode']} plan={out['how']['plan']} "
                  f"llm_calls={out['how']['llm_calls']}", flush=True)
            self._send(200, json.dumps(out, ensure_ascii=False, default=str).encode(), "application/json")
        except Exception as e:  # noqa: BLE001 - shown in the page
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("warning: DEEPSEEK_API_KEY is not set (add it to the environment or to .env)")
    port = int(os.environ.get("CHAT_PORT", "8765"))
    print(f"HealthHarness chat on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
