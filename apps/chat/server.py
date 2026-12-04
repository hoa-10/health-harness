"""HealthHarness chat demo: ask questions about a Vague-QA user's daily wearable records.

    .venv/Scripts/python apps/chat/server.py          # then open http://127.0.0.1:8765

Needs DEEPSEEK_API_KEY (environment or the repo's .env). DEEPSEEK_MODEL defaults to deepseek-chat.
The model reads the data only through one numbers-only tool (query_metric) and returns a structured answer
that names the metric and period it used; the page then draws that metric's daily values.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

# ---- environment: read KEY=VALUE lines of the repo .env without overriding the real environment
for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines() if (ROOT / ".env").exists() else []:
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY", ""), base_url="https://api.deepseek.com")
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

# ---- data: Vague-QA users and their daily records
DAILY = pd.read_parquet(ROOT / "data" / "wearable_users" / "daily.parquet")
DAILY["date"] = pd.to_datetime(DAILY["date"]).dt.date
METRICS = [c for c in DAILY.columns if c not in ("user_id", "date")]
USER, TODAY = 1, "2025-01-31"     # one fixed Vague-QA user and reference date for the demo


def series(user: int, metric: str, start: date, end: date) -> list[tuple[str, float]]:
    rows = DAILY[(DAILY.user_id == user) & (DAILY.date >= start) & (DAILY.date <= end)][["date", metric]].dropna()
    return [(str(d), float(v)) for d, v in rows.itertuples(index=False)]


def query_metric(user: int, metric: str, start_date: str, end_date: str, operation: str = "summary") -> dict:
    """Numbers only: daily values or summary statistics of one metric over an inclusive date range."""
    if metric not in METRICS:
        return {"error": f"unknown metric {metric!r}; use one of {METRICS}"}
    s = series(user, metric, date.fromisoformat(start_date), date.fromisoformat(end_date))
    vals = pd.Series([v for _, v in s], dtype=float)
    out = {"metric": metric, "start": start_date, "end": end_date, "days_recorded": len(s),
           "days_in_range": (date.fromisoformat(end_date) - date.fromisoformat(start_date)).days + 1}
    if operation == "values":
        out["values"] = [{"date": d, "value": v} for d, v in s]
    elif len(vals):
        out.update(mean=round(float(vals.mean()), 2), median=round(float(vals.median()), 2),
                   min=float(vals.min()), max=float(vals.max()))
    return out


TOOL = {"type": "function", "function": {
    "name": "query_metric",
    "description": "Read one metric of the user over an inclusive date range. operation 'summary' returns mean, "
                   "median, min, max and the number of recorded days; 'values' returns the daily values.",
    "parameters": {"type": "object", "required": ["metric", "start_date", "end_date"], "properties": {
        "metric": {"type": "string", "enum": METRICS},
        "start_date": {"type": "string", "description": "YYYY-MM-DD"},
        "end_date": {"type": "string", "description": "YYYY-MM-DD"},
        "operation": {"type": "string", "enum": ["summary", "values"]}}}}}

SYSTEM = """You are a friendly assistant that answers a person's questions about their own wearable records.
Today is {today}. Available metrics: {metrics}. Records run from {first} to {last}.
Resolve vague time expressions ("lately", "this month") to exact dates, read the data with the query_metric tool,
and take every number from a tool result. When useful, compare the asked period with a shorter and a longer one.

Reply the way a knowledgeable friend would talk, in the language of the question: answer the question first,
then explain what the numbers mean for this person, in your own words. There is no fixed template: choose
whatever form suits the question (a few sentences, a short list, a comparison), and vary your wording.
You may use Markdown, for example **bold** for the key numbers or a short list when you compare several
periods, but only where it helps. Mention the dates the numbers refer to. Do not give medical diagnoses.
After the answer, on the very last line, write exactly:
BASED_ON: <metric id> | <start YYYY-MM-DD> | <end YYYY-MM-DD>
naming the metric and period your main answer is computed from."""


def ask(user: int, question: str, today: str) -> dict:
    rec = DAILY[DAILY.user_id == user]
    msgs = [{"role": "system", "content": SYSTEM.format(today=today, metrics=", ".join(METRICS),
                                                        first=rec.date.min(), last=rec.date.max())},
            {"role": "user", "content": question}]
    for _ in range(8):                                   # tool loop
        r = client.chat.completions.create(model=MODEL, messages=msgs, tools=[TOOL], temperature=0.7)
        m = r.choices[0].message
        if not m.tool_calls:
            text = (m.content or "").strip()
            out = {"markdown": text}
            hit = re.search(r"BASED_ON:\s*([\w_]+)\s*\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*(\d{4}-\d{2}-\d{2})\s*$", text)
            if hit:
                out["markdown"] = text[:hit.start()].rstrip()
                metric, start, end = hit.groups()
                if metric in METRICS:
                    out.update(metric=metric, start=start, end=end,
                               series=series(user, metric, date.fromisoformat(start), date.fromisoformat(end)))
            return out
        msgs.append(m.model_dump(exclude_none=True))
        for c in m.tool_calls:
            args = json.loads(c.function.arguments or "{}")
            res = query_metric(user, **args) if c.function.name == "query_metric" else {"error": "unknown tool"}
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(res, default=str)})
    return {"markdown": "The assistant did not finish within its step limit."}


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
            out = ask(USER, str(req["question"]), TODAY)
            self._send(200, json.dumps(out, ensure_ascii=False).encode(), "application/json")
        except Exception as e:  # noqa: BLE001 - shown in the page
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("warning: DEEPSEEK_API_KEY is not set (add it to the environment or to .env)")
    port = int(os.environ.get("CHAT_PORT", "8765"))
    print(f"HealthHarness chat on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
