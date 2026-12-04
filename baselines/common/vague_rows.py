"""Vague-QA items for the agent baselines (PHIA, PHA, Codex SDK, Antigravity SDK), with the same input the harness
gets in scripts/run_vague_qa.py: the user's daily records up to `today`, today's date, the question, the options and
the METRIC / DATE_RANGE / Answer output lines. Records are written in run_vague_qa's format, so
eval/vague_qa/score.py scores every system the same way."""

from __future__ import annotations

import json
import sys
from datetime import date
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dsh_py.wearable import METRICS  # noqa: E402
from scripts.run_vague_qa import ITEMS, OUTPUT_FORMAT, declared, load_daily, task_text  # noqa: E402,F401


def items(limit: int = 0) -> list[dict]:
    """Every item, or the first `limit` with question types interleaved (as run_vague_qa's VAGUE_LIMIT)."""
    rows = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    if limit:
        by_type: dict[str, list[dict]] = {}
        for r in rows:
            by_type.setdefault(r["type"], []).append(r)
        rows = [r for group in zip_longest(*by_type.values()) for r in group if r][:limit]
    return rows


def question(item: dict) -> str:
    """Today's date, question, options and the required output lines (no gold field)."""
    today = date.fromisoformat(item["today"])
    options = "\n".join(f"{k}. {v}" for k, v in item["options"].items())
    return (f"Today is {today} ({today:%A}).\n\n=== QUESTION ===\n{item['question']}\n\n"
            f"=== OPTIONS ===\n{options}\n\n{OUTPUT_FORMAT}")


def daily_records(item: dict, daily: dict) -> list[dict]:
    """The user's daily rows up to today, keyed by metric id (WearableQA's `data["daily"]` layout)."""
    today = date.fromisoformat(item["today"])
    return [{"date": str(r["date"]), **{m: r[m] for m in METRICS if r.get(m) is not None}}
            for r in daily[item["user_id"]] if r["date"] <= today]


def as_rows(limit: int = 0) -> list[dict]:
    """Items as rows of the PHIA / PHA adapters' WearableQA path (`question` + JSON `data`)."""
    daily = load_daily()
    return [{**i, "question": question(i), "data": json.dumps({"daily": daily_records(i, daily)})}
            for i in items(limit)]


def record(item: dict, choice: str | None, text: str, failure: str | None, seconds: float, **extra) -> dict:
    """One result line in run_vague_qa's format."""
    return {"id": item["id"], "user_id": item["user_id"], "today": item["today"], "type": item["type"],
            "choice": choice, "answer_text": text, "failure": failure, "tool_calls": [], **declared(text),
            **extra, "truth": item["answer"], "correct": choice == item["answer"], "seconds": round(seconds, 1)}


if __name__ == "__main__":   # self-check: no gold in the input, rows parse
    r = as_rows(3)[0]
    assert r["answer"] not in ("", None) and "gold" not in r["question"] and "question_en" not in r["question"]
    assert json.loads(r["data"])["daily"][-1]["date"] <= r["today"]
    print(r["question"][:400], "\n", len(json.loads(r["data"])["daily"]), "days")
