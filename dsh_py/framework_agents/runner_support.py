"""Input sanitization, prompts, and output parsing for framework runners."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any


PUBLIC_FIELDS = ("id", "user_id", "today", "question", "question_en", "options")


def load_question(path: str | Path, question_id: str) -> dict[str, Any]:
    """Load one JSONL benchmark item while hiding all gold fields from the agent."""
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            if item.get("id") == question_id:
                return {field: item.get(field, "" if field == "question_en" else None) for field in PUBLIC_FIELDS}
    raise ValueError(f"question id not found: {question_id}")


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    """Load every benchmark item while removing gold-only fields."""
    with Path(path).open(encoding="utf-8") as handle:
        return [
            {field: item.get(field, "" if field == "question_en" else None) for field in PUBLIC_FIELDS}
            for line in handle if line.strip() for item in [json.loads(line)]
        ]


def build_agent_prompt(item: dict[str, Any], data_file: str) -> str:
    """Build the invariant benchmark prompt without gold query or answer leakage."""
    public = {
        field: item.get(field)
        for field in ("today", "question", "question_en", "options")
        if item.get(field) not in (None, "")
    }
    return f"""Solve this wearable-data multiple-choice question. Be brief and do not guess.

1. Call inspect_parquet(file_path, user_id) once.
2. Infer the metric and inclusive date range from the question and today.
3. Call summarize_metric only for the calculation needed to choose an option.

Use only this file and user_id; never use dates after today. Ignore missing values, but keep zeros.
No shell, web, prior memory, code blocks, reasoning, tables, or extra prose.

Return only these three lines:
ANSWER: A
METRIC: steps
DATE_RANGE: 2024-01-01 to 2024-01-31

For multiple periods, separate inclusive ranges with semicolons. Use the file's metric name.
Do not explain your answer.

Data file: {data_file}
Use user_id={item.get("user_id")} in every tool call.
Input: {json.dumps(public, ensure_ascii=False, separators=(",", ":"))}
"""


def parse_agent_output(text: str, valid_options: set[str]) -> dict[str, Any]:
    """Parse and validate the agent's answer, metric, and inclusive date ranges."""
    matches = re.findall(r"(?im)^\s*ANSWER\s*:\s*([A-Z0-9_-]+)\s*$", text)
    if not matches:
        raise ValueError("agent output did not contain an 'ANSWER: <label>' line")
    answer = matches[-1].upper()
    allowed = {str(option).upper() for option in valid_options}
    if answer not in allowed:
        raise ValueError(f"answer {answer!r} is not one of {sorted(allowed)}")

    metric_matches = re.findall(r"(?im)^\s*METRIC\s*:\s*(\S(?:.*\S)?)\s*$", text)
    if not metric_matches:
        raise ValueError("agent output did not contain a 'METRIC: <name>' line")
    metric = metric_matches[-1].strip()

    range_matches = re.findall(r"(?im)^\s*DATE_RANGE\s*:\s*(\S(?:.*\S)?)\s*$", text)
    if not range_matches:
        raise ValueError("agent output did not contain a 'DATE_RANGE: <start> to <end>' line")
    date_ranges: list[list[str]] = []
    for part in range_matches[-1].split(";"):
        match = re.fullmatch(r"\s*(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})\s*", part, re.I)
        if not match:
            raise ValueError("DATE_RANGE must use 'YYYY-MM-DD to YYYY-MM-DD'")
        start, end = match.groups()
        try:
            start_date, end_date = date.fromisoformat(start), date.fromisoformat(end)
        except ValueError as exc:
            raise ValueError("DATE_RANGE contains an invalid calendar date") from exc
        if start_date > end_date:
            raise ValueError(f"DATE_RANGE starts after it ends: {start} to {end}")
        date_ranges.append([start, end])

    return {"answer": answer, "metric": metric, "date_ranges": date_ranges}


def parse_answer(text: str, valid_options: set[str]) -> str:
    """Backward-compatible answer-only view of the structured agent output."""
    return parse_agent_output(text, valid_options)["answer"]
