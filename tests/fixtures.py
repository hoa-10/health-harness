"""Synthetic WearableQA-style input for tests (row format, deterministic)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Callable

END = date(2025, 7, 20)


def daily(days: int, fn: Callable[[int], float | None]) -> dict[date, float]:
    """{day: value} for the last `days` days ending at END; fn(i) gets 0 for the oldest day."""
    start = END - timedelta(days=days - 1)
    return {start + timedelta(days=i): v for i in range(days) if (v := fn(i)) is not None}


def make_input(
    series: dict[str, dict[date, float]],
    question: str = "Based on this user's most recent 28-day wearable record, what is their mean resting heart rate (RHR) over that window?",
    options: dict[str, str] | None = None,
    blood: str | None = "hgba1c: 5.40, glu: 92.0, ins: 6.0, hdl: 60.0, ldl: 110.0, tg: 100.0, chol: 190.0, hscrp: 1.0",
    cohort: bool = True,
    profile: str = "Age: 45, Sex: m, BMI: 24.0, Ethnicity: white",
) -> str:
    """`series` maps SENSOR DATA display names ('RHR', 'Steps', ...) to {day: value}."""
    days = sorted({d for s in series.values() for d in s})
    lines = []
    for d in days:
        pairs = [f"{name}={s[d]}" for name, s in sorted(series.items()) if d in s]
        lines.append(f"  {d}: " + ", ".join(pairs))
    parts = ["You are given a user's data and a multiple-choice question.", "", "=== USER PROFILE ===", f"  {profile}", "",
             "=== SENSOR DATA (row: one line per day) ===", *lines, ""]
    if blood:
        parts += ["=== BLOOD BIOMARKER PANEL ===", f" {blood}", ""]
    if cohort:
        parts += ["=== COHORT REFERENCE (population percentiles) ===",
                  "  rhr: p10=49.0, p25=54.0, p50=60.0, p75=66.0, p90=71.0, _min=37.0, _max=93.0",
                  "  steps: p10=4900.0, p25=6300.0, p50=8100.0, p75=10200.0, p90=12800.0, _min=1650.0, _max=26400.0", ""]
    parts += ["=== QUESTION ===", question, "", "=== OPTIONS ==="]
    parts += [f"{k}. {v}" for k, v in (options or {"A": "60 bpm", "B": "70 bpm", "C": "this cannot be determined"}).items()]
    return "\n".join(parts) + "\n"


TEST_MODELS = {"easy": "easy-model", "medium": "medium-model", "hard": "hard-model", "node": "node-model"}


def fake_provider():
    """An OpenAI-compatible provider for tests whose HTTP calls are faked: one model id per role."""
    from dsh_py.llm.providers import LlmProvider
    return LlmProvider(name="test", base_url="http://test/v1", api_key="k", models=dict(TEST_MODELS))


# --- scripted model replies -------------------------------------------------------------------------------

def reply(text: str):
    """A model reply with text only (ends the agent's turn)."""
    from dsh_py.engine.agent.loop import LlmResponse
    return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": text}]})


def call(name: str, args: dict, call_id: str = "c1"):
    """A model reply that calls one tool."""
    import json
    from dsh_py.engine.agent.loop import LlmResponse
    return LlmResponse(message={"role": "assistant", "content": [
        {"type": "tool-call", "id": call_id, "name": name, "arguments": json.dumps(args)}]})


def delegate(*tasks: dict, call_id: str = "d1"):
    """The lead's `delegate` call; each task needs id, agent, question (purpose defaults)."""
    return call("delegate", {"tasks": [{"purpose": "it answers the request", **t} for t in tasks]}, call_id)


PASS = '{"status": "pass", "issues": []}'


def role_of(system: str) -> str:
    """Which agent a request comes from, by its system prompt."""
    if "You are the lead agent" in system:
        return "lead"
    if "You review a proposed answer" in system:
        return "review"
    if "You turn finished analysis into a multiple-choice answer" in system:
        return "answer"
    return "node"


def tool_results(messages: list[dict]) -> list[str]:
    """The text of every tool result in a request's messages."""
    out = []
    for m in messages:
        if m.get("role") == "tool":
            content = m.get("content")
            out.append(content if isinstance(content, str) else
                       "\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict)))
    return out
