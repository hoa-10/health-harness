"""Task-difficulty routing with Jev (TypeSafe's decision model on OpenRouter).

Before a task reaches an agent, one Decisions API call classifies it as
easy / medium / hard; the runner then runs at that effort level
(dsh_py/prompts/levels/*.md via health_prompts.LEVELS).

Jev returns probabilities, not prose, so the final tier is chosen by a small
deterministic rule on top of them (see `pick_tier`).
"""

from __future__ import annotations
import asyncio
import functools
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

Tier = Literal["easy", "medium", "hard"]
TIERS: tuple[Tier, ...] = ("easy", "medium", "hard")

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
JEV_MODEL = "~typesafe/jev-latest"

# ponytail: fixed threshold, tune from real misroutes in the session logs.
# Under-tiering (a lookup-style answer to an analysis question) is worse than
# over-tiering (a few extra calls), so escalate whenever this much
# probability sits ABOVE the chosen tier.
ESCALATE_MASS = 0.4   # 0.3 sent one-call correlation questions to hard

QUESTIONS: dict[str, Any] = {
    "tier": {
        "type": "choice",
        "instructions": (
            "How much analysis work does it take to answer this question correctly from the user's "
            "own health data? Judge the work along four points: (1) how many different metrics must be "
            "analysed, (2) whether a metric the question asks about has no records and must be estimated "
            "from others (see data.metrics_asked_but_not_recorded), (3) whether medical knowledge or "
            "published evidence beyond the user's data is needed, (4) whether several results must be "
            "combined into one health judgement. Do not judge by how long or technical the question "
            "sounds or by how many metrics happen to be recorded."
        ),
        "criteria": {
            "easy": (
                "One metric that has records; one standard computation on it (its level, trend, "
                "variation or unusual days, including against its own earlier values) answers the question. "
                "No estimation of unrecorded metrics, no outside knowledge, nothing to combine. "
                "E.g. 'What was my average resting heart rate last month?', "
                "'Has my daily step count gone up or down recently?'"
            ),
            "medium": (
                "Analysis of two or more different metrics (how they relate, which move together), or "
                "estimating a metric that has no records from recorded ones, or placing a metric against "
                "a reference supplied with the data (e.g. a cohort). The answer follows from these "
                "computations; no outside medical knowledge and no combined health judgement. "
                "E.g. 'Do I sleep longer on days I am more active?', "
                "'Is my heart rate high compared with people like me?'"
            ),
            "hard": (
                "Answering needs medical knowledge or published evidence beyond the user's data, or "
                "several results combined into one health judgement: risk or prognosis of a condition, "
                "a diagnosis or phenotype, a recommendation, or a full report. "
                "E.g. 'Given all my data, what is my risk of heart disease?', "
                "'Review my health this month and tell me what to change.'"
            ),
        },
    },
}


@dataclass
class RouteDecision:
    tier: Tier
    jev_tier: Tier | None = None          # Jev's raw pick, before the rule
    probabilities: dict[str, float] = field(default_factory=dict)
    cost: float | None = None
    model: str | None = None
    error: str | None = None
    forced: bool = False


def pick_tier(probabilities: dict[str, float], jev_choice: str | None = None) -> Tier:
    """Lowest tier whose probability mass ABOVE it stays under ESCALATE_MASS,
    but never more than one level above Jev's own choice (a split easy/hard
    vote means 'maybe more than easy', not 'certainly hard')."""
    tier: Tier = "hard"
    for i, t in enumerate(TIERS):
        if sum(probabilities.get(h, 0.0) for h in TIERS[i + 1:]) < ESCALATE_MASS:
            tier = t
            break
    if jev_choice in TIERS:
        tier = TIERS[min(TIERS.index(tier), TIERS.index(jev_choice) + 1)]
    return tier


@functools.lru_cache(maxsize=1)
def _laya_agent(path: str) -> Any:
    import laya   # local decision model (Jev's offline stand-in); only needed when LAYA_MODEL_PATH is set
    return laya.load(path)


_LAYA_LOCK = threading.Lock()   # one predict at a time on the CPU


async def laya_decide(state: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
    """The Decisions-API call answered by the local Laya model. Laya takes the same state and
    questions; `noul` (true/false) questions are asked as a two-way `choice`, and its answers are
    returned in Jev's shape: choice + probabilities, noul as P(true), score as given."""
    asked = {k: ({"type": "choice", "instructions": q["instructions"], "criteria": q["criteria"]}
                 if q.get("type") == "noul" else q) for k, q in questions.items()}

    def run() -> dict[str, Any]:
        with _LAYA_LOCK:
            return _laya_agent(os.environ["LAYA_MODEL_PATH"]).predict(state, asked)

    res = await asyncio.to_thread(run)
    answers: dict[str, Any] = {}
    for key, q in questions.items():
        a = dict(res["answers"][key])
        if q.get("type") in ("choice", "noul"):
            probs = a.get("probabilities") or {}
            if not probs and a.get("choice") is not None:   # only a pick and its confidence
                conf = float(a.get("confidence") if a.get("confidence") is not None else 1.0)
                others = [c for c in q["criteria"] if c != a["choice"]]
                probs = {a["choice"]: conf, **{c: (1 - conf) / len(others) for c in others}}
            probs = {str(k): float(v) for k, v in probs.items()}
            if q.get("type") == "noul":
                a = {"noul": probs.get("true", 0.0)}
            else:
                a = {**a, "probabilities": probs}
        answers[key] = a
    return {"answers": answers, "model": "laya", "usage": {"cost": 0.0}}


async def jev_decide(
    state: dict[str, Any],
    questions: dict[str, Any],
    api_key: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Run the selected decision backend and return the Decisions API shape.

    The sentinel ``api_key='laya'`` explicitly selects local Laya. A real Jev
    key always tries Jev first; Laya is only its configured failure fallback.
    """
    if api_key == "laya":
        return await laya_decide(state, questions)
    owns = client is None
    client = client or httpx.AsyncClient(timeout=timeout)
    try:
        try:
            resp = await client.post(
                DECISIONS_URL,
                json={"model": JEV_MODEL, "state": state, "questions": questions},
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Jev HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        except Exception:
            if os.environ.get("LAYA_MODEL_PATH"):
                return await laya_decide(state, questions)
            raise
    finally:
        if owns:
            await client.aclose()


async def classify_task(
    task: str | dict[str, Any],
    api_key: str,
    *,
    workspace_files: list[str] | None = None,
    client: httpx.AsyncClient | None = None,
    timeout: float = 20.0,
) -> RouteDecision:
    """Ask Jev for the task's tier. `task` is free text or a ready state dict
    (e.g. wearable.routing_state). Never raises: any failure routes to
    'medium', the middle path."""
    try:
        state: dict[str, Any] = dict(task) if isinstance(task, dict) else {"task": task}
        if workspace_files is not None:
            state["files_in_workspace"] = workspace_files
        body = await jev_decide(
            state, QUESTIONS, api_key, client=client, timeout=timeout,
        )
        answer = body["answers"]["tier"]
        probs = {k: float(v) for k, v in answer["probabilities"].items()}
        return RouteDecision(
            tier=pick_tier(probs, answer.get("choice")),
            jev_tier=answer.get("choice"),
            probabilities=probs,
            cost=(body.get("usage") or {}).get("cost"),
            model=body.get("model"),
        )
    except Exception as e:  # noqa: BLE001 - routing must never block the task
        return RouteDecision(tier="medium", error=f"{type(e).__name__}: {e}")


