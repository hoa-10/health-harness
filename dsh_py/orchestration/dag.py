"""Task DAG for the hard path: the planner's plan (labelled text, or JSON), its code-level
validation, and the scheduler that starts each node once its parents finish."""

from __future__ import annotations
import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Collection, TypeVar

MAX_NODES = 4
# What a question-style task concludes with when the planner does not say (it is no longer asked to).
DEFAULT_CONCLUSION = "a conclusion you infer from the neutral measurements, with the 1-3 figures and coverage it rests on"
_ID = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

R = TypeVar("R")


@dataclass(frozen=True)
class TaskNode:
    id: str
    title: str
    instructions: str
    depends_on: tuple[str, ...]
    must_report: tuple[str, ...]  # the task contract: what the node's findings must contain
    agent: str = "code_agent"     # which selectable subagent executes the task
    evidence_query: dict[str, Any] | None = None   # evidence_agent tasks: {signals, outcome, population}
    question: str = ""            # the sub-question the task must answer
    conclude_as: str = ""         # the form its conclusion must take (e.g. "one label: low / middle / good")
    rationale: str = ""           # why this task is necessary (brief, not private chain-of-thought)
    success_check: str = ""       # observable evidence required before its conclusion is trusted

    @property
    def purpose(self) -> str:
        """Public lead-plan name for the existing worker rationale contract."""
        return self.rationale

class PlanError(ValueError):
    """The planner's output is not a usable DAG. `problems` lists every issue found."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems

_LABELS = {"task": "id", "agent": "agent", "title": "title", "depends on": "depends_on",
           "question": "question", "conclude as": "conclude_as",
           "why needed": "rationale", "purpose": "rationale", "success check": "success_check",
           "instructions": "instructions", "must report": "must_report",
           "signals": "signals", "outcome": "outcome", "population": "population"}
_LABEL = re.compile(r"^\s*[*#>-]*\s*\**(" + "|".join(_LABELS) + r")\**\s*:\s*(.*)$", re.I)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")


def _slug(text: str) -> str:
    """A task id: snake_case, at most 32 characters (ids and the dependencies naming them are cut alike)."""
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")[:32].strip("_")


def _text_plan(text: str) -> list[dict[str, Any]] | None:
    """The planner's labelled-text plan -> task dicts (None when the text has no TASK: line).
    One block per `TASK:` line, any number of them; inside a block each field starts with its
    label; MUST REPORT collects the bullet lines under it; other lines continue the last field.
    Free text needs no escaping, so quotes or commas in instructions cannot break the plan."""
    if not re.search(r"^\s*[*#>-]*\s*\**task\**\s*:", text, re.I | re.M):
        return None
    tasks: list[dict[str, Any]] = []
    field = None
    for line in text.splitlines():
        if m := _LABEL.match(line):
            # models often bold labels and values ("**DEPENDS ON:** none"): emphasis marks carry no meaning
            field, value = _LABELS[m.group(1).lower()], m.group(2).strip().strip("*`_ ").strip()
            if field == "id":
                tasks.append({"id": _slug(value), "must_report": []})
            elif not tasks:
                continue
            elif field == "must_report":
                if value:
                    tasks[-1]["must_report"].append(value)
            else:
                tasks[-1][field] = value
        elif tasks and field and line.strip():
            t = tasks[-1]
            if field == "must_report":
                b = _BULLET.match(line)
                if b or not t["must_report"]:
                    t["must_report"].append((b.group(1) if b else line).strip())
                else:
                    t["must_report"][-1] += " " + line.strip()
            elif field != "id":
                t[field] = (t.get(field, "") + " " + line.strip()).strip()
    for t in tasks:
        deps = t.get("depends_on", "")
        none = re.match(r"\s*(none|no|-|n/a)?\s*(\(|$)", deps, re.I)   # "none", "none (no parent)", ""
        t["depends_on"] = [] if none else [_slug(d) for d in re.split(r"[,;]", deps) if _slug(d)]
        if "signals" in t or "outcome" in t:
            t["evidence_query"] = {"signals": [s.strip() for s in re.split(r"[;,]", t.pop("signals", "")) if s.strip()],
                                   "outcome": t.pop("outcome", ""), "population": t.pop("population", "adults")}
    return tasks


def parse_plan(text: str, agents: Collection[str] | None = None, default_agent: str = "code_agent",
               max_tasks: int = MAX_NODES) -> list[TaskNode]:
    raw = _text_plan(text)
    if raw is None:   # a JSON plan is still accepted
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise PlanError(["the reply contains no plan: start each task with a TASK: line"])
        try:
            raw = json.loads(m.group(0))["tasks"]
            if not isinstance(raw, list):
                raise TypeError("'tasks' is not a list")
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise PlanError([f"malformed plan JSON: {e}"]) from e

    problems: list[str] = []
    if not 1 <= len(raw) <= max_tasks:
        problems.append(f"plan must have 1-{max_tasks} tasks, got {len(raw)}")
    nodes: list[TaskNode] = []
    for i, t in enumerate(raw):
        if not isinstance(t, dict):
            problems.append(f"task #{i} is not an object")
            continue
        nid = str(t.get("id", ""))
        question, conclude_as = str(t.get("question") or "").strip(), str(t.get("conclude_as") or "").strip()
        if question and not t.get("must_report"):   # a question-style task: its contract is the conclusion
            t["must_report"] = [f"{question} -> conclude as: {conclude_as or DEFAULT_CONCLUSION}"]
        if question and not str(t.get("instructions") or "").strip():
            t["instructions"] = question
        if not _ID.match(nid):
            problems.append(f"task #{i}: id {nid!r} must be snake_case, starting with a letter")
        must = t.get("must_report") or []
        if not isinstance(must, list) or not must or not all(isinstance(x, str) and x.strip() for x in must):
            problems.append(f"task {nid!r}: must_report must be a non-empty list of strings")
            must = []
        if not str(t.get("instructions", "")).strip():
            problems.append(f"task {nid!r}: instructions are empty")
        agent = str(t.get("agent") or default_agent).strip().strip("*`_ ").strip()   # models may bold the name
        if agents is not None and agent not in agents:
            problems.append(f"task {nid!r}: agent {agent!r} is not in the catalog {sorted(agents)}")
        deps = t.get("depends_on") or []
        if not isinstance(deps, list):
            problems.append(f"task {nid!r}: depends_on must be a list")
            deps = []
        nodes.append(TaskNode(
            id=nid,
            title=str(t.get("title") or question or nid),
            instructions=str(t.get("instructions", "")),
            depends_on=tuple(str(d) for d in deps),
            must_report=tuple(must),
            agent=agent,
            evidence_query=t["evidence_query"] if isinstance(t.get("evidence_query"), dict) else None,
            question=question,
            conclude_as=conclude_as,
            rationale=str(t.get("rationale") or "").strip(),
            success_check=str(t.get("success_check") or "").strip(),
        ))

    ids = [n.id for n in nodes]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        problems.append(f"duplicate task ids: {dupes}")
    for n in nodes:
        if n.id in n.depends_on:
            problems.append(f"task {n.id!r} depends on itself")
        unknown = sorted(set(n.depends_on) - set(ids))
        if unknown:
            problems.append(f"task {n.id!r} depends on unknown tasks {unknown}")
    if not problems:
        remaining = {n.id: set(n.depends_on) for n in nodes}
        while remaining:  # Kahn: a cycle leaves nodes that never become ready
            ready = [i for i, d in remaining.items() if not d]
            if not ready:
                problems.append(f"dependency cycle among {sorted(remaining)}")
                break
            for i in ready:
                del remaining[i]
            for d in remaining.values():
                d.difference_update(ready)
    if problems:
        raise PlanError(problems)
    return nodes


def plan_to_json(nodes: list[TaskNode]) -> list[dict[str, Any]]:
    return [
        {"id": n.id, "title": n.title, "agent": n.agent, "instructions": n.instructions,
         "depends_on": list(n.depends_on), "must_report": list(n.must_report),
         **({"evidence_query": n.evidence_query} if n.evidence_query else {}),
         **({"question": n.question, "conclude_as": n.conclude_as} if n.question else {})}
        | ({"rationale": n.rationale} if n.rationale else {})
        | ({"purpose": n.purpose} if n.purpose else {})
        | ({"success_check": n.success_check} if n.success_check else {})
        for n in nodes
    ]


async def run_dag(
    nodes: list[TaskNode],
    run_node: Callable[[TaskNode, list[R]], Awaitable[R]],
    max_parallel: int = 4,
) -> dict[str, R]:
    """Start each node as soon as all its parents have finished; independent
    nodes run concurrently (at most `max_parallel` at once). `run_node` gets
    the parents' results in `depends_on` order and must not raise for
    ordinary failures (encode them in its result). Requires a validated plan.
    """
    sem = asyncio.Semaphore(max_parallel)
    futures: dict[str, asyncio.Future[R]] = {}

    async def run(node: TaskNode) -> R:
        parents = [await futures[d] for d in node.depends_on]
        async with sem:
            return await run_node(node, parents)

    # Every future exists before any task runs (no await in this loop), and
    # parse_plan rejected cycles, so each `await futures[d]` resolves.
    for n in nodes:
        futures[n.id] = asyncio.ensure_future(run(n))
    try:
        await asyncio.gather(*futures.values())
    except BaseException:
        for f in futures.values():
            f.cancel()
        raise
    return {nid: f.result() for nid, f in futures.items()}
