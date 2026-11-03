"""The lead agent: a tool-free planner. It thinks about the request and writes a DAG plan whose size fits the
request (one task for a narrow request, parallel and dependent tasks for a broad one)."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from dsh_py import prompts as hp
from dsh_py.engine.agent.subagent import run_subagent
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.dag import PlanError, TaskNode, parse_plan
from dsh_py.orchestration.planned import agent_problems

_ASSUMPTIONS = re.compile(r"(?im)^\s*ASSUMPTIONS:\s*(.*)$")


class LeadUnavailable(RuntimeError):
    """The model could not be reached while planning; the run ends with this failure instead of a plan."""


def plan_assumptions(text: str) -> str:
    """The plan's one-line record of the choices the lead made; "none" when it gave none."""
    found = _ASSUMPTIONS.search(text)
    return found.group(1).strip() if found and found.group(1).strip() else "none"


def validate_lead_plan(text: str, max_tasks: int,
                       options: dict[str, str] | None = None) -> list[TaskNode]:
    task_blocks = re.findall(r"(?im)^\s*TASK:\s*", text)
    if task_blocks and len(re.findall(r"(?im)^\s*QUESTION:\s*\S", text)) < len(task_blocks):
        raise PlanError(["every task needs a QUESTION"])
    # every lead task runs in parallel: combining findings is the writer's job, never a dependent task's
    nodes = [replace(n, depends_on=()) for n in parse_plan(text, ha.plannable(), max_tasks=max_tasks)]
    problems = agent_problems(nodes, options=options)
    for node in nodes:
        if not node.question:
            problems.append(f"task {node.id!r}: QUESTION is required")
        if not node.rationale:
            problems.append(f"task {node.id!r}: PURPOSE is required")
    if problems:
        raise PlanError(problems)
    return nodes


def fallback_plan(request: str) -> list[TaskNode]:
    """When the lead cannot produce a valid plan twice, one general computation task still answers: the
    run stays a plan (no agent answers outside the DAG)."""
    question = ("Answer the user's request below from their recorded data, measuring only what the answer "
                "depends on.\n\n" + request.strip())
    return [TaskNode(id="answer", title="answer", instructions=question, depends_on=(),
                     must_report=("the measured finding that answers the request",), agent="code_agent",
                     question=question, rationale="no valid plan was produced; one task answers directly")]


async def write_lead_plan(request: str, llm: Any, feedback: str = "") -> str:
    """One tool-free call: the lead reads the request and its context and replies with the plan."""
    prompt = hp.LEAD.substitute(agents=ha.catalog_text())
    result = await run_subagent(request + feedback, llm,
                                system_prompt=ha.system_prompt(prompt, include_analysis=False))
    if result.stop_reason == "error":
        # the provider failed (after its own retries): not a bad plan, so no rewrite or fallback plan
        raise LeadUnavailable(f"lead stopped: {result.output[:300]}")
    if result.stop_reason != "completed":
        raise PlanError([f"lead stopped: {result.stop_reason}: {result.output[:200]}"])
    return result.output
