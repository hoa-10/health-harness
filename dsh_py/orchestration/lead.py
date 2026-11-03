"""The lead agent: tool-free, one chat per run. It writes a plan of parallel tasks sized to the request, and
after the tasks finish it receives their conclusions in the same chat and decides the answer."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from dsh_py import prompts as hp
from dsh_py.engine.agent import ReactLoopAgent
from dsh_py.engine.agent.subagent import _to_stop_reason, final_assistant_output
from dsh_py.engine.session.log import SessionLog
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


def lead_agent(llm: Any) -> ReactLoopAgent:
    """The lead's one chat for the whole run: it plans here, and after the tasks finish it receives their
    conclusions in the same chat and decides the answer, so it remembers its own plan and assumptions."""
    prompt = hp.LEAD.substitute(agents=ha.catalog_text())
    return ReactLoopAgent(session=SessionLog(), llm=llm,
                          system_prompt=ha.system_prompt(prompt, include_analysis=False))


async def write_lead_plan(lead: ReactLoopAgent, message: str) -> str:
    """One tool-free turn in the lead's chat: the request (or a rejection of its last plan) -> the plan."""
    try:
        lead.followup(message)
        await lead.kick()
    except Exception as e:  # noqa: BLE001
        # the provider failed (after its own retries): not a bad plan, so no rewrite or fallback plan
        raise LeadUnavailable(f"lead stopped: {str(e)[:300]}") from e
    end = next((e.reason.kind for e in reversed(lead.session.events) if e.type == "turn/end"), None)
    output = final_assistant_output(lead.session)
    if _to_stop_reason(end) == "error":
        raise LeadUnavailable(f"lead stopped: {output[:300]}")
    if _to_stop_reason(end) != "completed":
        raise PlanError([f"lead stopped: {_to_stop_reason(end)}: {output[:200]}"])
    return output
