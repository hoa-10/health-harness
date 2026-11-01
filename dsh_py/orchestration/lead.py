"""Protocol for the lead agent's first response."""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import replace
from typing import Any, Literal

from dsh_py import prompts as hp
from dsh_py.engine.agent.subagent import SubagentResult, run_subagent
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.dag import PlanError, TaskNode, parse_plan
from dsh_py.orchestration.planned import agent_problems


@dataclass(frozen=True)
class LeadReply:
    mode: Literal["SELF", "PLAN"]
    reason: str
    assumptions: str
    warning: str = ""


_MODE = re.compile(r"^MODE:\s*(SELF|PLAN)\s*-\s*(.+)$", re.I)
_ASSUMPTIONS = re.compile(r"^ASSUMPTIONS:\s*(.*)$", re.I)


def parse_lead_reply(text: str) -> LeadReply:
    """Only the first two lines control the run; malformed output safely means SELF."""
    lines = text.strip().splitlines()
    mode = _MODE.fullmatch(lines[0].strip()) if lines else None
    assumptions = _ASSUMPTIONS.fullmatch(lines[1].strip()) if len(lines) > 1 else None
    if mode is None:
        return LeadReply("SELF", "mode line missing or malformed", assumptions.group(1) if assumptions else "none",
                         "missing or invalid MODE; defaulted to SELF")
    return LeadReply(mode.group(1).upper(), mode.group(2).strip(),
                     assumptions.group(1).strip() if assumptions else "none",
                     "" if assumptions else "missing ASSUMPTIONS line")


def strip_lead_protocol(text: str) -> str:
    """Keep mode metadata in state, not in the user-facing answer."""
    lines = text.splitlines()
    if lines and _MODE.fullmatch(lines[0].strip()):
        lines = lines[1:]
        if lines and _ASSUMPTIONS.fullmatch(lines[0].strip()):
            lines = lines[1:]
    return "\n".join(lines).strip()


def validate_lead_plan(text: str, max_tasks: int, literature_search: bool,
                       options: dict[str, str] | None = None) -> list[TaskNode]:
    task_blocks = re.findall(r"(?im)^\s*TASK:\s*", text)
    if task_blocks and len(re.findall(r"(?im)^\s*QUESTION:\s*\S", text)) < len(task_blocks):
        raise PlanError(["every task needs a QUESTION"])
    nodes = parse_plan(text, ha.plannable(literature_search), max_tasks=max_tasks)
    problems = agent_problems(nodes, options=options)
    for node in nodes:
        if not node.question:
            problems.append(f"task {node.id!r}: QUESTION is required")
        if not node.rationale:
            problems.append(f"task {node.id!r}: PURPOSE is required")
    if problems:
        raise PlanError(problems)
    return nodes


async def run_lead_agent(request: str, llm: Any, make_registry: ha.MakeRegistry,
                         literature_search: bool, session: Any, *, force_self: bool = False,
                         output_format: str = "", multiple_choice: bool = False) -> tuple[SubagentResult, LeadReply]:
    """One model call chooses mode; SELF retains the same tool-using ReAct turn."""
    first: list[LeadReply] = []

    async def observe(messages: Any, tools: Any, signal: Any) -> Any:
        response = await llm(messages, tools, signal)
        if not first:
            text = "\n".join(block.get("text", "") for block in response.message.get("content", [])
                             if isinstance(block, dict) and block.get("type") == "text")
            parsed = parse_lead_reply(text)
            first.append(parsed)
            if parsed.mode == "PLAN" and not force_self:
                # A PLAN reply is a terminal handoff. Ignore any accidental tool calls in that same reply.
                response.message = {**response.message, "content": [block for block in response.message.get("content", [])
                                   if not isinstance(block, dict) or block.get("type") != "tool-call"]}
        return response

    for attr in ("context_window", "max_output_tokens"):
        if hasattr(llm, attr):
            setattr(observe, attr, getattr(llm, attr))
    prompt = hp.LEAD.substitute(agents=ha.catalog_text(literature_search))
    instructions = ("\n\nFor this retry, use MODE: SELF and answer with your tools. Do not create tasks."
                    if force_self else "")
    spec = ha.SUBAGENTS.get(ha.GENERAL)
    result = await run_subagent(
        request + instructions, observe,
        registry=make_registry(spec.tools, "lead", spec.metrics),
        system_prompt=ha.system_prompt(None, prompt, hp.DIRECT_MULTIPLE_CHOICE if multiple_choice else "",
                                       output_format, include_analysis=False),
        loop_budget=replace(ha.LEAD_BUDGET, max_context_tokens=getattr(llm, "context_window", None)),
        session=session,
    )
    return result, (first[0] if first else LeadReply("SELF", "no response", "none", "lead returned no mode"))
