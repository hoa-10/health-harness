"""The lead agent: one agent loop per run that surveys the data with its own tools, answers when the results
settle the request, and delegates to specialist agents (its `delegate` tool) when they do not.

    request -> lead loop: analyze_metric / analyze_relationship / query_metric / deviation_runs / run_python,
                          delegate(tasks) -> parallel workers (planned.run_tasks) -> conclusions as the result
            -> final reply -> check (code: answer line, figures traceable to tool results, safety; <=2 fixes)
            -> review (an independent model call; on "revise" the lead re-checks with its tools, <=1 round)
            -> state.answer
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import replace
from typing import Any

from pydantic import BaseModel, Field

from dsh_py import prompts as hp
from dsh_py.engine.agent import LoopBudget, ReactLoopAgent
from dsh_py.engine.agent.loop import LlmCallable
from dsh_py.engine.agent.subagent import _to_stop_reason, final_assistant_output, run_subagent
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.tools import ToolRegistry
from dsh_py.engine.tools.schema import ToolDefinition, define_tool
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.planned import (RunConfig, TaskNode, agent_problems, conclusion_block,
                                          deterministic_output_problems, run_tasks, unsupported_numbers)
from dsh_py.live import LIVE_TOOLS, is_live
from dsh_py.sensor import SENSOR_LEAD_TOOLS, is_sensor
from dsh_py.state import NodeState, RunState
from dsh_py.wearable.data import mentioned_metrics

# The orchestrator has no measurement tools: it reads the request and a description of the records, plans the
# tasks and delegates them; the specialists measure. LEAD_MEASURE_TOOLS is only for the single-agent ablation, in
# which the lead measures itself (two one-call surveys, a date-range reader, days away from a usual level, Python).
LEAD_TOOLS: tuple[str, ...] = ()
LEAD_MEASURE_TOOLS = ("analyze_metric", "analyze_relationship", "query_metric", "deviation_runs", "run_python")
LEAD_BUDGET = LoopBudget(max_steps=12, max_tool_calls=12, max_tool_errors=4, max_no_progress_steps=3,
                         block_repeated_tool_calls=False)
REVIEW_EVIDENCE_CHARS = 24000   # the latest evidence the reviewer sees
_ANSWER = re.compile(r"Answer:\s*\**\s*\(?([A-J])\b")
_TASK_ID = re.compile(r"[^a-z0-9]+")


class LeadUnavailable(RuntimeError):
    """The model could not be reached; the run ends with this failure."""


class DelegateTask(BaseModel):
    id: str = Field(description="Short snake_case name of the task.")
    agent: str = Field(description="The agent whose area covers the task's data.")
    question: str = Field(description="The finding to obtain: data, exact dates, comparison, the request's own "
                                      "definitions word for word.")
    purpose: str = Field(description="What the finding will decide in your answer.")
    findings: list[str] = Field(default_factory=list, description="Tags of your earlier results it builds on, "
                                                                  "e.g. [\"F1\"].")


class DelegateArgs(BaseModel):
    tasks: list[DelegateTask] = Field(min_length=1, description="Every task you need; they run in parallel.")


def answer_choice(text: str, options: dict[str, str]) -> str | None:
    """The last `Answer: X` letter of a reply, when it names one of the options."""
    found = _ANSWER.findall(text)
    return found[-1] if found and found[-1] in options else None


def parse_review(reply: str) -> dict[str, Any]:
    """The reviewer's JSON verdict -> {status: pass|revise, issues}. A revise without issues is a pass."""
    obj = ha.last_json_object(reply, "status")
    status, issues = obj.get("status"), obj.get("issues") or []
    if status not in {"pass", "revise"}:
        raise ValueError("review status must be pass or revise")
    if not isinstance(issues, list) or not all(isinstance(x, str) for x in issues):
        raise ValueError("review issues must be a list of strings")
    issues = [x.strip() for x in issues if x.strip()][:3]
    return {"status": status if issues else "pass", "issues": issues if status == "revise" else []}


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(str(b.get("text", "")) for b in content or [] if isinstance(b, dict))


def evidence_of(session: SessionLog, limit: int = REVIEW_EVIDENCE_CHARS) -> str:
    """The lead's tool calls with their results, newest kept when they exceed `limit` characters."""
    calls = {e.call_id: (e.name, e.arguments) for e in session.events if e.type == "tool/call"}
    blocks = []
    for e in session.events:
        if e.type == "tool/result" and not e.message.get("is_error"):
            name, args = calls.get(e.message.get("tool_call_id"), ("tool", ""))
            blocks.append(f"{name} {args}\n{_text(e.message.get('content'))}")
    text = ""
    for block in reversed(blocks):
        if len(text) + len(block) > limit:
            break
        text = block + ("\n\n" + text if text else "")
    return text or "(no tool results)"


class Lead:
    """One run's lead agent and the state it shares with its delegated tasks."""

    def __init__(self, state: RunState, *, session: SessionLog, lead_llm: LlmCallable, node_llm: LlmCallable,
                 verifier_llm: LlmCallable, make_registry: ha.MakeRegistry, config: RunConfig) -> None:
        self.state, self.session, self.cfg = state, session, config
        self.node_llm, self.verifier_llm, self.make_registry = node_llm, verifier_llm, make_registry
        self.options: dict[str, str] = getattr(state.input.data, "options", None) or {}
        self.delegations = 0
        self._lock = threading.Lock()
        # minute-level label records get their own tools and workers; everything else is the wearable setup
        self.kind = "sensor" if is_sensor(state.input.data) else "live" if is_live(state.input.data) else "wearable"
        lead_tools = LEAD_TOOLS if config.lead_tools is None else config.lead_tools
        if self.kind == "sensor" and lead_tools:   # a measuring lead on label records uses the label tools
            lead_tools = SENSOR_LEAD_TOOLS
        if self.kind == "live" and lead_tools:
            lead_tools = LIVE_TOOLS
        registry = ToolRegistry()
        base = make_registry(lead_tools, "lead", None)
        for name in lead_tools:
            if (definition := base.get(name)) is not None:
                registry.register(self._tagged(definition))
        if config.delegation_enabled:
            registry.register(self._tagged(define_tool(
                "delegate", hp.DELEGATE.substitute(agents=ha.catalog_text(self.kind)), DelegateArgs, self._delegate,
                execution_kind="async")))
        sections = [hp.ANSWER if self.options else "", state.input.output_format]
        self.agent = ReactLoopAgent(
            session=SessionLog(), registry=registry, llm=lead_llm,
            system_prompt=ha.system_prompt(hp.lead_prompt(bool(lead_tools), config.delegation_enabled,
                                                          config.force_plan), *sections),
            loop_budget=replace(LEAD_BUDGET, max_context_tokens=getattr(lead_llm, "context_window", None)),
            check_final=self.check, max_final_checks=2)

    def trace(self, stage: str, **data: Any) -> None:
        self.session.append("pipeline/step", {"stage": stage, "data": json.loads(json.dumps(data, default=str))})

    # --- tools ---------------------------------------------------------------

    def _tag(self, text: str) -> str:
        with self._lock:   # read-only tools of one step run in parallel threads
            tag = f"F{len(self.state.findings) + 1}"
            self.state.findings[tag] = text
        return f"[{tag}] {text}"

    def _tagged(self, definition: ToolDefinition) -> ToolDefinition:
        """The same tool, its results recorded in state.findings and tagged [F<n>] for the lead to refer to."""
        execute = definition.execute
        if definition.execution_kind == "thread":
            def tagged_sync(args: Any, ctx: Any) -> str:
                return self._tag(str(execute(args, ctx)))
            return replace(definition, execute=tagged_sync)

        async def tagged_async(args: Any, ctx: Any) -> str:
            value = execute(args, ctx)
            if hasattr(value, "__await__"):
                value = await value
            return self._tag(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str))
        return replace(definition, execute=tagged_async)

    def _nodes(self, args: DelegateArgs) -> tuple[list[TaskNode], dict[str, str]]:
        """The delegation's tasks, validated; raises ValueError naming every problem (the lead fixes and retries)."""
        problems: list[str] = []
        if len(args.tasks) > self.cfg.max_tasks:
            problems.append(f"at most {self.cfg.max_tasks} tasks per delegation, got {len(args.tasks)}")
        nodes, findings = [], {}
        plannable = ha.plannable(self.kind)
        for index, task in enumerate(args.tasks, 1):
            base = _TASK_ID.sub("_", task.id.lower()).strip("_")[:24] or f"task{index}"
            node_id = f"d{self.delegations + 1}_{base}"
            while node_id in self.state.nodes or any(n.id == node_id for n in nodes):
                node_id += "_"
            if task.agent not in plannable:
                problems.append(f"task {task.id!r}: agent {task.agent!r} is not one of {plannable}")
            if not task.question.strip():
                problems.append(f"task {task.id!r}: question is empty")
            unknown = [tag for tag in task.findings if tag.strip("[] ") not in self.state.findings]
            if unknown:
                problems.append(f"task {task.id!r}: unknown findings {unknown}; known: {list(self.state.findings)}")
            nodes.append(TaskNode(node_id, task.agent, task.question.strip(), task.purpose.strip()))
            given = [f"[{t}] {self.state.findings[t][:2000]}" for t in (x.strip("[] ") for x in task.findings)
                     if t in self.state.findings]
            if given:
                findings[node_id] = "\n".join(given)
        bundle = self.state.input.data
        unrecorded = frozenset(m for m in mentioned_metrics(bundle.question) if not bundle.window_values(m)) \
            if bundle is not None and self.kind == "wearable" else frozenset()
        problems += agent_problems([n for n in nodes if n.agent in plannable], unrecorded)
        if problems:
            raise ValueError("delegation rejected: " + "; ".join(problems))
        return nodes, findings

    async def _delegate(self, args: DelegateArgs, ctx: Any) -> str:
        if self.delegations >= self.cfg.max_delegations:
            raise ValueError(f"delegation limit reached ({self.cfg.max_delegations}); answer from the results "
                             "you have, or measure the rest with your own tools")
        nodes, findings = self._nodes(args)
        self.delegations += 1
        done = await run_tasks(self.state, nodes, session=self.session, node_llm=self.node_llm,
                               make_registry=self.make_registry, config=self.cfg, findings=findings)
        return "What each task concluded:\n\n" + "\n\n".join(conclusion_block(ns) for ns in done)

    # --- the final reply -----------------------------------------------------

    def check(self, answer: str) -> list[str]:
        """Code-level check of a final reply; its problems go back to the lead (see ReactLoopAgent.check_final)."""
        if not answer.strip():
            return ["your reply is empty: give the answer"]
        problems = []
        if self.options and answer_choice(answer, self.options) is None:
            problems.append(f"end with a final line `Answer: <letter>` naming one of the options "
                            f"({', '.join(self.options)})")
        if self.cfg.force_plan and self.delegations == 0:
            problems.append("this run requires the analysis to be delegated: call `delegate` before answering")
        if self.cfg.output_policy:
            allowed = "\n".join((*self.state.findings.values(), self.state.input.model_input,
                                 json.dumps(self.options, ensure_ascii=False)))
            if bad := unsupported_numbers(answer, allowed):
                problems.append(f"these numbers appear in no tool result or input: {', '.join(bad)}; use only "
                                "figures your tools returned")
            problems += deterministic_output_problems(answer)
        if problems:
            self.trace("answer/checked", problems=problems)
        return problems

    async def _turn(self, message: str) -> str:
        try:
            self.agent.followup(message)
            await self.agent.kick()
        except Exception as error:  # noqa: BLE001 - the provider failed after its own retries
            raise LeadUnavailable(f"lead stopped: {type(error).__name__}: {str(error)[:300]}") from error
        end = next((e.reason.kind for e in reversed(self.agent.session.events) if e.type == "turn/end"), None)
        output = final_assistant_output(self.agent.session)
        if _to_stop_reason(end) == "error":
            raise LeadUnavailable(f"lead stopped: {output[:300]}")
        return output

    async def review(self, answer: str) -> dict[str, Any] | None:
        """An independent model call reads the request, the lead's evidence and its answer."""
        request = f"{self.state.input.model_input}\n\n{self.state.input.clock}"
        user = (f"Request:\n{request}\n\nEvidence the answering agent gathered:\n{evidence_of(self.agent.session)}"
                f"\n\nProposed answer:\n{answer}")
        result = await run_subagent(user, self.verifier_llm,
                                    system_prompt=ha.system_prompt(hp.VERIFY, include_analysis=False))
        try:
            if result.stop_reason != "completed":
                raise ValueError(f"reviewer stopped: {result.stop_reason}")
            verdict = parse_review(result.output)
        except ValueError as error:
            self.trace("answer/reviewed", status="invalid", error=str(error))
            return None
        verdict["round"] = len(self.state.verifications) + 1
        self.state.verifications.append(verdict)
        self.trace("answer/reviewed", **verdict)
        return verdict

    async def run(self) -> None:
        state = self.state
        message = f"{state.input.model_input}\n\n{state.input.clock}"
        if self.cfg.force_plan:
            message += "\n\nThis run requires you to delegate the analysis (the `delegate` tool) before answering."
        answer = await self._turn(message)
        if answer.strip() and self.cfg.verification_enabled:
            verdict = await self.review(answer)
            if verdict and verdict["status"] == "revise":
                revised = await self._turn(hp.REVIEWED.substitute(
                    issues="\n".join(f"- {issue}" for issue in verdict["issues"])))
                answer = revised if revised.strip() else answer
        state.answer = answer
        state.mode = "PLAN" if self.delegations else "DIRECT"
        state.mode_reason = f"{self.delegations} delegation(s), {len(state.plan.nodes)} task(s)"
        events = self.agent.session.events
        lead = NodeState("lead", "lead", state.input.data.question if state.input.data is not None
                         else state.input.task[:300], status="done" if answer.strip() else "failed",
                         conclusion=answer, tools=ha.tools_called(events), trace=ha.trace_of(events))
        state.nodes = {"lead": lead, **state.nodes}


async def run_lead(state: RunState, *, session: SessionLog, lead_llm: LlmCallable, node_llm: LlmCallable,
                   verifier_llm: LlmCallable, make_registry: ha.MakeRegistry, config: RunConfig) -> None:
    """Run the lead on `state`; every ordinary failure ends up in `state.failure`."""
    lead = Lead(state, session=session, lead_llm=lead_llm, node_llm=node_llm, verifier_llm=verifier_llm,
                make_registry=make_registry, config=config)
    try:
        await lead.run()
    except LeadUnavailable as error:
        state.failure = str(error)
    if not state.failure and not state.answer.strip():
        state.failure = "the lead produced no answer"
    lead.trace("failed" if state.failure else "done", reason=state.failure,
               llm_calls=state.budget.llm_calls, cost=round(state.budget.cost, 6))
