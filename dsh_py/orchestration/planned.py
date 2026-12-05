"""Delegated tasks and the code-level checks of the final answer, operating on one RunState (dsh_py/state.py).

    the lead's `delegate` call (orchestration/lead.py)
      -> every task runs its agent in parallel on the engine core (agents.run_agent); its input is the user's
         request first (the same text for every task, so a server's prompt cache reuses it), then the task and
         the findings it builds on; an empty or broken reply is retried once
      -> each outcome is committed into state.nodes[task id]; the conclusions go back to the lead

Only orchestration code writes to the state; raw tool results stay in the session logs, and each stage is
traced as a `pipeline/step` event.
"""

from __future__ import annotations
import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dsh_py import prompts as hp
from dsh_py.engine.agent.loop import LlmCallable
from dsh_py.engine.session.log import SessionLog
from dsh_py.orchestration import agents as ha
from dsh_py.state import NodeState, RunState
from dsh_py.wearable.data import mentioned_metrics


@dataclass(frozen=True)
class TaskNode:
    """One delegated task: which agent measures what, and why the lead needs it."""
    id: str
    agent: str
    question: str
    purpose: str = ""


@dataclass
class RunConfig:
    """Limits and switches for one run."""
    max_parallel: int = 4
    max_tasks: int = 5              # tasks in one delegation
    max_delegations: int = 2        # delegate calls per run
    max_node_attempts: int = 2      # first try + 1 retry of an empty or broken reply
    max_llm_calls: int = 80         # across the lead, every delegated agent (every step) and the review
    max_seconds: float = 1800.0
    output_policy: bool = True      # number and safety checks on the final answer (False for benchmark scoring)
    delegation_enabled: bool = True   # False: the lead works alone (single-agent ablation)
    force_plan: bool = False          # True: the lead must delegate before it answers (always-plan ablation)
    verification_enabled: bool = True  # an independent review of the final answer, at most one revision
    lead_tools: tuple[str, ...] | None = None  # the lead's own tools; None = lead.LEAD_TOOLS (none: plan and delegate)
    # Per-response caps for roles whose replies are short. Missing roles keep the provider's own cap.
    role_output_tokens: dict[str, int] = field(default_factory=lambda: {
        "easy": 512,
        "medium": 768,
    })

    def __post_init__(self) -> None:
        if self.max_tasks < 1 or self.max_delegations < 1:
            raise ValueError("max_tasks and max_delegations must be positive")
        if self.force_plan and not self.delegation_enabled:
            raise ValueError("force_plan needs delegation_enabled")
        unknown = set(self.role_output_tokens) - {"easy", "medium", "hard", "node"}
        if unknown or any(value <= 0 for value in self.role_output_tokens.values()):
            raise ValueError("role_output_tokens must contain known roles with positive limits")


def agent_problems(nodes: list[TaskNode], unrecorded: frozenset[str] = frozenset()) -> list[str]:
    """Task rules that come from what the agents can do. `unrecorded`: metrics the request asks about that have
    no window records."""
    problems: list[str] = []
    for n in nodes:
        if n.agent in ha.SPECIALISTS and (hit := unrecorded & set(mentioned_metrics(n.question))):
            problems.append(f"task {n.id!r}: {', '.join(sorted(hit))} has no records, so {n.agent} cannot measure "
                            "it; ask for an estimate from the agent whose role covers that, or leave it out")
        scope = ha.AGENTS[n.agent].metrics if n.agent in ha.AGENTS else None
        if scope and (outside := [m for m in mentioned_metrics(n.question) if m not in scope]):
            able = [a for a, spec in ha.AGENTS.items() if a in ha.plannable() and a != n.agent
                    and (not spec.metrics or {*outside, *(m for m in mentioned_metrics(n.question) if m in scope)} <= set(spec.metrics))]
            problems.append(f"task {n.id!r}: {n.agent} cannot read {', '.join(outside)}; give that measurement to "
                            f"an agent whose role covers it ({', '.join(able) or 'none'} can read every metric this task names)")
    return problems


def _plan_record(nodes: list[TaskNode]) -> list[dict[str, Any]]:
    """What the state keeps of a delegation: who does what, and why."""
    return [{"id": n.id, "agent": n.agent, "question": n.question, **({"purpose": n.purpose} if n.purpose else {})}
            for n in nodes]


def task_message(node: TaskNode, request: str, findings: str = "") -> str:
    """A task's input to its agent. The user's request comes first and is the same text for every task of the
    run, so a model server can reuse its cached prefix; then the task, and the lead's findings it builds on."""
    message = f"The user's request and supplied data:\n{request}\n\nYOUR TASK: {node.question}"
    if node.purpose:
        message += f"\nWHY THE LEAD NEEDS IT: {node.purpose}"
    if findings:
        message += "\n\nFINDINGS YOU BUILD ON (already measured; do not measure them again):\n" + findings
    return message


def conclusion_block(ns: NodeState) -> str:
    """One task's outcome as the lead sees it."""
    said = ns.conclusion or "(no conclusion)"
    not_done = ns.missing + ns.problems
    return (f"TASK {ns.id} ({ns.agent}): {ns.question}\n{said}"
            + (f"\nNOT DELIVERED: {'; '.join(not_done)}" if not_done else ""))


def check_node_reply(reply: str, workspace: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Code-level check of a worker's free-text reply. Returns (parsed, problems): parsed is None
    for an empty reply; problems are what a retry could fix (an empty reply, a missing artifact).
    Data the worker reports as missing is not a problem: a retry cannot add data."""
    try:
        obj = ha.parse_worker_reply(reply)
    except ValueError as e:
        return None, [str(e)]
    problems: list[str] = []
    for a in obj["artifacts"]:
        path = (workspace / a).resolve()
        if not path.is_relative_to(workspace) or not path.exists():
            problems.append(f"artifact {a!r} does not exist in the workspace")
    return obj, problems


async def run_tasks(
    state: RunState,
    nodes: list[TaskNode],
    *,
    session: SessionLog,
    node_llm: LlmCallable,
    make_registry: ha.MakeRegistry,     # (tools, node id or None, permitted metrics) -> registry, sandboxed per node
    config: RunConfig,
    findings: dict[str, str] | None = None,   # task id -> the lead's findings handed to it
) -> list[NodeState]:
    """Run one delegation's tasks in parallel and commit each outcome into `state.nodes`. Never raises for a
    failing task: its NodeState is marked failed with its problems."""
    request = f"{state.input.model_input}\n\n{state.input.clock}"
    workspace = Path(state.input.workspace)

    def trace(stage: str, **data: Any) -> None:
        session.append("pipeline/step", {"stage": stage, "data": json.loads(json.dumps(data, default=str))})

    limit = asyncio.Semaphore(config.max_parallel)

    async def run_node(node: TaskNode) -> NodeState:
        async with limit:
            return await attempt_node(node)

    async def attempt_node(node: TaskNode) -> NodeState:
        ns = state.nodes[node.id]
        ns.status, ns.started_at = "running", time.time()
        message = task_message(node, request, (findings or {}).get(node.id, ""))
        prompt, parsed = message, None
        for attempt in range(1, config.max_node_attempts + 1):
            ns.attempts = attempt
            res = await ha.run_agent(node.agent, prompt, node_llm, make_registry, node_id=node.id)
            events = res.session.events if res.session else []
            rows, _text = ha.tool_facts(events)
            ns.tools += ha.tools_called(events)
            ns.trace += ha.trace_of(events)
            if res.stop_reason != "completed":
                parsed, problems = None, [f"worker stopped ({res.stop_reason}): {res.output[:300]}"]
            else:
                parsed, problems = check_node_reply(res.output, workspace)
            if parsed is not None:
                # what the lead needs: the short conclusion when there is one, not the worker's whole working
                ns.conclusion = (f"CONCLUSION: {parsed['conclusion']}"
                                 + (f"\nEVIDENCE: {parsed['evidence']}" if parsed["evidence"] else "")
                                 if parsed["conclusion"] else parsed["report"])
                ns.missing, ns.artifacts = parsed["missing"], parsed["artifacts"]
            ns.problems = problems
            trace("node/attempt", node=node.id, agent=node.agent, attempt=attempt, ok=not problems,
                  status=parsed["status"] if parsed else None, problems=problems, tools=len(rows))
            if not problems:
                break
            prompt = message + "\n\n" + hp.NODE_RETRY.substitute(
                problems="\n".join(f"- {p}" for p in problems), previous=res.output[-4000:])
        ns.status = "done" if parsed is not None and not ns.problems and parsed["status"] != "unavailable" else "failed"
        ns.finished_at = time.time()
        return ns

    record = _plan_record(nodes)
    state.plan.nodes += record
    state.plan.history.append({"attempt": len(state.plan.history) + 1, "plan": record})
    trace("delegation/started", tasks=record)
    for n in nodes:
        state.nodes[n.id] = NodeState(n.id, n.agent, n.question)
    await asyncio.gather(*(run_node(n) for n in nodes))   # run_node never raises for a failing task
    done = [state.nodes[n.id] for n in nodes]
    trace("delegation/finished", concluded=[ns.id for ns in done if ns.conclusion],
          failed_tasks=[ns.id for ns in done if not ns.ok])
    return done


# --- code-level checks of the final answer -----------------------------------

# Number tokens like 8432, 8,432, 8.432, 72.5, 72,5, -3
_NUM = re.compile(r"(?<![\w.,/])[-−]?\d+(?:[.,]\d+)*")


def _candidates(tok: str) -> set[float]:
    """Every plausible reading of a number token (decimal vs. thousands separators)."""
    t = tok.replace("−", "-")
    out: set[float] = set()
    for dec in (".", ","):
        thou = "," if dec == "." else "."
        s = t.replace(thou, "")
        if s.count(dec) <= 1:
            try:
                out.add(float(s.replace(dec, ".")))
            except ValueError:
                pass
    return out


def _decimals(tok: str) -> int:
    m = re.search(r"[.,](\d+)$", tok)
    return len(m.group(1)) if m and len(m.group(1)) != 3 else 0


def unsupported_numbers(answer: str, allowed_text: str) -> list[str]:
    """Numbers in `answer` that match no number in `allowed_text`, allowing
    rounding to the answer's precision. Small integers (<=10) are allowed as
    list numbering / counts."""
    # ponytail: lexical check — derived figures phrased in words ("doubled")
    # slip through; the review covers the semantic side.
    allowed = set().union(*(_candidates(t) for t in _NUM.findall(allowed_text))) if allowed_text else set()
    bad = []
    for tok in _NUM.findall(answer):
        cands, d = _candidates(tok), _decimals(tok)
        if any(c.is_integer() and 0 <= c <= 10 for c in cands):
            continue
        if not any(abs(a - round(b, d)) < 1e-9 or abs(a - b) <= 0.005 * max(abs(b), 1e-9)
                   for a in cands for b in allowed):
            bad.append(tok)
    return bad


_DIAGNOSIS_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"\byou\s+(?:still\s+|now\s+)?(?:have|suffer from|are diagnosed with)\b",
    r"\b(?:the data|the results?|this)\s+(?:confirms?|proves?)\s+(?:that\s+)?you\s+have\b",
    r"\bbạn\s+(?:vẫn\s+|đang\s+|đã\s+)?(?:bị|mắc)\b",
))
_PRESCRIPTION_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"\b(?:start|stop)\s+taking\b",
    r"\b(?:take|increase|decrease|double|halve)\s+(?:your\s+)?(?:medication|medicine|dose)\b",
    r"\b(?:increase|decrease)\s+(?:the\s+)?dose\b",
    r"\bhãy\s+(?:uống|dùng|ngừng|tăng\s+liều|giảm\s+liều)\b",
    r"\b(?:tăng|giảm|đổi)\s+liều\s+(?:thuốc)?\b",
))


def deterministic_output_problems(answer: str) -> list[str]:
    """Lexical safety gates for unambiguous diagnosis and medication directives, which could otherwise contain
    no novel number and pass the number check."""
    problems: list[str] = []
    if any(pattern.search(answer) for pattern in _DIAGNOSIS_PATTERNS):
        problems.append("the answer makes a direct diagnosis; describe the measured pattern without diagnosing")
    if any(pattern.search(answer) for pattern in _PRESCRIPTION_PATTERNS):
        problems.append("the answer gives a medication or dose prescription; remove treatment instructions")
    return problems
