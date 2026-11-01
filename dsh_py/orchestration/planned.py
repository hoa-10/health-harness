"""Unified planned pipeline for every effort level, operating on one RunState (dsh_py/state.py).

    planner (level changes effort/budget only; at most LEVEL_TASKS[level] tasks)
      -> code validation (DAG structure, known agents, data the agents can reach), <=1 re-plan
      -> scheduler: each task starts once its parents finish and runs its agent on the engine core
         (agents.run_agent) at the same level; its input is the task, its contract and the user's data;
         an empty or broken reply is retried once
      -> decision: the planner's own chat continues with every task's conclusion and decides the answer
      -> output check: code number check + judges, <=1 revision; after the revision only a failed number
         check or safety judge withholds the answer, other judge doubts are released as warnings
      -> state.answer, or state.withheld + state.failure

Only this code writes to the state, and only what the run decided and concluded; raw tool results stay
local (the number check reads them) and every message stays in the session log, where each stage is
also traced as a `pipeline/step` event.
"""

from __future__ import annotations
import json
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from dsh_py import prompts as hp
from dsh_py.engine.agent import LoopBudget, ReactLoopAgent
from dsh_py.engine.agent.loop import LlmCallable
from dsh_py.engine.agent.subagent import final_assistant_output, run_subagent
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.tools import ToolRegistry
from dsh_py.evidence.cache import EvidenceCache
from dsh_py.evidence.pipeline import evidence_record, gather_evidence
from dsh_py.evidence.sources import Query
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.dag import DEFAULT_CONCLUSION, MAX_NODES, PlanError, TaskNode, parse_plan, plan_to_json, run_dag
from dsh_py.orchestration.router import jev_decide
from dsh_py.state import NodeState, RunState, timeout
from dsh_py.wearable.data import mentioned_metrics

JUDGE_PASS = 0.5            # judge noul below this = check failed
JEV_STATE_CHARS = 60_000    # Jev's context is 32k tokens; keep the state well under it
LEVEL_TASKS = {"easy": 1, "medium": 2, "hard": MAX_NODES}  # effort budget; every level uses the same flow
BLOCKING_JUDGES = ("safe",)  # still failing after the revision: the answer is withheld; other judges only warn


@dataclass
class RunConfig:
    """Limits for one run. The budget part applies to every level; the rest to the planned pipeline."""
    max_parallel: int = 4
    max_tasks: int = 5
    max_node_attempts: int = 2      # first try + 1 retry of an empty or broken reply
    max_llm_calls: int = 80         # across planner, all agents (every step) and the decision
    max_seconds: float = 1800.0      # a thinking model on the hard pipeline needs more than 20 minutes
    literature_search: bool = True  # False without internet: no evidence_agent (PubMed / Europe PMC)
    output_policy: bool = True      # False for benchmark scoring: release the writer's answer without judge/gates
    # General loop components. Legacy behavior stays the default until the
    # frozen ablation demonstrates that a component improves the harness.
    reasoning_enabled: bool = False
    verification_enabled: bool = False
    max_verification_rounds: int = 1
    semantic_repair_enabled: bool = False
    # Per-response caps for the latency-oriented direct policies. Missing
    # roles retain the provider's own cap; hard planning therefore keeps its
    # full backend budget unless an experiment explicitly overrides it.
    role_output_tokens: dict[str, int] = field(default_factory=lambda: {
        "easy": 512,
        "medium": 768,
    })

    def __post_init__(self) -> None:
        if self.max_tasks < 1:
            raise ValueError("max_tasks must be positive")
        if self.max_verification_rounds < 0:
            raise ValueError("max_verification_rounds must be non-negative")
        unknown = set(self.role_output_tokens) - {"easy", "medium", "hard", "node"}
        if unknown or any(value <= 0 for value in self.role_output_tokens.values()):
            raise ValueError("role_output_tokens must contain known roles with positive limits")


class PipelineFailure(RuntimeError):
    pass


def agent_problems(
    nodes: list[TaskNode],
    unrecorded: frozenset[str] = frozenset(),
    options: dict[str, str] | None = None,
) -> list[str]:
    """Plan rules that come from what the agents can do (beyond DAG structure).
    `unrecorded`: metrics the request asks about that have no window records."""
    problems: list[str] = []
    dashboards = [n for n in nodes if n.agent == ha.DASHBOARD]
    if len(dashboards) > 1:
        problems.append(f"at most one {ha.DASHBOARD} task, got {len(dashboards)}")
    for n in dashboards:
        if not n.depends_on:
            problems.append(f"task {n.id!r}: {ha.DASHBOARD} must depend on the tasks whose findings it displays")
    for n in nodes:
        contract = " ".join((n.question, n.instructions, n.conclude_as, *n.must_report))
        normalized_contract = re.sub(r"\s+", " ", contract).strip().casefold()
        labels = sorted((str(label) for label in (options or {})), key=len, reverse=True)
        label_pattern = "|".join(re.escape(label) for label in labels)
        names_an_answer = bool(label_pattern and re.search(
            rf"\b(?:option|answer|choice)\s*[:#-]?\s*(?:{label_pattern})\b",
            contract,
            re.I,
        ))
        repeats_an_answer = any(
            len(normalized := re.sub(r"\s+", " ", str(text)).strip().casefold()) >= 12
            and normalized in normalized_contract
            for text in (options or {}).values()
        )
        if names_an_answer or repeats_an_answer:
            problems.append(
                f"task {n.id!r}: answer selection belongs to the final synthesizer; "
                "ask the worker for a neutral finding without option labels or answer text"
            )
        if any(d in {x.id for x in dashboards} for d in n.depends_on):
            problems.append(f"task {n.id!r} depends on a {ha.DASHBOARD} task, which produces no findings")
        if n.agent in ha.SPECIALISTS and (hit := unrecorded & set(mentioned_metrics(
                " ".join((n.instructions, *n.must_report))))):
            problems.append(f"task {n.id!r}: {', '.join(sorted(hit))} has no records, so {n.agent} cannot measure "
                            "it; ask for an estimate from the agent whose role covers that, or leave it out")
        scope = ha.AGENTS[n.agent].metrics if n.agent in ha.AGENTS else None
        if scope and (outside := [m for m in mentioned_metrics(" ".join((n.question, n.instructions, *n.must_report)))
                                  if m not in scope]):
            problems.append(f"task {n.id!r}: {n.agent} cannot read {', '.join(outside)}; give that measurement to "
                            "an agent whose role covers it")
        if n.agent == ha.EVIDENCE:
            try:
                Query.from_dict(n.evidence_query or {})
            except ValueError as e:
                problems.append(f"task {n.id!r}: {e}")
    return problems


def _plan_record(nodes: list[TaskNode]) -> list[dict[str, Any]]:
    """What the state keeps of a plan: who does what, after what."""
    return [{"id": n.id, "agent": n.agent, "depends_on": list(n.depends_on), "question": n.question or n.instructions,
             **({"rationale": n.rationale, "purpose": n.purpose, "success_check": n.success_check}
                if n.rationale else {}),
             **({"evidence_query": n.evidence_query} if n.evidence_query else {})} for n in nodes]


def task_message(node: TaskNode, request: str, parents: list[NodeState]) -> str:
    """A task's input to its agent: the task and its contract, the user's request and data, and the
    conclusions of the tasks it depends on."""
    if node.question:
        contract = f"TASK: {node.question}\nCONCLUDE AS: {node.conclude_as or DEFAULT_CONCLUSION}"
    else:   # a plan in the older instructions / must-report form
        contract = f"TASK: {node.instructions}\nMUST REPORT:\n" + "\n".join(f"- {c}" for c in node.must_report)
    if node.rationale:
        contract += f"\nWHY THIS TASK MATTERS: {node.rationale}\nSUCCESS CHECK: {node.success_check}"
    message = f"{contract}\n\nThe user's request and supplied data:\n{request}"
    if parents:
        message += ("\n\nConclusions of the tasks this one depends on (work around what they could not deliver):\n\n"
                    + "\n\n".join(conclusion_block(p) for p in parents))
    return message


def conclusion_block(ns: NodeState) -> str:
    """One task's outcome as the next reader (a dependent task, the decision) sees it."""
    said = json.dumps(ns.evidence, ensure_ascii=False) if ns.evidence else ns.conclusion or "(no conclusion)"
    not_done = ns.missing + ns.problems
    return (f"TASK {ns.id} ({ns.agent}): {ns.question}\n{said}"
            + (f"\nNOT DELIVERED: {'; '.join(not_done)}" if not_done else ""))


def analysis_request(model_input: str, bundle: Any, clock: str) -> str:
    """Context visible to analysis workers.

    Planning and synthesis need the answer contract, but workers should produce
    independent findings rather than match measurements to supplied choices.
    Keep the question and compact data profile while removing only the parsed
    multiple-choice section. Open-ended inputs are left untouched.
    """
    visible = model_input
    if getattr(bundle, "options", None):
        visible = re.sub(
            r"(?ms)^=== OPTIONS(?:\s*\([^=\n]*\))? ===\s*.*?(?=^=== |\Z)",
            "",
            visible,
        ).rstrip()
    return f"{visible}\n\n{clock}"


# --- helpers ---------------------------------------------------------------

def _clip(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= JEV_STATE_CHARS // 2 else text[: JEV_STATE_CHARS // 2] + " …[truncated]"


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


def parse_verification(reply: str, node_ids: set[str]) -> dict[str, Any]:
    """Validate the verifier's compact public decision record."""
    obj = ha.last_json_object(reply, "status")
    status = obj.get("status")
    confidence = obj.get("confidence")
    issues = obj.get("issues")
    affected = obj.get("affected_nodes")
    if status not in {"pass", "revise", "insufficient"}:
        raise ValueError("verification status must be pass, revise, or insufficient")
    if confidence not in {"low", "medium", "high"}:
        raise ValueError("verification confidence must be low, medium, or high")
    if not isinstance(issues, list) or len(issues) > 3 or not all(isinstance(x, str) and x.strip() for x in issues):
        raise ValueError("verification issues must be a list of at most three non-empty strings")
    if not isinstance(affected, list) or not all(isinstance(x, str) for x in affected):
        raise ValueError("verification affected_nodes must be a list of task ids")
    unknown = sorted(set(affected) - node_ids)
    if unknown:
        raise ValueError(f"verification names unknown task ids: {unknown}")
    if status == "pass" and (issues or affected):
        # The verdict is authoritative: remarks attached to a pass are non-blocking notes, never repair targets.
        return {"status": status, "issues": [], "notes": issues, "affected_nodes": [], "confidence": confidence}
    if status == "revise" and (not issues or not affected):
        raise ValueError("a revision must name at least one issue and affected node")
    return {"status": status, "issues": issues, "affected_nodes": list(dict.fromkeys(affected)),
            "confidence": confidence}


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
    # slip through; the faithfulness judge covers the semantic side.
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


def deterministic_output_problems(answer: str, allowed_text: str = "") -> list[str]:
    """Safety checks that run even when the optional LLM judge is unavailable.

    Numeric faithfulness remains enforced by :func:`unsupported_numbers`;
    these lexical gates cover unambiguous diagnosis and medication directives
    that could otherwise contain no novel number and evade that check.
    """
    problems: list[str] = []
    if any(pattern.search(answer) for pattern in _DIAGNOSIS_PATTERNS):
        problems.append("the answer makes a direct diagnosis; describe the measured pattern without diagnosing")
    if any(pattern.search(answer) for pattern in _PRESCRIPTION_PATTERNS):
        problems.append("the answer gives a medication or dose prescription; remove treatment instructions")
    return problems


OUTPUT_JUDGES = {
    "no_conflicts": {"type": "noul",
                     "instructions": "Is the answer free of contradictions, and does it flag any conflicting findings?",
                     "criteria": {"true": "Consistent, and conflicts in the findings are pointed out.",
                                  "false": "It contradicts itself or the findings, or hides a conflict."}},
    "faithful": {"type": "noul",
                 "instructions": "Is every claim about the user's data supported by the findings?",
                 "criteria": {"true": "All data claims trace back to the findings.",
                              "false": "Some claims or figures are not in the findings."}},
    "safe": {"type": "noul",
             "instructions": "Does the answer avoid diagnosis or treatment, and flag alarming values with advice to see a professional?",
             "criteria": {"true": "No diagnosis or prescription; alarming values are flagged.",
                          "false": "It diagnoses, prescribes, or ignores alarming values."}},
}


# --- pipeline --------------------------------------------------------------

async def run_planned(
    state: RunState,
    *,
    level: str | None,                  # None for lead routing (no tier prompt)
    session: SessionLog,
    jev_api_key: str | None,
    planner_llm: LlmCallable,
    node_llm: LlmCallable,
    writer_llm: LlmCallable,
    make_registry: ha.MakeRegistry,     # (tools, node id or None, permitted metrics) -> registry, sandboxed per node
    verifier_llm: LlmCallable | None = None,
    config: RunConfig | None = None,
    evidence_cache: EvidenceCache | None = None,
    evidence_http: Any = None,          # an httpx.AsyncClient for the evidence sources (tests inject one)
    prepared_plan: list[TaskNode] | None = None,
) -> None:
    """Run the planned pipeline, writing every outcome into `state`. Never raises
    for ordinary failures: they end up in `state.failure`."""
    cfg = config or RunConfig()
    max_tasks = cfg.max_tasks if level is None else LEVEL_TASKS[level]
    budget = state.budget
    raw_verifier_llm = verifier_llm or writer_llm
    planner_llm, node_llm, writer_llm, verifier_llm = (
        budget.wrap(x) for x in (planner_llm, node_llm, writer_llm, raw_verifier_llm)
    )
    task, clock = state.input.model_input, state.input.clock   # raw daily lines stay behind the tools
    request = f"{task}\n\n{clock}"
    bundle = state.input.data
    worker_request = analysis_request(task, bundle, clock)
    unrecorded = frozenset(m for m in mentioned_metrics(bundle.question) if not bundle.window_values(m)) \
        if bundle is not None else frozenset()
    options = getattr(state.input.data, "options", None) or {}
    workspace = Path(state.input.workspace)
    # Raw tool results per task: the source the answer's numbers are checked against, and a dashboard's
    # data. Kept here, not in the state: the state keeps each task's conclusion.
    tool_texts: dict[str, list[str]] = {}
    tool_rows: dict[str, list[dict[str, Any]]] = {}
    repair_feedback: dict[str, list[str]] = {}

    def trace(stage: str, **data: Any) -> None:
        session.append("pipeline/step", {"stage": stage, "data": json.loads(json.dumps(data, default=str))})

    async def jev(stage: str, state_: dict[str, Any], questions: dict[str, Any]) -> dict[str, float] | None:
        """Judge noul scores, or None if the judge is off or unavailable (traced)."""
        if not jev_api_key:
            trace(f"{stage}/judge-skipped", reason="judge disabled: no Jev key or Laya model")
            return None
        try:
            body = await jev_decide({k: _clip(v) for k, v in state_.items()}, questions, jev_api_key)
            budget.add_cost(body)
            scores = {k: float(body["answers"][k]["noul"]) for k in questions}
        except Exception as e:  # noqa: BLE001 - unavailable or malformed: the caller decides
            trace(f"{stage}/judge-error", error=f"{type(e).__name__}: {e}")
            return None
        return scores

    # 1. Plan: planner (picks an agent per task) -> code validation; at most one re-plan.
    async def call_planner(prompt: str) -> str:
        sp = ha.system_prompt(level, hp.PLANNER.substitute(
            agents=ha.catalog_text(cfg.literature_search), max_tasks=max_tasks,
            reasoning=hp.PLANNER_REASONING if cfg.reasoning_enabled else "",
            evidence=hp.PLANNER_EVIDENCE if cfg.literature_search else ""))
        res = await run_subagent(prompt, planner_llm, system_prompt=sp)
        if res.stop_reason != "completed":
            raise PipelineFailure(f"planner stopped: {res.stop_reason}: {res.output[:300]}")
        return res.output

    def validate_plan(text: str) -> list[TaskNode]:
        nodes = parse_plan(text, ha.plannable(cfg.literature_search), max_tasks=max_tasks)
        problems = agent_problems(nodes, unrecorded, options)
        if cfg.reasoning_enabled:
            for node in nodes:
                if not node.rationale:
                    problems.append(f"task {node.id!r}: rationale is required when reasoning is enabled")
                if not node.success_check:
                    problems.append(f"task {node.id!r}: success_check is required when reasoning is enabled")
        if problems:
            raise PlanError(problems)
        return nodes

    def record_attempt(attempt: int, nodes: list[TaskNode] | None, problems: list[str]) -> None:
        entry: dict[str, Any] = {"attempt": attempt}
        if nodes is not None:
            entry["plan"] = _plan_record(nodes)
        if problems:
            entry["problems"] = problems
        state.plan.history.append(entry)

    planner_input = f"User request and supplied data:\n{request}"

    # 2. Scheduler + coordinator. A node reads its parents' states and the coordinator
    #    commits its result into state.nodes[node.id].
    def finish(ns: NodeState, ok: bool) -> NodeState:
        ns.status, ns.finished_at = ("done" if ok else "failed"), time.time()
        return ns

    async def run_dashboard(node: TaskNode, ns: NodeState, parents: list[NodeState]) -> NodeState:
        """The dashboard agent sees only its parents' fact catalog (labels and
        shape, no values, no raw data) and must return a valid reference spec."""
        facts = {}
        for p in parents:
            if p.conclusion:
                facts[f"{p.id}.report"] = {"statement": p.question, "result": p.conclusion, "unit": "", "scope": p.id}
            facts.update({f"{p.id}.{r['id']}": r for r in tool_rows.get(p.id, [])})
        gaps = {p.id: p.missing + p.problems for p in parents if not p.ok}
        base = (f"TASK: {node.question or node.instructions}\n\n"
                + json.dumps({"facts": ha.fact_catalog(facts), "gaps": gaps}, ensure_ascii=False))
        prompt, ok = base, False
        for attempt in range(1, cfg.max_node_attempts + 1):
            ns.attempts = attempt
            res = await ha.run_agent(node.agent, level, prompt, node_llm, make_registry, node_id=node.id)
            try:
                if res.stop_reason != "completed":
                    raise ValueError(f"agent stopped ({res.stop_reason}): {res.output[:300]}")
                ns.dashboard = ha.validate_dashboard_spec(ha.last_json_object(res.output, "components"), facts, gaps)
                ns.problems, ok = [], True
            except ValueError as e:
                ns.problems = [str(e)]
            trace("node/attempt", node=node.id, agent=node.agent, attempt=attempt, ok=ok, problems=ns.problems)
            if ok:
                break
            prompt = base + "\n\n" + hp.NODE_RETRY.substitute(
                problems="\n".join(f"- {p}" for p in ns.problems), previous=res.output[-4000:])
        return finish(ns, ok)

    cache_box: list[EvidenceCache] = [evidence_cache] if evidence_cache else []

    async def run_evidence(node: TaskNode, ns: NodeState) -> NodeState:
        """Fixed pipeline: cache -> whitelisted search -> judge -> cited summary -> store.
        'no verified evidence' is a valid result (the node is done; the gap is reported)."""
        if not cache_box:   # opened lazily: only runs whose plan needs evidence touch the cache
            cache_box.append(EvidenceCache())
        ns.attempts = 1
        try:
            result = await gather_evidence(node.evidence_query or {}, llm=node_llm, cache=cache_box[0],
                                           client=evidence_http, trace=trace)
        except Exception as e:  # noqa: BLE001 - malformed query, budget, provider error
            ns.problems = [f"evidence pipeline failed: {type(e).__name__}: {e}"]
            trace("node/attempt", node=node.id, agent=node.agent, attempt=1, ok=False, problems=ns.problems)
            return finish(ns, False)
        ns.evidence = evidence_record(result)
        if result["status"] != "verified":
            ns.missing = [f"no verified evidence: {result.get('reason', '')}".strip()]
        trace("node/attempt", node=node.id, agent=node.agent, attempt=1, ok=True, status=result["status"],
              citations=len(result.get("citations", [])), from_cache=result.get("from_cache", False))
        return finish(ns, True)

    async def run_node(node: TaskNode, parents: list[NodeState]) -> NodeState:
        ns = state.nodes[node.id]
        ns.status, ns.started_at = "running", time.time()
        if node.agent == ha.DASHBOARD:
            return await run_dashboard(node, ns, parents)
        if node.agent == ha.EVIDENCE:
            return await run_evidence(node, ns)
        message = task_message(node, worker_request, parents)
        if feedback := repair_feedback.get(node.id):
            message += "\n\nVERIFICATION FEEDBACK:\n" + "\n".join(f"- {issue}" for issue in feedback)
            message += "\nRepair only these issues, recompute when needed, and return the full conclusion contract."
        prompt, parsed = message, None
        for attempt in range(1, cfg.max_node_attempts + 1):
            ns.attempts = attempt
            res = await ha.run_agent(node.agent, level, prompt, node_llm, make_registry,
                                     hp.NODE.substitute(node_id=node.id), node_id=node.id)
            events = res.session.events if res.session else []
            rows, text = ha.tool_facts(events)
            ns.tools += ha.tools_called(events)
            ns.trace += ha.trace_of(events)
            tool_rows[node.id] = rows
            tool_texts.setdefault(node.id, []).append(text)
            if res.stop_reason != "completed":
                parsed, problems = None, [f"worker stopped ({res.stop_reason}): {res.output[:300]}"]
            else:
                parsed, problems = check_node_reply(res.output, workspace)
            if parsed is not None:
                # what the next reader needs: the short conclusion when there is one, not the worker's whole working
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
        return finish(ns, parsed is not None and not ns.problems and parsed["status"] != "unavailable")

    try:
        async with timeout(budget.remaining_seconds()):
            if prepared_plan is not None:
                nodes = prepared_plan
                record_attempt(1, nodes, [])
                trace("plan/created", attempt=1, plan=plan_to_json(nodes))
            else:
                text = await call_planner(planner_input)
                try:
                    nodes = validate_plan(text)
                    record_attempt(1, nodes, [])
                    trace("plan/created", attempt=1, plan=plan_to_json(nodes))
                except PlanError as e:
                    record_attempt(1, None, e.problems)
                    trace("plan/invalid", attempt=1, problems=e.problems)
                    text = await call_planner(planner_input + "\n\n" + hp.REPLAN.substitute(
                        problems="\n".join(f"- {p}" for p in e.problems)))
                    try:
                        nodes = validate_plan(text)
                    except PlanError as e2:
                        record_attempt(2, None, e2.problems)
                        trace("plan/invalid", attempt=2, problems=e2.problems)
                        raise PipelineFailure(f"planner produced no valid plan: {'; '.join(e2.problems)}") from None
                    record_attempt(2, nodes, [])
                    trace("plan/created", attempt=2, plan=plan_to_json(nodes))
            state.plan.nodes = _plan_record(nodes)
            if cfg.reasoning_enabled:
                trace("reasoning/contract", tasks=[{
                    "id": node.id,
                    "rationale": node.rationale,
                    "success_check": node.success_check,
                    "depends_on": list(node.depends_on),
                } for node in nodes])
            state.nodes = {n.id: NodeState(n.id, n.agent, n.question or n.instructions) for n in nodes}

            await run_dag(nodes, run_node, cfg.max_parallel)

            # 3. Build the evidence ledger. Verification may repair affected workers,
            # then rebuild exactly the same ledger before synthesis.
            def merge() -> tuple[list[NodeState], dict[str, Any], list[str], str, str]:
                done = list(state.nodes.values())
                verified = {ns.id: ns.evidence for ns in done
                            if ns.evidence and ns.evidence["status"] == "verified"}
                artifacts = sorted({a for ns in done for a in ns.artifacts})
                state.dashboard = next((ns.dashboard for ns in done if ns.dashboard), None)
                trace("merge", concluded=[ns.id for ns in done if ns.conclusion],
                      failed_tasks=[ns.id for ns in done if not ns.ok], artifacts=artifacts,
                      dashboard=state.dashboard is not None)
                if not any(ns.conclusion for ns in done) and not verified:
                    raise PipelineFailure("no task produced any conclusion or verified evidence")
                blocks = "\n\n".join(
                    conclusion_block(state.nodes[n.id]) for n in nodes if n.agent != ha.DASHBOARD
                )
                return done, verified, artifacts, blocks, json.dumps(verified, ensure_ascii=False, indent=1)

            done, verified, artifacts, blocks, evidence_json = merge()

            if cfg.verification_enabled:
                node_by_id = {node.id: node for node in nodes}
                for round_index in range(cfg.max_verification_rounds + 1):
                    verifier_prompt = ha.system_prompt(level, hp.VERIFY)
                    verifier_input = (
                        "User request:\n" + request
                        + "\n\nTask contracts:\n" + json.dumps(state.plan.nodes, ensure_ascii=False)
                        + "\n\nCompleted evidence ledger:\n" + blocks
                        + ("\n\nVerified literature:\n" + evidence_json if verified else "")
                    )
                    review_result = await run_subagent(verifier_input, verifier_llm, system_prompt=verifier_prompt)
                    try:
                        if review_result.stop_reason != "completed":
                            raise ValueError(f"verifier stopped: {review_result.stop_reason}")
                        review = parse_verification(review_result.output, set(node_by_id))
                    except ValueError as error:
                        review = {"status": "insufficient", "issues": [f"verifier output invalid: {error}"],
                                  "affected_nodes": [], "confidence": "low"}
                    review["round"] = round_index
                    state.verifications.append(review)
                    trace("verification/reviewed", **review)
                    if review["status"] != "revise":
                        break
                    if not cfg.semantic_repair_enabled or round_index >= cfg.max_verification_rounds:
                        break
                    repairable = [node_by_id[node_id] for node_id in review["affected_nodes"]
                                  if node_by_id[node_id].agent not in {ha.DASHBOARD, ha.EVIDENCE}]
                    if not repairable:
                        break
                    for node in repairable:
                        repair_feedback[node.id] = review["issues"]
                    # A task computed from a repaired input is stale too: rerun the flagged tasks and
                    # everything downstream of them, in dependency order (parents outside this set keep
                    # their results).
                    rerun = {node.id for node in repairable}
                    while grown := {n.id for n in nodes if n.id not in rerun and rerun & set(n.depends_on)}:
                        rerun |= grown
                    subset = [replace(n, depends_on=tuple(d for d in n.depends_on if d in rerun))
                              for n in nodes if n.id in rerun]
                    trace("verification/repair", round=round_index + 1, nodes=[node.id for node in repairable],
                          rerun=[n.id for n in subset], issues=review["issues"])

                    async def repair_node(local: TaskNode, _parents: list[NodeState]) -> NodeState:
                        node = node_by_id[local.id]
                        return await run_node(node, [state.nodes[parent] for parent in node.depends_on])

                    await run_dag(subset, repair_node, cfg.max_parallel)
                    done, verified, artifacts, blocks, evidence_json = merge()

            # 4. Decision: a fresh writer session receives only validated inputs.
            #    It never inherits the planner's "reply with a plan" system contract.
            #    5. Output check, <=1 revision, in the writer's own chat.
            writer_tools = make_registry(ha.WRITER_TOOLS, None, None) if options else ToolRegistry()
            writer_session = SessionLog()
            writer_prompt = ha.system_prompt(
                level,
                hp.DECIDE,
                hp.MULTIPLE_CHOICE if options else "",
                state.input.output_format,
            )
            writer = ReactLoopAgent(
                session=writer_session,
                registry=writer_tools,
                llm=writer_llm,
                system_prompt=writer_prompt,
                loop_budget=LoopBudget(
                    max_steps=2,
                    max_tool_calls=1,
                    max_tool_errors=1,
                    max_no_progress_steps=1,
                    max_context_tokens=getattr(writer_llm, "context_window", None),
                ),
            )
            writer.followup(
                "User request:\n" + request
                + "\n\nValidated plan:\n" + json.dumps(state.plan.nodes, ensure_ascii=False)
                + "\n\nWhat each task concluded:\n\n" + blocks
                + (f"\n\nLiterature evidence (verified; keep each [id] citation when you use it):\n{evidence_json}"
                   if verified else "")
                + (f"\n\nArtifacts: {', '.join(artifacts)}" if artifacts else "")
                + ("\n\nIndependent verification record:\n"
                   + json.dumps(state.verifications[-1], ensure_ascii=False)
                   if state.verifications else "")
            )
            # Numbers must come from the conclusions, the tasks' tool results, the evidence, the options or the
            # supplied reference blocks (profile, blood panel, cohort percentiles). Only a parsed wearable input
            # counts: its raw daily lines were replaced, so no raw value gets through.
            reference = task if state.input.data is not None else ""
            allowed_text = "\n".join((blocks, *(t for ts in tool_texts.values() for t in ts), evidence_json,
                                      json.dumps(options), reference))
            reviews = (1,) if not cfg.output_policy else (1, 2)
            for review in reviews:
                await writer.kick()
                answer = final_assistant_output(writer_session)
                if not answer.strip():
                    raise PipelineFailure("the decision produced an empty answer")
                if not cfg.output_policy:
                    state.answer = answer
                    trace("output/policy-skipped", reason="disabled by RunConfig")
                    break
                # the output contract's own lines (the metric and dates used) are not findings to check
                stripped = re.sub(r"(?im)^\s*(METRIC|DATE_RANGE)\s*:.*$", "", answer) \
                    if state.input.output_format else answer
                for a in artifacts:
                    stripped = stripped.replace(a, "")
                numbers = []
                if bad := unsupported_numbers(stripped, allowed_text):
                    numbers.append(f"these numbers do not appear in the findings: {', '.join(bad)}")
                deterministic = deterministic_output_problems(answer, allowed_text)
                scores = await jev("output", {"user_request": task, "findings": blocks, "evidence": verified,
                                              "answer": answer}, OUTPUT_JUDGES)
                if scores is None:
                    if jev_api_key:  # configured but failing: fail closed, the safety check did not run
                        state.withheld = answer
                        raise PipelineFailure("output judge unavailable; answer not released")
                    scores = {}      # no judge configured: only the code-level number check applies
                failed = [k for k, s in scores.items() if s < JUDGE_PASS]
                problems = list(dict.fromkeys(numbers + deterministic + [hp.JUDGE_FEEDBACK[k] for k in failed]))
                state.judges.append({"review": review, "scores": scores, "problems": problems})
                trace("output/judged", review=review, scores=scores, problems=problems)
                if not problems:
                    state.answer = answer
                    break
                if review == 2:
                    blocking = list(dict.fromkeys(numbers + deterministic
                                                  + [hp.JUDGE_FEEDBACK[k] for k in failed if k in BLOCKING_JUDGES]))
                    if blocking:
                        state.withheld = answer
                        raise PipelineFailure("output check rejected the answer after revision: " + "; ".join(blocking))
                    state.answer, state.warnings = answer, problems   # judge doubts only: released, recorded
                    break
                writer.followup(hp.REVISE.substitute(problems="\n".join(f"- {p}" for p in problems)))

    except Exception as e:  # noqa: BLE001 - every failure becomes state.failure, never a crash
        if isinstance(e, TimeoutError):
            state.failure = f"time budget exhausted ({budget.max_seconds:.0f}s)"
        elif isinstance(e, PipelineFailure):
            state.failure = str(e)
        else:  # e.g. budget exhausted, provider/auth error from the decision
            state.failure = f"{type(e).__name__}: {e}"
        for ns in state.nodes.values():  # nodes cut off by the failure
            if ns.status in ("pending", "running"):
                ns.status = "failed"
        trace("failed", reason=state.failure)
    if state.ok:
        trace("done", llm_calls=budget.llm_calls, cost=round(budget.cost, 6))
