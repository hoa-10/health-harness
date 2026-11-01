"""The health subagents and how one runs. See WEARABLE_TOOLS_PLAN.md for the tool assignment.

Each agent is one AgentSpec: what the planner is told it does, its own tools and the metrics
those tools may touch (its domain is its permission); its system prompt is its file in
prompts/specialists/ when it has one, else the shared ROLE. `run_agent` runs any of them on the
engine core (engine/agent: ReactLoopAgent via run_subagent) with the run's effort level in
front of its prompt. Easy and medium use the general agent directly; the hard planned pipeline
(orchestration/planned.py) gives each task to the specialist selected by its planner.

A worker replies in plain text (`parse_worker_reply`); the tool results it got are collected
by code (`tool_facts`), which is what the numbers of the final answer are checked against.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Collection

from dsh_py.engine.agent.loop import LlmCallable, LoopBudget
from dsh_py.engine.agent.subagent import SubagentResult, run_subagent
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.system_prompt import SystemPromptAssembly
from dsh_py.engine.tools import ToolRegistry
from dsh_py.orchestration.subagent_registry import AgentSpec, SubagentRegistry
from dsh_py.prompts import ANALYSIS, LEVELS, ROLE, SAFETY, SPECIALIST_METHOD
from dsh_py.wearable import ALL_METRICS, DOMAINS, GROUPS

_A, _B = (GROUPS[g] for g in "AB")
RAW_RELATIONSHIP_TOOLS = GROUPS["G"]
# Neutral computation every analysis worker may need: a custom calculation over the daily values, and where a
# series' mean shifts (segments and means only, no label).
COMPUTE = ("run_python",)
SEGMENTS = ("change_point",)

# Kept in the analysis library only for reproducing old experiments.  Harmness
# agents do not receive tools fitted to WearableQA answers, rule-based health
# conclusions, or direct answer-choice matching.
EXCLUDED_BENCHMARK_TOOLS = frozenset({
    "excursion_count", "trend_shape", "anomaly_episode", "recovery_time",
    "lagged_correlation", "rank_pairs", "rank_triplets", "concordance", "proxy_trajectory",
    "blood_panel_assess", "phenotype_classify", "fitness_profile", "recommendation_policy",
    "option_screen", "match_label_to_option",
})


# The main planner and executor share this single catalog. Internal tool and
# metric scopes never appear in its model-facing renderers.
SUBAGENTS = SubagentRegistry()
SUBAGENTS.register("activity_agent", AgentSpec(
    "Measures and compares movement and exercise patterns over time and against suitable references.",
    (*_A, *_B, *SEGMENTS, *COMPUTE), DOMAINS["activity"], prompt_file=True))
SUBAGENTS.register("sleep_agent", AgentSpec(
    "Measures and compares sleep patterns, consistency, and change over time.",
    (*_A, *_B, *SEGMENTS, *COMPUTE), DOMAINS["sleep"], prompt_file=True))
SUBAGENTS.register("cardio_agent", AgentSpec(
    "Measures and compares cardiovascular wearable patterns and their changes over time.",
    (*_A, *_B, *SEGMENTS, *COMPUTE), DOMAINS["cardio"], prompt_file=True))
SUBAGENTS.register("correlation_agent", AgentSpec(
    "Measures relationships, agreement, and timing between recorded wearable signals.",
    (*_A, *RAW_RELATIONSHIP_TOOLS, *COMPUTE), ALL_METRICS, prompt_file=True))
SUBAGENTS.register("clinical_agent", AgentSpec(
    "Interprets the supplied health context together with neutral wearable measurements, without diagnosing.",
    (*_A, *_B, *COMPUTE), ALL_METRICS, prompt_file=True))
SUBAGENTS.register("code_agent", AgentSpec(
    "Performs bounded custom calculations or visualizations when the standard analysis workers cannot express "
    "the required computation.",
    (*_A, "run_python", "make_chart"), ALL_METRICS))
SUBAGENTS.register("evidence_agent", AgentSpec(
    "Finds and verifies trustworthy literature or guideline evidence needed for a health claim.",
    (), ALL_METRICS, requires_literature=True))
SUBAGENTS.register("dashboard_agent", AgentSpec(
    "Turns completed findings into a dashboard specification without reading or recomputing the source data.",
    (), ALL_METRICS, prompt_file=True, planner_visible=False))
SUBAGENTS.register("general_agent", AgentSpec(
    "Handles a small, direct wearable-data question with a focused measurement.",
    (*_A, *_B, *SEGMENTS, *RAW_RELATIONSHIP_TOOLS, *COMPUTE), ALL_METRICS,
    planner_visible=False, plan_allowed=False))

# Read-only compatibility mapping for external callers while the registry is
# the canonical API.
AGENTS = SUBAGENTS.mapping
SPECIALISTS = ("activity_agent", "sleep_agent", "cardio_agent")   # share the analysis tools (SPECIALIST_METHOD)
DASHBOARD = "dashboard_agent"
EVIDENCE = "evidence_agent"
GENERAL = "general_agent"
WRITER_TOOLS: tuple[str, ...] = ()  # final choice must be reasoned from worker evidence

# Hard convergence budgets for direct turns and planned workers. The final hard writer gets no tools.
LEVEL_LOOP_BUDGETS: dict[str, LoopBudget] = {
    "easy": LoopBudget(max_steps=4, max_tool_calls=3, max_tool_errors=1, max_no_progress_steps=1),
    "medium": LoopBudget(max_steps=4, max_tool_calls=4, max_tool_errors=2, max_no_progress_steps=2),
    "hard": LoopBudget(max_steps=8, max_tool_calls=10, max_tool_errors=2, max_no_progress_steps=2),
}
LEAD_BUDGET = LoopBudget(max_steps=8, max_tool_calls=10, max_tool_errors=2, max_no_progress_steps=2)
WORKER_BUDGET = LoopBudget(max_steps=8, max_tool_calls=10, max_tool_errors=2, max_no_progress_steps=2)
# Compatibility for callers that display the old setting.
LEVEL_STEPS: dict[str, int] = {level: budget.max_steps or 1 for level, budget in LEVEL_LOOP_BUDGETS.items()}

COMPONENTS = frozenset({
    "kpi_tile", "status_badge", "trend_line", "bar_chart", "stacked_bar",
    "timeline", "insight_card", "data_gap_notice",
})
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)*")

_PROMPTS = Path(__file__).parent.parent / "prompts" / "specialists"


def agent_prompt(name: str) -> str:
    """An agent's own system prompt: its domain prompt file, or the shared ROLE."""
    if not SUBAGENTS.get(name).prompt_file:
        return ROLE
    text = (_PROMPTS / f"{name}.md").read_text(encoding="utf-8").rstrip("\n")
    if name in SPECIALISTS:   # the domain specialists share the same analysis tools
        text += "\n\n" + SPECIALIST_METHOD
    return text


def system_prompt(level: str | None, prompt: str, *sections: str,
                  include_analysis: bool = True) -> SystemPromptAssembly:
    """Level first (how much to do), then the role's own prompt, the safety rules and any
    further sections (a task contract, the multiple-choice rule, the clock)."""
    sp = SystemPromptAssembly()
    for order, text in enumerate(((LEVELS[level] if level else ""), prompt, SAFETY,
                                  (ANALYSIS if include_analysis else ""), *sections)):
        if text:
            sp.register_section(f"s{order}", order, text)
    return sp


# (tools, node id or None, permitted metrics) -> a registry with exactly those tools (runner.make_registry)
MakeRegistry = Callable[[tuple[str, ...], "str | None", "tuple[str, ...] | None"], ToolRegistry]


async def run_agent(name: str, level: str | None, message: str, llm: LlmCallable, make_registry: MakeRegistry,
                    *sections: str, node_id: str | None = None, session: SessionLog | None = None) -> SubagentResult:
    """Run agent `name` on the engine core at `level`: its spec gives its prompt, tools and metric
    scope; `message` is its input (the user's request, or a task of the plan); `sections` are added
    to its system prompt. With `node_id` its tools write only under work/<node_id>/; with `session`
    its events go into that log instead of a new one."""
    spec = SUBAGENTS.get(name)
    budget = replace(LEVEL_LOOP_BUDGETS[level] if level else WORKER_BUDGET,
                     max_context_tokens=getattr(llm, "context_window", None))
    return await run_subagent(message, llm, registry=make_registry(spec.tools, node_id, spec.metrics),
                              system_prompt=system_prompt(level, agent_prompt(name), *sections),
                              loop_budget=budget, session=session)


def planner_catalog(literature_search: bool = True) -> dict[str, str]:
    """The agents the planner is told about: name -> role. dashboard_agent stays supported but
    unadvertised (plans answer the request, not build a report); general_agent is never planned;
    without internet access (literature_search=False) evidence_agent is left out too."""
    return {
        item["name"]: item["role"]
        for item in SUBAGENTS.render_structured(
            view="planner", literature_search=literature_search,
        )
    }


def plannable(literature_search: bool = True) -> list[str]:
    """Agents a plan may use: every agent with a role (dashboard included), evidence only online."""
    return list(SUBAGENTS.list(view="plan", literature_search=literature_search))


def catalog_text(literature_search: bool = True) -> str:
    """Compact planner-facing Markdown: capabilities only, never tool or metric identifiers."""
    return SUBAGENTS.render_markdown(view="planner", literature_search=literature_search)


def tools_called(events: Collection[Any]) -> list[str]:
    """Names of the tools an agent called, in order."""
    return [e.name for e in events if e.type == "tool/call"]


def _text_of(message: dict[str, Any] | None) -> str:
    content = (message or {}).get("content")
    if isinstance(content, str):
        return content
    return "\n".join(str(b.get("text", "")) for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def trace_of(events: Collection[Any], limit: int = 1500) -> list[dict[str, Any]]:
    """A compact, ordered record of one agent run for later analysis: each tool call with its arguments, what
    the tool returned (or its error), what the model said, and why the loop ended."""
    out: list[dict[str, Any]] = []
    for e in events:
        if e.type == "tool/call":
            out.append({"call": e.name, "args": e.arguments[:limit]})
        elif e.type == "tool/result":
            item: dict[str, Any] = {"result": _text_of(e.message)[:limit]}
            if e.error:
                item["error"] = str(e.error)[:limit]
            out.append(item)
        elif e.type == "assistant/message" and (said := _text_of(getattr(e, "message", None)).strip()):
            out.append({"say": said[:limit]})
        elif e.type == "turn/end":
            out.append({"end": getattr(e.reason, "kind", str(e.reason))})
    return out


def last_json_object(text: str, required_key: str) -> dict[str, Any]:
    """The last bare or fenced JSON object in `text` that has `required_key`."""
    decoder = json.JSONDecoder()
    for index in range(len(text) - 1, -1, -1):
        if text[index] != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and required_key in value:
            return value
    raise ValueError(f"reply has no JSON object with {required_key!r}")


def _text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return value.strip()


_MISSING = re.compile(r"^\s*[-*]?\s*\**missing\**\s*:\s*(.*)$", re.I)
_ARTIFACT = re.compile(r"^\s*[-*]?\s*\**artifacts?\**\s*:\s*(\S+)\s*$", re.I)
_SECTION = re.compile(r"^\s*[-*#]*\s*\**(conclusion|evidence)\**\s*:\s*(.*)$", re.I)
_EMPTY_VALUE = re.compile(r"^\s*(none|nothing|n/a|-|—)(\W|$)", re.I)


def parse_worker_reply(reply: str) -> dict[str, Any]:
    """A worker's free-text reply -> {status, report, conclusion, evidence, missing, artifacts}.
    `CONCLUSION:` and `EVIDENCE:` lines (each may continue on the following lines) give the
    short answer to the task's question; `Missing: ...` lines list contract items it could not
    deliver ("Missing: none ..." means nothing is missing), `Artifact: path` files it made; the
    rest is its working. The status is derived: a report and nothing missing = complete,
    both = partial, only missing items = unavailable."""
    report, missing, artifacts = [], [], []
    sections: dict[str, list[str]] = {"conclusion": [], "evidence": []}
    current = None
    for line in reply.strip().splitlines():
        if m := _MISSING.match(line):
            item = m.group(1).strip()
            # "none ...", "nothing", "n/a", "no missing items" mean nothing is missing; "No HRV records" is an item
            if item and not re.match(r"^\s*(none|nothing|n/a|-|—)(\W|$)|^\s*no (missing|items?|gaps?)\b", item, re.I):
                missing.append(item)
            current = None
        elif m := _ARTIFACT.match(line):
            item = m.group(1)
            if not _EMPTY_VALUE.match(item):
                artifacts.append(item)
            current = None
        elif m := _SECTION.match(line):
            current = m.group(1).lower()
            if m.group(2).strip():
                sections[current].append(m.group(2).strip())
        elif current and line.strip():
            sections[current].append(line.strip())
        else:
            current = None if not line.strip() and current == "conclusion" else current
            report.append(line)
    conclusion, evidence = " ".join(sections["conclusion"]), "\n".join(sections["evidence"])
    text = "\n".join(report).strip()
    if conclusion:   # the short answer leads the report
        text = "\n".join(x for x in (f"CONCLUSION: {conclusion}", f"EVIDENCE: {evidence}" if evidence else "", text) if x)
    if not text and not missing:
        raise ValueError("empty reply: give your CONCLUSION, or list under Missing: why nothing could be delivered")
    status = "unavailable" if not text else "partial" if missing else "complete"
    return {"status": status, "report": text, "conclusion": conclusion, "evidence": evidence,
            "missing": missing, "artifacts": artifacts}


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
    return json.dumps(content, ensure_ascii=False, default=str)


def tool_facts(events: list[Any], clip: int = 600) -> tuple[list[dict[str, Any]], str]:
    """The tool results a worker received, as fact-table entries (code-made, so their
    numbers are exactly what the tools computed) and as one text, the source the writer's
    numbers are checked against. A result with a top-level numeric `value` or `mean` also
    gets `value` / `unit`, so it can feed a KPI tile."""
    calls = {e.call_id: (e.name, e.arguments) for e in events if e.type == "tool/call"}
    facts, texts = [], []
    for e in events:
        if e.type != "tool/result" or e.message.get("is_error"):
            continue
        name, args = calls.get(e.message.get("tool_call_id"), ("tool", ""))
        text = _content_text(e.message.get("content"))
        texts.append(text)
        fact: dict[str, Any] = {"id": f"t{len(facts) + 1}", "statement": f"{name} {args}".strip(),
                                "result": text if len(text) <= clip else text[:clip] + " …", "unit": "", "scope": name}
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict):
            num = next((data[k] for k in ("value", "mean") if isinstance(data.get(k), (int, float))
                        and not isinstance(data.get(k), bool)), None)
            if num is not None:
                fact["value"], fact["unit"] = num, str(data.get("unit") or "")
        facts.append(fact)
    return facts, "\n".join(texts)


def fact_catalog(facts: dict[str, dict[str, Any]]) -> dict[str, dict[str, str]]:
    """What the dashboard agent may see of each fact: labels and shape, never values."""
    return {
        ref: {"statement": f["statement"], "unit": f["unit"], "scope": f["scope"],
              "kind": "series" if "series" in f else "intervals" if "intervals" in f
              else "scalar" if "value" in f else "label"}
        for ref, f in facts.items()
    }


def validate_dashboard_spec(
    raw: Any,
    facts: dict[str, dict[str, Any]],
    gaps: dict[str, list[str]],
) -> dict[str, Any]:
    """Allow only known components and references to verified data or gaps."""
    if not isinstance(raw, dict) or not isinstance(raw.get("components"), list):
        raise ValueError("dashboard must contain a components list")
    components = raw["components"]
    if not 1 <= len(components) <= 16:
        raise ValueError("dashboard must contain 1-16 components")
    clean: list[dict[str, Any]] = []
    for item in components:
        if not isinstance(item, dict) or item.get("type") not in COMPONENTS:
            raise ValueError("unknown dashboard component")
        kind = item["type"]
        title = _text(item.get("title"), "dashboard title")
        if len(title) > 80 or _NUMBER.search(title):
            raise ValueError("dashboard title is too long or contains numeric text")
        data_refs, gap_refs = item.get("data_refs", []), item.get("gap_refs", [])
        if not isinstance(data_refs, list) or not isinstance(gap_refs, list):
            raise ValueError("dashboard refs must be lists")
        if any(not isinstance(ref, str) or ref not in facts for ref in data_refs):
            raise ValueError("unknown data_ref")
        if any(not isinstance(ref, str) or ref not in gaps for ref in gap_refs):
            raise ValueError("unknown gap_ref")
        if kind == "data_gap_notice":
            if not gap_refs or data_refs:
                raise ValueError("data_gap_notice requires only gap_refs")
        elif not data_refs or gap_refs:
            raise ValueError(f"{kind} requires only data_refs")
        if kind in ("kpi_tile", "status_badge") and any("value" not in facts[ref] for ref in data_refs):
            raise ValueError(f"{kind} requires scalar data_ref")
        if kind in ("trend_line", "bar_chart", "stacked_bar") and any(
            "series" not in facts[ref] for ref in data_refs
        ):
            raise ValueError(f"{kind} requires series data_ref")
        if kind == "timeline" and any("intervals" not in facts[ref] for ref in data_refs):
            raise ValueError("timeline requires interval data_ref")
        clean.append({"type": kind, "title": title, "data_refs": data_refs, "gap_refs": gap_refs})
    return {"components": clean}
