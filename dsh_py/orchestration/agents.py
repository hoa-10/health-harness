"""The health subagents and how one runs.

Each agent is one AgentSpec: what the planner is told it does, its own tools and the metrics
those tools may touch (its domain is its permission); its system prompt is its file in
prompts/specialists/ when it has one, else the shared ROLE. `run_agent` runs any of them on the
engine core (engine/agent: ReactLoopAgent via run_subagent); the planned pipeline
(orchestration/planned.py) gives each task to the agent the lead chose for it.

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
from dsh_py.prompts import ANALYSIS, NODE, SAFETY
from dsh_py.wearable import ALL_METRICS, DOMAINS, GROUPS

RAW_RELATIONSHIP_TOOLS = GROUPS["G"]
# Neutral computation every analysis worker may need: a custom calculation over the daily values, and where a
# series' mean shifts (segments and means only, no label).
COMPUTE = ("run_python",)
SEGMENTS = ("change_point",)
# Neutral pattern measurements whose band, reference and k the agent sets from the question.
PATTERNS = GROUPS["H"]
# The domain agents' tools: one reader for any range, comparisons, patterns over time, and Python.
# (get_window, get_history, summarize, baseline_compare and data_coverage repeat what these return.)
DOMAIN_TOOLS = ("query_metric", "cohort_position", "compare_periods", "compare_ranges", "trend_range",
                *PATTERNS, *SEGMENTS, *COMPUTE)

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
    DOMAIN_TOOLS, DOMAINS["activity"], prompt_file=True))
SUBAGENTS.register("sleep_agent", AgentSpec(
    "Measures and compares sleep patterns, consistency, and change over time.",
    DOMAIN_TOOLS, DOMAINS["sleep"], prompt_file=True))
SUBAGENTS.register("cardio_agent", AgentSpec(
    "Measures and compares cardiovascular wearable patterns and their changes over time.",
    DOMAIN_TOOLS, DOMAINS["cardio"], prompt_file=True))
SUBAGENTS.register("correlation_agent", AgentSpec(
    "Measures relationships, agreement, and timing between recorded wearable signals.",
    ("query_metric", *RAW_RELATIONSHIP_TOOLS, "trajectory_profile", *COMPUTE), ALL_METRICS, prompt_file=True))
SUBAGENTS.register("clinical_agent", AgentSpec(
    "Interprets the supplied health context together with neutral wearable measurements, without diagnosing.",
    ("query_metric", "cohort_position", "compare_periods", "trajectory_profile", *GROUPS["I"], *COMPUTE),
    ALL_METRICS, prompt_file=True))
SUBAGENTS.register("code_agent", AgentSpec(
    "Performs bounded custom calculations or visualizations when the standard analysis workers cannot express "
    "the required computation.",
    ("run_python",), ALL_METRICS))

# Minute-level label records (SensorQA) have their own workers and catalog: the wearable catalog, and so the
# WearableQA prompts, stay exactly as they are.
SENSOR_SUBAGENTS = SubagentRegistry()
SENSOR_SUBAGENTS.register("time_use_agent", AgentSpec(
    "Measures how long the user's reported activities and contexts lasted in a given period, and compares them.",
    ("label_minutes", "labels_at", "run_python"), ()))
SENSOR_SUBAGENTS.register("timeline_agent", AgentSpec(
    "Measures when the user's reported activities and contexts happened: their runs, start and end times, order "
    "and longest stretches.",
    ("label_segments", "labels_at", "run_python"), ()))

# Per-minute records of the user's own device (dsh_py/live): the deployed chat.
LIVE_SUBAGENTS = SubagentRegistry()
LIVE_SUBAGENTS.register("heart_agent", AgentSpec(
    "Measures heart rate, heart-rate variability and the stress index per minute, at rest and during activities, "
    "and how they changed.",
    ("minute_stats", "minute_compare", "minute_series", "activity_timeline"), (), prompt_file=True))
LIVE_SUBAGENTS.register("movement_agent", AgentSpec(
    "Measures what the user was doing and for how long, movement intensity, energy use and detected falls.",
    ("activity_timeline", "minute_stats", "minute_compare", "minute_series"), (), prompt_file=True))
CATALOGS = {"wearable": SUBAGENTS, "sensor": SENSOR_SUBAGENTS, "live": LIVE_SUBAGENTS}

# Read-only compatibility mapping for external callers while the registry is
# the canonical API.
AGENTS = SUBAGENTS.mapping
SPECIALISTS = ("activity_agent", "sleep_agent", "cardio_agent")   # the domain agents (same tools, own metrics)

# Hard convergence budget for delegated workers. A tool error usually names its fix (a wrong metric id lists the
# right ones), so a few are allowed; a repeated call is answered from the run's tool cache, not blocked.
WORKER_BUDGET = LoopBudget(max_steps=8, max_tool_calls=10, max_tool_errors=4, max_no_progress_steps=3,
                           block_repeated_tool_calls=False)

_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)*")

_PROMPTS = Path(__file__).parent.parent / "prompts" / "specialists"


def worker_prompt(name: str, registry: ToolRegistry, node_id: str | None = None) -> str:
    """A worker's system prompt: its role in the run, its domain (role, metrics, its own notes file),
    the tools it was given with their descriptions, how to work, and its reply contract."""
    spec = spec_of(name)
    notes = (_PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip() if spec.prompt_file else ""
    files = (f"\n- Files you create (scripts, charts) go under work/{node_id}/."
             if node_id and {"run_python", "make_chart"} & set(spec.tools) else "")
    return NODE.substitute(
        agent=name, role=spec.role,
        metrics="every recorded metric" if not spec.metrics or set(spec.metrics) >= set(ALL_METRICS)
        else ", ".join(spec.metrics),
        notes="\n" + notes if notes else "",
        tools=", ".join(t.name for t in registry.get_available_tools()) or "(none)",   # their schemas describe them
        files=files)


def system_prompt(prompt: str, *sections: str, include_analysis: bool = True) -> SystemPromptAssembly:
    """The role's own prompt, the safety rules and any further sections (a task contract,
    the multiple-choice rule, the clock)."""
    sp = SystemPromptAssembly()
    for order, text in enumerate((prompt, SAFETY,
                                  (ANALYSIS if include_analysis else ""), *sections)):
        if text:
            sp.register_section(f"s{order}", order, text)
    return sp


# (tools, node id or None, permitted metrics) -> a registry with exactly those tools (runner.make_registry)
MakeRegistry = Callable[[tuple[str, ...], "str | None", "tuple[str, ...] | None"], ToolRegistry]


async def run_agent(name: str, message: str, llm: LlmCallable, make_registry: MakeRegistry,
                    *sections: str, node_id: str | None = None, session: SessionLog | None = None) -> SubagentResult:
    """Run agent `name` on the engine core: its spec gives its tools and metric scope, and
    `worker_prompt` its system prompt; `message` is its input (a task of the plan); `sections` are
    added to its system prompt. With `node_id` its tools write only under work/<node_id>/; with
    `session` its events go into that log instead of a new one."""
    spec = spec_of(name)
    budget = replace(WORKER_BUDGET,
                     max_context_tokens=getattr(llm, "context_window", None))
    registry = make_registry(spec.tools, node_id, spec.metrics)
    sp = SystemPromptAssembly()
    for order, text in enumerate((worker_prompt(name, registry, node_id), *sections)):
        if text:
            sp.register_section(f"s{order}", order, text)
    return await run_subagent(message, llm, registry=registry, system_prompt=sp,
                              loop_budget=budget, session=session)


def spec_of(name: str) -> AgentSpec:
    """An agent of any catalog (their names do not overlap)."""
    return next((c for c in CATALOGS.values() if name in c.mapping), SUBAGENTS).get(name)


def planner_catalog(kind: str = "wearable") -> dict[str, str]:
    """The agents the lead is told about: name -> role."""
    return {item["name"]: item["role"] for item in CATALOGS[kind].render_structured(view="planner")}


def plannable(kind: str = "wearable") -> list[str]:
    """Agents a plan may use: every agent with a role."""
    return list(CATALOGS[kind].list(view="plan"))


def catalog_text(kind: str = "wearable") -> str:
    """Compact planner-facing Markdown: capabilities only, never tool or metric identifiers."""
    return CATALOGS[kind].render_markdown(view="planner")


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
    for line in reply.strip().replace("**", "").splitlines():   # bold labels ("**Missing:** none") are still labels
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


