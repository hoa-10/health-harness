"""Tiered task runner: Jev routes the task, then the matching path runs it.

    # local Qwen (llama-server) for the models; Jev via OpenRouter if OPENROUTER_API_KEY is set
    result = await run_task("Hôm nay tôi đi bao nhiêu bước?\n<data người dùng dán>", provider=local_qwen())
    # or everything on OpenRouter
    result = await run_task("<câu hỏi và dữ liệu người dùng dán>", provider=openrouter())
    print(result.tier, result.answer)

The tier is the effort level; its prompt opens the system prompt of every agent that runs:
  easy         -> general_agent alone, a quick tool-using lookup
  medium, hard -> the planned pipeline (dsh_py/orchestration/planned.py): the planner picks an agent per
                  task from the catalog (activity / sleep / cardio / correlation / clinical / code / evidence),
                  each runs on the engine core at that level, the planner decides the answer
Every path writes into one RunState (dsh_py/state.py).
"""

from __future__ import annotations
import asyncio
import os
import re
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Collection

from dsh_py import prompts as health_prompts
from dsh_py.orchestration import agents as health_agents
from dsh_py.engine.agent.subagent import final_assistant_output
from dsh_py.orchestration.planned import RunConfig, run_planned
from dsh_py.engine.infra.fs import LocalFileSystem
from dsh_py.engine.infra.fs.fs_sandbox import SandboxedFileSystem
from dsh_py.engine.infra.sandbox import SandboxMode, SandboxPolicy
from dsh_py.engine.infra.shell import LocalShellExecutor
from dsh_py.engine.infra.shell.shell_sandbox import SandboxedShellExecutor
from dsh_py.llm.providers import (  # noqa: F401 - re-exported for callers
    LlmProvider,
    ResilientLlmClient,
    local_qwen,
    make_llm,
    nine_router,
    openrouter,
    provider_by_name,
)
from dsh_py.orchestration.router import RouteDecision, Tier, classify_task
from dsh_py.engine.session.log import SessionLog
from dsh_py.state import Budget, NodeState, RunInput, RunState, timeout
from dsh_py.engine.tools import ToolRegistry
from dsh_py.engine.tools.bash_tool import create_bash_tool
from dsh_py.engine.tools.fs_tool import create_edit_file_tool, create_read_file_tool, create_write_file_tool
from dsh_py.wearable import ALL_METRICS, WEARABLE_TOOLS, compact_input, create_wearable_tools, parse_wearable_input, routing_state

# Every tool the runner can build: the wearable groups A-F plus the generic file/shell
# tools. An agent gets exactly the subset its registry contract declares.
BUILTIN_TOOLS: tuple[str, ...] = ("bash", "read_file", "write_file", "edit_file")
TOOL_NAMES: tuple[str, ...] = (*WEARABLE_TOOLS, *BUILTIN_TOOLS)
_ANSWER = re.compile(r"Answer:\s*\**\s*\(?([A-J])\b")


@dataclass
class TaskResult:
    state: RunState               # the run's single shared state (dsh_py/state.py)
    session: SessionLog           # full event log, route/decision first

    @property
    def tier(self) -> Tier:
        return self.state.input.tier

    @property
    def decision(self) -> dict:
        return self.state.input.decision

    @property
    def answer(self) -> str:
        return self.state.answer

    @property
    def error(self) -> str | None:
        return self.state.failure

    @property
    def turn_end(self) -> str | None:
        """TurnEndReason.kind of the last agent turn."""
        return next((ev.reason.kind for ev in reversed(self.session.events) if ev.type == "turn/end"), None)


async def run_task(
    task: str,
    *,
    provider: LlmProvider,
    jev_api_key: str | None = None,
    tier: Tier | None = None,
    workspace: str | os.PathLike[str] | None = None,
    sandbox: SandboxMode = "workspace-write",
    config: RunConfig | None = None,
    python_dir: str | None = None,
    include_raw_data: bool = False,
    use_jev: bool = True,
    now: datetime | None = None,
    data_window: bool = True,
    output_format: str = "",
) -> TaskResult:
    """`now` sets the agent's clock (default: the machine's), e.g. the `today` of a benchmark question.
    data_window=False describes the daily records without the 28-day analysis window (questions about any
    period). `output_format` is added to the prompt of whatever writes the final answer (an output contract)."""

    if not task.strip():
        raise ValueError("task is empty")
    # The executor model never routes. `use_jev=True` prefers Jev and falls back
    # to configured Laya; `use_jev=False` explicitly selects local Laya.
    jev_key: str | None = None
    if use_jev:
        jev_key = jev_api_key or os.environ.get("OPENROUTER_API_KEY")
    if not jev_key and os.environ.get("LAYA_MODEL_PATH"):
        jev_key = "laya"
    if tier is None and not jev_key:
        raise ValueError(
            "routing requires Jev (OPENROUTER_API_KEY) or Laya (LAYA_MODEL_PATH); "
            "the executor LLM is not allowed to select its own tier"
        )
    python_dir = python_dir or os.environ.get("DSH_PYTHON_DIR")
    shell_env: dict[str, str] = {}
    if python_dir:
        if not (Path(python_dir) / ("python.exe" if os.name == "nt" else "python")).exists():
            raise ValueError(f"python_dir {python_dir!r} has no python executable")
        shell_env["PATH"] = os.pathsep.join([python_dir, str(Path(python_dir) / "Scripts"), os.environ.get("PATH", "")])

    cfg = config or RunConfig()
    root = Path(workspace or os.getcwd()).resolve()
    session = SessionLog()
    budget = Budget(max_llm_calls=cfg.max_llm_calls, max_seconds=cfg.max_seconds)
    fallback_providers = [local_qwen()] if cfg.provider_fallback_enabled and provider.name == "9router" else []
    llm_client = ResilientLlmClient(
        [provider, *fallback_providers],
        event_sink=lambda event: session.append("llm/attempt", event),
    )

    def role_llm(role: str):
        return llm_client.for_role(role)

    bundle = parse_wearable_input(task)
    model_input = compact_input(task, bundle, data_window) if bundle is not None and not include_raw_data else task

    # 1. Route: Jev classifies the task before anything else runs (question + options only:
    #    the raw records would overflow its 32k context and say nothing about difficulty).
    if tier:
        decision = RouteDecision(tier=tier, forced=True)
    elif jev_key:
        decision = await classify_task(routing_state(bundle) if bundle is not None else task, jev_key)
        if decision.error:
            raise RuntimeError(f"routing failed: {decision.error}")
    session.append("route/decision", asdict(decision))
    tier = decision.tier
    state = RunState(
        input=RunInput(task=task, clock=health_prompts.clock_note(now), workspace=str(root), decision=asdict(decision),
                       model_input=model_input, data=bundle, output_format=output_format),
        budget=budget,
    )

    policy = SandboxPolicy(mode=sandbox, workspace_root=root)

    def make_registry(tools: Collection[str], node_id: str | None = None,
                      metrics: Collection[str] | None = None) -> ToolRegistry:
        """A fresh registry with exactly `tools`, whose metric tools accept only
        `metrics` (default: all). With `node_id` the tools run under that node's own
        sandbox: read the whole workspace, write only under work/<node_id>/ (narrowed
        from the run's policy, never wider)."""
        unknown = sorted(set(tools) - set(TOOL_NAMES))
        if unknown:
            raise ValueError(f"unknown tools {unknown}; known: {list(TOOL_NAMES)}")
        work_dir = root / "work" / (node_id or "main")
        node_policy = policy.narrowed([work_dir]) if node_id is not None else policy
        if policy.mode != "read-only" and (node_id or any(t in ("run_python", "make_chart") for t in tools)):
            work_dir.mkdir(parents=True, exist_ok=True)
        fs = SandboxedFileSystem(LocalFileSystem(str(root)), node_policy)
        # ponytail: the shell sandbox only confines cwd + a denylist; a spawned
        # process can still write wherever the OS user can (see infra/sandbox/policy.py).
        shell = SandboxedShellExecutor(LocalShellExecutor(str(root), env=shell_env), node_policy)
        builtin = {
            "bash": lambda: create_bash_tool(shell),
            "read_file": lambda: create_read_file_tool(fs),
            "write_file": lambda: create_write_file_tool(fs),
            "edit_file": lambda: create_edit_file_tool(fs),
        }
        registry = ToolRegistry()
        for name in tools:
            if name in builtin:
                registry.register(builtin[name]())
        wearable = [t for t in tools if t in WEARABLE_TOOLS]
        for definition in create_wearable_tools(bundle, wearable, metrics or ALL_METRICS,
                                                fs=fs, shell=shell, work_dir=work_dir):
            registry.register(definition)
        return registry

    # 2a. Medium / hard: planner -> task DAG (agent chosen per task, run at this level) -> decision, all in `state`.
    if tier in ("medium", "hard"):
        await run_planned(
            state,
            level=tier,
            session=session,
            jev_api_key=jev_key,
            planner_llm=role_llm(tier),
            node_llm=role_llm("node"),
            writer_llm=role_llm(tier),
            make_registry=make_registry,
            # Never send more concurrent requests than the backend serves (llama-server -np 1).
            config=replace(cfg, max_parallel=min(cfg.max_parallel, provider.max_parallel)),
        )
        state.choice = _choice(state)
        return TaskResult(state=state, session=session)

    # 2b. Easy: general_agent alone, on the engine core at the easy level, logged into the run's session.
    ns = state.nodes["answer"] = NodeState("answer", health_agents.GENERAL, bundle.question if bundle else task,
                                           status="running", attempts=1, started_at=time.time())
    sections = (health_prompts.MULTIPLE_CHOICE if bundle is not None and bundle.options else "", output_format,
                state.input.clock)
    try:
        async with timeout(budget.remaining_seconds()):
            res = await health_agents.run_agent(health_agents.GENERAL, "easy", model_input,
                                                budget.wrap(role_llm("easy")), make_registry, *sections,
                                                session=session)
        if res.stop_reason == "error":   # e.g. budget exhausted, provider/auth error
            state.failure = res.output
    except TimeoutError:
        state.failure = f"time budget exhausted ({budget.max_seconds:.0f}s)"
    state.answer = final_assistant_output(session)
    ns.tools = health_agents.tools_called(session.events)
    ns.status, ns.finished_at = ("done" if state.ok else "failed"), time.time()
    if not state.ok:
        ns.problems = [state.failure or "empty answer"]
    state.choice = _choice(state)
    return TaskResult(state=state, session=session)


def _choice(state: RunState) -> str | None:
    """The `Answer: X` letter of a multiple-choice run, if it names a real option."""
    options = getattr(state.input.data, "options", None) or {}
    found = _ANSWER.findall(state.answer)
    return found[-1] if found and found[-1] in options else None
