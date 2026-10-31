"""Task runner: Jev selects effort, then a tier-specific execution policy.

    # Qwen3.8-27B on IteraCompute; Jev routes when OPENROUTER_API_KEY is set (or pass tier=...)
    result = await run_task("Hôm nay tôi đi bao nhiêu bước?\n<data người dùng dán>", provider=iteracompute())
    # or a model served by llama-server (e.g. on the HPC)
    result = await run_task("<câu hỏi và dữ liệu người dùng dán>", provider=local_qwen())
    print(result.tier, result.answer)

Easy and medium run one bounded direct agent, with medium allowed more analysis tools. Hard uses the
planned pipeline (dsh_py/orchestration/planned.py): plan, analysis, optional verification, then
synthesis. Every policy writes into one RunState (dsh_py/state.py).
"""

from __future__ import annotations
import asyncio
import os
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Collection

from dsh_py import prompts as health_prompts
from dsh_py.orchestration import agents as health_agents
from dsh_py.orchestration.direct import run_direct
from dsh_py.orchestration.planned import RunConfig, run_planned
from dsh_py.engine.infra.fs import LocalFileSystem
from dsh_py.engine.infra.fs.fs_sandbox import SandboxedFileSystem
from dsh_py.engine.infra.sandbox import SandboxMode, SandboxPolicy
from dsh_py.engine.infra.shell import LocalShellExecutor
from dsh_py.engine.infra.shell.shell_sandbox import SandboxedShellExecutor
from dsh_py.llm.providers import (  # noqa: F401 - re-exported for callers
    LlmProvider,
    ResilientLlmClient,
    iteracompute,
    local_qwen,
    make_llm,
    provider_by_name,
)
from dsh_py.orchestration.router import RouteDecision, Tier, classify_task
from dsh_py.engine.session.log import SessionLog
from dsh_py.state import Budget, RunInput, RunState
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
    llm_client = ResilientLlmClient(
        [provider],
        event_sink=lambda event: session.append("llm/attempt", event),
    )

    def role_llm(role: str, thinking: bool = False):
        # Only the planner and the final writer think: they make the decisions; tool-calling steps and
        # direct answers run without hidden reasoning, which costs most of a thinking model's time.
        return llm_client.for_role(role, max_tokens=cfg.role_output_tokens.get(role), thinking=thinking)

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

    # 2. Routing selects an execution policy as well as effort. Small requests
    # avoid planner and writer round trips; only hard requests pay for a plan.
    if tier in {"easy", "medium"}:
        await run_direct(
            state,
            level=tier,
            session=session,
            llm=role_llm(tier),
            make_registry=make_registry,
        )
    else:
        await run_planned(
            state,
            level=tier,
            session=session,
            jev_api_key=jev_key,
            planner_llm=role_llm(tier, thinking=True),
            node_llm=role_llm("node"),
            writer_llm=role_llm(tier, thinking=True),
            verifier_llm=role_llm(tier),
            make_registry=make_registry,
            # Never send more concurrent requests than the backend serves (llama-server -np 1).
            config=replace(cfg, max_parallel=min(cfg.max_parallel, provider.max_parallel)),
        )
        if state.failure and not state.nodes:
            # No task ran (the plan itself failed): a smaller policy still answers instead of nothing.
            session.append("pipeline/step", {"stage": "plan/degraded", "data": {"failure": state.failure}})
            state.failure = None
            await run_direct(state, level="medium", session=session, llm=role_llm("medium"),
                             make_registry=make_registry)
    state.choice = _choice(state)
    if state.choice is None:
        await _complete_answer(state, session, budget.wrap(role_llm(tier)))
    return TaskResult(state=state, session=session)


ANSWER_ONLY = (
    "You turn finished analysis into a multiple-choice answer. Use only the findings given; compute nothing new. "
    "Reply with one line `Answer: <letter>`, or `Answer: none` if the findings support no option."
)


async def _complete_answer(state: RunState, session: SessionLog, llm) -> None:
    """A multiple-choice run whose analysis ended without an `Answer:` line (cut off, or a final reply that only
    announced more work) gets one short call that maps its own findings to an option. Without findings it
    stays unanswered: a guess is not an answer."""
    data = state.input.data
    options = getattr(data, "options", None) or {}
    findings = [state.answer] + [n.conclusion for n in state.nodes.values()] + [
        p for n in state.nodes.values() for p in n.problems if "max-tokens:" in p]
    findings = [f.strip() for f in findings if f and f.strip()]
    if not options or not findings:
        return
    listed = "\n".join(f"{k}. {v}" for k, v in options.items())
    user = (f"Question: {data.question}\n\nOptions:\n{listed}\n\nFindings:\n"
            + "\n\n".join(dict.fromkeys(findings)))
    try:
        response = await llm([{"role": "system", "content": ANSWER_ONLY},
                              {"role": "user", "content": [{"type": "text", "text": user}]}], [], asyncio.Event())
    except Exception as error:  # noqa: BLE001 - the run keeps its own outcome
        session.append("pipeline/step", {"stage": "answer/completed",
                                         "data": {"choice": None, "error": f"{type(error).__name__}: {error}"}})
        return
    reply = "".join(b.get("text", "") for b in response.message.get("content", []) if isinstance(b, dict))
    found = _ANSWER.findall(reply)
    choice = found[-1] if found and found[-1] in options else None
    session.append("pipeline/step", {"stage": "answer/completed", "data": {"choice": choice}})
    if choice:
        state.answer = f"{state.answer.rstrip()}\n\nAnswer: {choice}".lstrip()
        state.choice = choice


def _choice(state: RunState) -> str | None:
    """The `Answer: X` letter of a multiple-choice run, if it names a real option."""
    options = getattr(state.input.data, "options", None) or {}
    found = _ANSWER.findall(state.answer)
    return found[-1] if found and found[-1] in options else None
