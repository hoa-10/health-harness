"""In-process subagent delegation for dsh_py.

Derived from packages/subagent/subagent-in-process-driver/src/index.ts (the
shared driver for in-process one-shot subagent providers). The full
`subagent` package family in the TypeScript source is over 7,000 lines
spanning out-of-process bridges (ACP, Claude Code, Codex), continuation
(multi-turn resumable children), structured-output capture, and
persona/toolFilter composition. This port keeps only the one concept that
carries the actual "multi-agent" capability: a parent spawns an independent
CHILD agent for a single self-contained task, drives it to completion, and
reads back its final answer plus a closed stop-reason vocabulary. See
PYTHON_PORT_PLAN.md's Milestone 6 scope notes for what is deliberately left
out (continuation, ACP/out-of-process bridges, persona composition).
"""

from __future__ import annotations
import asyncio
from dataclasses import dataclass
from typing import Literal

from dsh_py.engine.agent.loop import LlmCallable, LoopBudget, ReactLoopAgent
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.system_prompt import SystemPromptAssembly
from dsh_py.engine.tools.registry import ToolRegistry

# Mirrors packages/subagent/subagent/src/types.ts's SubagentStopReason: the
# seam's closed terminal vocabulary, distinct from (and mapped from) the
# session's own TurnEndReason.
SubagentStopReason = Literal["completed", "max-tokens", "aborted", "refusal", "error"]

# A subagent chain may only delegate this many levels deep before further
# delegation is refused. Mirrors the intent of assertSubagentMaxDepth
# (packages/subagent/subagent/src/depth.ts) at a fixed default: dsh_py has no
# per-deployment config plane yet to make this a tunable Config field.
DEFAULT_MAX_SUBAGENT_DEPTH = 4


class SubagentDepthExceededError(RuntimeError):
    """Raised when starting a subagent would reach or exceed max_depth."""


@dataclass(frozen=True)
class SubagentResult:
    """Settled outcome of one in-process subagent run."""

    output: str
    stop_reason: SubagentStopReason
    session: SessionLog | None = None   # the child's event log (its tool calls and results)


def _to_stop_reason(turn_end_kind: str | None) -> SubagentStopReason:
    """Map one TurnEndReason.kind to the subagent seam's closed vocabulary.

    Mirrors toStopReason() in subagent-in-process-driver/index.ts exactly:
    'completed' -> completed, 'max-tokens' -> max-tokens, 'aborted' ->
    aborted, 'blocked' -> 'refusal' (a pre-step rejection discarded the
    claimed prompt: the task was declined, the caller must not read the run
    as done). Everything else -- 'error', 'interrupted', or no turn/end at
    all (e.g. the child crashed before logging one) -- maps to 'error', the
    same fail-safe default the original uses for its `default:` branch.
    """
    return {
        "completed": "completed",
        "max-tokens": "max-tokens",
        "aborted": "aborted",
        "blocked": "refusal",
    }.get(turn_end_kind or "", "error")


def final_assistant_output(session: SessionLog) -> str:
    """The child's LAST assistant/message text, or "" if it produced none.

    Mirrors finalAssistantOutput(): the seam's canonical selection rule picks
    the last assistant message on the surface, so a partial answer survives
    cancellation or truncation instead of being discarded outright.
    """
    for event in reversed(session.events):
        if event.type == "assistant/message":
            content = event.message.get("content", [])
            texts = [
                block["text"]
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            return "\n".join(texts)
    return ""


async def run_subagent(
    prompt: str,
    llm: LlmCallable,
    *,
    registry: ToolRegistry | None = None,
    system_prompt: SystemPromptAssembly | None = None,
    max_parallel_tool_calls: int = 4,
    signal: asyncio.Event | None = None,
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_SUBAGENT_DEPTH,
    max_steps: int | None = None,
    loop_budget: LoopBudget | None = None,
    session: SessionLog | None = None,   # log the child into this session instead of a new one
) -> SubagentResult:
    if depth >= max_depth:
        raise SubagentDepthExceededError(
            f"subagent delegation depth {depth} would reach or exceed max_depth={max_depth}"
        )

    child_session = session if session is not None else SessionLog()
    child_agent = ReactLoopAgent(
        session=child_session,
        registry=registry or ToolRegistry(),
        llm=llm,
        system_prompt=system_prompt,
        max_parallel_tool_calls=max_parallel_tool_calls,
        max_steps=max_steps,
        loop_budget=loop_budget,
    )

    # Cancelling the parent's signal cancels the child (the original's
    # `signal.addEventListener('abort', onAbort)`). The watcher task is
    # cancelled itself once the child settles either way.
    watcher: asyncio.Task[None] | None = None
    if signal is not None:
        if signal.is_set():
            child_agent.cancel("parent")
        else:
            async def _propagate_cancel() -> None:
                await signal.wait()
                child_agent.cancel("parent")

            watcher = asyncio.create_task(_propagate_cancel())

    try:
        child_agent.followup(prompt)
        await child_agent.kick()
    except Exception as e:  # noqa: BLE001 - surfaced as an 'error' stop reason, not swallowed
        return SubagentResult(output=f"Error: {e}", stop_reason="error", session=child_session)
    finally:
        if watcher is not None:
            watcher.cancel()

    turn_end_kind: str | None = None
    for event in reversed(child_session.events):
        if event.type == "turn/end":
            turn_end_kind = event.reason.kind
            break

    return SubagentResult(
        output=final_assistant_output(child_session),
        stop_reason=_to_stop_reason(turn_end_kind),
        session=child_session,
    )
