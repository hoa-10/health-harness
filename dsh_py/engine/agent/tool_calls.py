"""Tool call scheduler for assistant turn steps in dsh_py.

Derived from packages/core/agent-loop/src/tool-calls.ts.
Schedules tool calls emitted by the assistant model:
- Exclusive calls form barriers.
- Parallel calls use a bounded rolling pool (max_parallel_tool_calls).
- Results and context are committed strictly in model order.
- Cancellation and abort drain started calls and synthesize ABORTED_BEFORE_DISPATCH for unstarted calls.
- Internal scheduler failures abort cleanly without fabricating synthetic results.
"""

from __future__ import annotations
import asyncio
from dataclasses import dataclass
import json
import time
from typing import Any, Callable, Sequence
from pydantic import BaseModel

from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.tools.pipeline import (
    TOOL_ABORTED_BEFORE_DISPATCH,
    ToolErrorInfo,
    ToolExecutionFailure,
    ToolExecutionInput,
    ToolExecutionResult,
    ToolFailure,
    ToolNotFoundError,
)
from dsh_py.engine.tools.registry import PreparedExecution, ToolRegistry
from dsh_py.engine.tools.schema import ToolDefinition, ToolRunContext


RETRYABLE_TOOL_ERROR_CODES = frozenset({
    "UNKNOWN_TOOL", "INVALID_ARGUMENTS", "TOOL_TIMEOUT", "TOOL_ERROR",
})


@dataclass
class ToolCallBlock:
    """Raw tool call from model response."""
    id: str
    name: str
    arguments: str  # Raw JSON string


@dataclass
class PlannedCall:
    """Prepared call ready for scheduling."""
    block: ToolCallBlock
    exec: ToolExecutionInput


@dataclass
class Slot:
    """Settled dispatch awaiting model-order finalization."""
    context: ToolRunContext
    tool: ToolDefinition | None
    result: ToolExecutionResult
    needs_post: bool = False


@dataclass
class GroupOutcome:
    """Outcome of running one group (parallel pool or exclusive barrier)."""
    consumed: int
    aborted: bool
    concluded: bool


def parse_arguments(raw: str) -> Any:
    """Parse model arguments, mapping empty to {} and preserving invalid JSON
    as the exact raw string (matching tool-calls.ts's `parseArguments`).

    Deliberately does NOT wrap the result: a non-object valid JSON value (an
    array, a bare number, ...) or an invalid-JSON raw string are both passed
    through unchanged so a tool's own argument validation reports the real
    shape mismatch ("expected object, got string/array/...") instead of a
    synthetic wrapper key nothing downstream expects.
    """
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception:
        return raw


def append_tool_call(
    session: SessionLog,
    turn: int,
    step: int,
    block: ToolCallBlock,
) -> int:
    """Append a started call event and return its seq number."""
    event = session.append(
        "tool/call",
        {
            "turn": turn,
            "step": step,
            "call_id": block.id,
            "name": block.name,
            "arguments": block.arguments,
        },
    )
    return event.seq


def append_tool_result(
    session: SessionLog,
    turn: int,
    step: int,
    block: ToolCallBlock,
    result: ToolExecutionResult,
    call_seq: int,
    available_tools: Sequence[str] = (),
) -> None:
    """Append a model-ordered result linked to its call event."""
    content = result.content
    if result.is_error:
        code = result.error.info.code if result.error.info else "TOOL_ERROR"
        retryable = code in RETRYABLE_TOOL_ERROR_CODES
        if code == "UNKNOWN_TOOL":
            summary = f"Unknown tool: {block.name}"
        else:
            summary = result.error.message
        alternatives = [name for name in available_tools if name != block.name]
        observation = {
            "status": "error" if retryable else "terminal",
            "code": code,
            "retryable": retryable,
            "failed_tool": block.name,
            "summary": summary,
            "required_action": ("analyze_and_choose_alternative" if retryable else "return_conclusion"),
            "recovery": ({
                "do_not_repeat_exact_call": True,
                "available_tools": alternatives,
                "instruction": (
                    "Analyze the failure, then choose a different suitable tool or correct the arguments. "
                    "Do not repeat the same tool call."
                ),
            } if retryable else None),
            "next_actions": (["Analyze the failure and try one supported alternative."] if retryable
                             else ["Do not retry this operation; return the best supported conclusion."]),
            "artifacts": [],
        }
        content = [{"type": "text", "text": json.dumps(observation, ensure_ascii=False)}]
    message = {
        "role": "tool",
        "tool_call_id": block.id,
        "content": content,
        "is_error": result.is_error,
    }
    data: dict[str, Any] = {
        "turn": turn,
        "step": step,
        "message": message,
    }
    if result.is_error and result.error.info:
        data["error"] = result.error.info.model_dump()
    if result.meta is not None:
        data["meta"] = result.meta

    session.append("tool/result", data, surface_op="append")


def append_skipped_tool_call(
    session: SessionLog,
    turn: int,
    step: int,
    block: ToolCallBlock,
) -> None:
    """Append durable call/result pair for a call skipped due to cancellation."""
    call_seq = append_tool_call(session, turn, step, block)
    skipped_result = ToolExecutionFailure(
        error=ToolFailure(
            message="Tool execution was cancelled before dispatch",
            info=ToolErrorInfo(
                name="AbortError",
                code=TOOL_ABORTED_BEFORE_DISPATCH,
                reason="cancelled before tool body started",
            ),
        ),
        content=[{"type": "text", "text": "Error: Tool execution cancelled before dispatch."}],
    )
    append_tool_result(session, turn, step, block, skipped_result, call_seq)


async def run_group(
    session: SessionLog,
    turn: int,
    step: int,
    group: list[PlannedCall],
    mode: str,
    signal: asyncio.Event,
    accept_context: Callable[[dict[str, Any]], None],
    registry: ToolRegistry,
    max_parallel_tool_calls: int,
) -> GroupOutcome:
    """Run one exclusive barrier or parallel pool."""
    group_started = time.perf_counter()
    slots: list[Slot | None] = [None] * len(group)
    call_seqs: list[int | None] = [None] * len(group)
    next_to_start = 0
    committed = 0
    started = 0
    aborted = signal.is_set()
    concluded = False
    scheduler_failure: BaseException | None = None
    available_tools = tuple(schema.name for schema in registry.get_available_tools())

    def throw_scheduler_failure() -> None:
        nonlocal scheduler_failure
        if scheduler_failure is not None:
            raise scheduler_failure

    async def commit_ready() -> None:
        nonlocal committed, concluded, aborted
        while committed < len(group):
            slot = slots[committed]
            if slot is None:
                break
            call = group[committed]
            call_seq = call_seqs[committed]
            assert call_seq is not None

            if slot.needs_post and slot.tool is not None:
                result = await registry.finalize(slot.context, slot.tool, slot.result)
            else:
                result = slot.result

            append_tool_result(
                session, turn, step, call.block, result, call_seq,
                available_tools=available_tools,
            )

            for ctx_item in result.additional_contexts:
                accept_context(ctx_item)

            # concludes_turn only marks the OUTCOME for the caller (the agent
            # loop stops starting a NEW step after this one) — it must not
            # abort sibling calls still pending in the SAME model-requested
            # batch. Matches tool-calls.ts: `concluded ||= result.concludesTurn`
            # never touches the scheduler's own abort/drain state.
            if result.concludes_turn:
                concluded = True

            committed += 1

    in_flight: dict[int, asyncio.Task[int]] = {}

    async def start_call(index: int) -> None:
        nonlocal started, scheduler_failure
        call = group[index]
        # Invariant 1: tool/call is logged ONLY when execution starts!
        call_seqs[index] = append_tool_call(session, turn, step, call.block)
        started += 1

        try:
            prepared = await registry.prepare(call.exec)
        except ToolNotFoundError as e:
            # Model requested unknown tool: commit as a tool execution error (UNKNOWN_TOOL)
            slots[index] = Slot(
                context=ToolRunContext(
                    call_id=call.block.id,
                    name=call.block.name,
                    arguments=call.exec.arguments,
                    agent=call.exec.agent,
                    signal=call.exec.signal,
                ),
                tool=None,
                result=ToolExecutionFailure(
                    error=ToolFailure(
                        message=str(e),
                        info=ToolErrorInfo(name="ToolNotFoundError", code="UNKNOWN_TOOL", reason=str(e)),
                    ),
                    content=[{"type": "text", "text": f"Error: {e}"}],
                ),
                needs_post=False,
            )
            return
        except Exception as ex:
            scheduler_failure = scheduler_failure or ex
            return

        if prepared.kind == "dispatch":
            async def run_dispatch(p_ctx: ToolRunContext, p_tool: ToolDefinition, idx: int) -> int:
                nonlocal scheduler_failure
                dispatch_started = time.perf_counter()
                try:
                    res = await registry.dispatch(p_ctx, p_tool)
                    existing_meta = dict(res.meta) if isinstance(res.meta, dict) else {}
                    existing_meta["scheduler"] = {
                        "batch_index": idx,
                        "mode": mode,
                        "execution_kind": p_tool.execution_kind,
                        "queued_ms": round((dispatch_started - group_started) * 1000, 3),
                        "execution_ms": round((time.perf_counter() - dispatch_started) * 1000, 3),
                    }
                    res = res.model_copy(update={"meta": existing_meta})
                    slots[idx] = Slot(context=p_ctx, tool=p_tool, result=res, needs_post=True)
                except Exception as ex:
                    scheduler_failure = scheduler_failure or ex
                return idx

            task = asyncio.create_task(run_dispatch(prepared.context, prepared.tool, index))
            in_flight[index] = task
        elif prepared.kind == "post-result":
            slots[index] = Slot(
                context=prepared.context,
                tool=prepared.tool,
                result=prepared.result if prepared.result is not None else ToolExecutionFailure(
                    error=ToolFailure(message="Preparation failed"),
                ),
                needs_post=True,
            )

    async def fill_pool() -> None:
        nonlocal next_to_start, aborted
        while not aborted and next_to_start < len(group) and len(in_flight) < max_parallel_tool_calls:
            next_call = group[next_to_start]
            # Reclassify check: if mode is parallel, but next call is exclusive, stop pool to form barrier
            if next_to_start > 0 and mode == "parallel":
                cur_mode = registry.execution_mode(next_call.exec.name, next_call.exec.arguments)
                if cur_mode != "parallel":
                    break

            await start_call(next_to_start)
            next_to_start += 1
            throw_scheduler_failure()
            await commit_ready()
            throw_scheduler_failure()
            if signal.is_set():
                aborted = True

    try:
        await fill_pool()
        while in_flight:
            done, _ = await asyncio.wait(in_flight.values(), return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                res_idx = await t
                in_flight.pop(res_idx, None)
            throw_scheduler_failure()
            await commit_ready()
            throw_scheduler_failure()
            if signal.is_set():
                aborted = True
            await fill_pool()
    except Exception as err:
        scheduler_failure = scheduler_failure or err
        if in_flight:
            await asyncio.gather(*in_flight.values(), return_exceptions=True)
        raise scheduler_failure

    if aborted:
        for call in group[started:]:
            append_skipped_tool_call(session, turn, step, call.block)
        return GroupOutcome(consumed=len(group), aborted=True, concluded=concluded)

    if committed != started:
        raise RuntimeError(f"tool-call scheduler: uncommitted settled calls (committed={committed}, started={started})")

    return GroupOutcome(consumed=started, aborted=False, concluded=concluded)


async def execute_tool_calls(
    session: SessionLog,
    turn: int,
    step: int,
    tool_calls: list[ToolCallBlock],
    signal: asyncio.Event,
    accept_context: Callable[[dict[str, Any]], None],
    registry: ToolRegistry,
    max_parallel_tool_calls: int = 4,
    agent_id: str | None = None,
) -> bool:
    """Schedule one assistant step's tool calls by their live concurrency mode.

    Returns:
        concluded: True if any tool requested turn conclusion.
    """
    if not tool_calls:
        return False

    planned: list[PlannedCall] = [
        PlannedCall(
            block=block,
            exec=ToolExecutionInput(
                call_id=block.id,
                name=block.name,
                arguments=parse_arguments(block.arguments),
                agent=agent_id,
                signal=signal,
            ),
        )
        for block in tool_calls
    ]

    next_idx = 0
    concluded = False

    while next_idx < len(planned):
        first = planned[next_idx]
        mode = registry.execution_mode(first.exec.name, first.exec.arguments)
        group = planned[next_idx:] if mode == "parallel" else [first]

        outcome = await run_group(
            session=session,
            turn=turn,
            step=step,
            group=group,
            mode=mode,
            signal=signal,
            accept_context=accept_context,
            registry=registry,
            max_parallel_tool_calls=max_parallel_tool_calls,
        )

        next_idx += outcome.consumed
        concluded = concluded or outcome.concluded

        if outcome.aborted:
            for call in planned[next_idx:]:
                append_skipped_tool_call(session, turn, step, call.block)
            return concluded

    return concluded
