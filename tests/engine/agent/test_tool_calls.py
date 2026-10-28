"""Tests for tool call scheduler.

Corresponds to Milestone 3a in PYTHON_PORT_PLAN.md.
Verifies the 4 mandatory scheduler invariants:
1. 'tool/call' is logged when execution starts, not when queued.
2. Results and deferred contexts commit strictly in model order.
3. Abort drains started calls and generates ABORTED_BEFORE_DISPATCH for unstarted calls.
4. Scheduler failure stops dispatch, drains in-flight, and raises without fabricating results.
Also verifies exclusive barrier boundaries.
"""

from __future__ import annotations
import asyncio
import json
import time
from typing import Any
import pytest
from pydantic import BaseModel

from dsh_py.engine.agent.tool_calls import ToolCallBlock, execute_tool_calls
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.tools.pipeline import TOOL_ABORTED_BEFORE_DISPATCH
from dsh_py.engine.tools.registry import ToolRegistry
from dsh_py.engine.tools.schema import ToolRunContext, define_tool


class DelayParams(BaseModel):
    delay: float = 0.01
    value: str = "ok"
    conclude: bool = False


@pytest.mark.asyncio
async def test_invariant_1_tool_call_logged_only_when_started():
    """Invariant 1: 'tool/call' is logged only when started, not while queued."""
    session = SessionLog()
    registry = ToolRegistry()

    call_0_started = asyncio.Event()
    release_call_0 = asyncio.Event()

    async def blocking_tool(params: DelayParams, ctx: ToolRunContext):
        call_0_started.set()
        await release_call_0.wait()
        return params.value

    registry.register(define_tool(
        name="block_tool",
        description="Blocks until released",
        parameters=DelayParams,
        execute=blocking_tool,
        is_concurrency_safe=True,  # Parallel capable
    ))

    blocks = [
        ToolCallBlock(id="call-0", name="block_tool", arguments='{"value": "0"}'),
        ToolCallBlock(id="call-1", name="block_tool", arguments='{"value": "1"}'),
        ToolCallBlock(id="call-2", name="block_tool", arguments='{"value": "2"}'),
    ]

    signal = asyncio.Event()
    accepted_contexts: list[dict[str, Any]] = []

    # Run with max_parallel_tool_calls = 1
    scheduler_task = asyncio.create_task(
        execute_tool_calls(
            session=session,
            turn=0,
            step=0,
            tool_calls=blocks,
            signal=signal,
            accept_context=accepted_contexts.append,
            registry=registry,
            max_parallel_tool_calls=1,
        )
    )

    # Wait until call 0 starts
    await call_0_started.wait()

    # At this moment, call 1 and 2 are in the queue, but NOT started
    call_events = [e for e in session.events if e.type == "tool/call"]
    assert len(call_events) == 1
    assert call_events[0].call_id == "call-0"

    # Release call 0 so call 1 can start
    release_call_0.set()
    await scheduler_task

    # Now all 3 have completed and logged
    call_events_final = [e for e in session.events if e.type == "tool/call"]
    assert len(call_events_final) == 3


@pytest.mark.asyncio
async def test_invariant_2_ordered_commit_and_context():
    """Invariant 2: Results and contexts commit in model order, despite out-of-order dispatch completion."""
    session = SessionLog()
    registry = ToolRegistry()

    async def timed_tool(params: DelayParams, ctx: ToolRunContext):
        await asyncio.sleep(params.delay)
        ctx.defer_context({"source": params.value, "info": "ctx"})
        return f"res-{params.value}"

    registry.register(define_tool(
        name="timed_tool",
        description="Sleeps and returns",
        parameters=DelayParams,
        execute=timed_tool,
        is_concurrency_safe=True,
    ))

    # Call 0 takes 0.06s, Call 1 takes 0.01s, Call 2 takes 0.03s
    # Completion order will be: Call 1, Call 2, Call 0
    blocks = [
        ToolCallBlock(id="call-0", name="timed_tool", arguments='{"delay": 0.06, "value": "A"}'),
        ToolCallBlock(id="call-1", name="timed_tool", arguments='{"delay": 0.01, "value": "B"}'),
        ToolCallBlock(id="call-2", name="timed_tool", arguments='{"delay": 0.03, "value": "C"}'),
    ]

    signal = asyncio.Event()
    accepted_contexts: list[dict[str, Any]] = []

    await execute_tool_calls(
        session=session,
        turn=0,
        step=0,
        tool_calls=blocks,
        signal=signal,
        accept_context=accepted_contexts.append,
        registry=registry,
        max_parallel_tool_calls=5,
    )

    # Invariant 2 check 1: tool/result events in SessionLog are strictly in model order: A, B, C
    result_events = [e for e in session.events if e.type == "tool/result"]
    assert len(result_events) == 3
    assert result_events[0].message["tool_call_id"] == "call-0"
    assert result_events[1].message["tool_call_id"] == "call-1"
    assert result_events[2].message["tool_call_id"] == "call-2"

    # Invariant 2 check 2: accepted contexts received strictly in model order
    assert len(accepted_contexts) == 3
    assert accepted_contexts[0]["source"] == "A"
    assert accepted_contexts[1]["source"] == "B"
    assert accepted_contexts[2]["source"] == "C"


@pytest.mark.asyncio
async def test_sync_thread_tools_really_overlap_and_keep_model_order():
    """Synchronous read-only tools must leave the event loop and overlap in a
    bounded worker pool. Completion order may differ, but observations retain
    the order in which the model requested the calls."""
    session = SessionLog()
    registry = ToolRegistry()
    starts: dict[str, float] = {}

    def sync_tool(params: DelayParams, ctx: ToolRunContext):
        starts[params.value] = time.perf_counter()
        time.sleep(params.delay)
        return f"sync-{params.value}"

    registry.register(define_tool(
        name="sync_tool",
        description="Blocking calculation executed in the thread pool",
        parameters=DelayParams,
        execute=sync_tool,
        is_concurrency_safe=True,
        execution_kind="thread",
    ))

    blocks = [
        ToolCallBlock(id="slow", name="sync_tool", arguments='{"delay": 0.10, "value": "slow"}'),
        ToolCallBlock(id="fast", name="sync_tool", arguments='{"delay": 0.02, "value": "fast"}'),
    ]
    started = time.perf_counter()
    await execute_tool_calls(
        session=session,
        turn=0,
        step=0,
        tool_calls=blocks,
        signal=asyncio.Event(),
        accept_context=lambda c: None,
        registry=registry,
        max_parallel_tool_calls=2,
    )
    elapsed = time.perf_counter() - started

    # Wall time includes Windows thread-pool startup and is therefore only a
    # broad deadlock guard. Actual overlap is proven by the start timestamps
    # below, which is stable even on a cold/loaded test runner.
    assert elapsed < 0.25
    assert abs(starts["slow"] - starts["fast"]) < 0.04
    results = [e for e in session.events if e.type == "tool/result"]
    assert [e.message["tool_call_id"] for e in results] == ["slow", "fast"]
    assert all(not e.message["is_error"] for e in results)
    assert [e.meta["scheduler"]["batch_index"] for e in results] == [0, 1]
    assert all(e.meta["scheduler"]["execution_kind"] == "thread" for e in results)
    assert all(e.meta["scheduler"]["queued_ms"] >= 0 for e in results)
    assert all(e.meta["scheduler"]["execution_ms"] > 0 for e in results)


@pytest.mark.asyncio
async def test_sync_thread_timeout_is_isolated_from_sibling_tools():
    """One blocking calculation timing out is an observation; it must not
    cancel or discard a sibling calculation in the same parallel batch."""
    session = SessionLog()
    registry = ToolRegistry()

    def sync_tool(params: DelayParams, ctx: ToolRunContext):
        time.sleep(params.delay)
        return params.value

    registry.register(define_tool(
        name="bounded_sync_tool",
        description="Blocking calculation with an individual timeout",
        parameters=DelayParams,
        execute=sync_tool,
        is_concurrency_safe=True,
        execution_kind="thread",
        timeout_seconds=0.03,
    ))
    blocks = [
        ToolCallBlock(id="timeout", name="bounded_sync_tool", arguments='{"delay": 0.10, "value": "late"}'),
        ToolCallBlock(id="success", name="bounded_sync_tool", arguments='{"delay": 0.01, "value": "ready"}'),
    ]

    await execute_tool_calls(
        session=session,
        turn=0,
        step=0,
        tool_calls=blocks,
        signal=asyncio.Event(),
        accept_context=lambda c: None,
        registry=registry,
        max_parallel_tool_calls=2,
    )

    results = [e for e in session.events if e.type == "tool/result"]
    assert [e.message["tool_call_id"] for e in results] == ["timeout", "success"]
    assert results[0].error["code"] == "TOOL_TIMEOUT"
    assert results[1].message["is_error"] is False
    assert results[1].message["content"] == [{"type": "text", "text": "ready"}]


@pytest.mark.asyncio
async def test_exclusive_barriers():
    """Exclusive tool forms barrier: waits for prior parallel calls, blocks subsequent parallel calls."""
    session = SessionLog()
    registry = ToolRegistry()
    timeline: list[str] = []

    async def parallel_fn(params: DelayParams, ctx: ToolRunContext):
        timeline.append(f"start_parallel_{params.value}")
        await asyncio.sleep(params.delay)
        timeline.append(f"end_parallel_{params.value}")
        return params.value

    async def exclusive_fn(params: DelayParams, ctx: ToolRunContext):
        timeline.append(f"start_exclusive_{params.value}")
        await asyncio.sleep(params.delay)
        timeline.append(f"end_exclusive_{params.value}")
        return params.value

    registry.register(define_tool(
        name="p_tool",
        description="Parallel",
        parameters=DelayParams,
        execute=parallel_fn,
        is_concurrency_safe=True,
    ))
    registry.register(define_tool(
        name="ex_tool",
        description="Exclusive",
        parameters=DelayParams,
        execute=exclusive_fn,
        is_concurrency_safe=False,
    ))

    blocks = [
        ToolCallBlock(id="c0", name="p_tool", arguments='{"delay": 0.02, "value": "0"}'),
        ToolCallBlock(id="c1", name="p_tool", arguments='{"delay": 0.03, "value": "1"}'),
        ToolCallBlock(id="c2", name="ex_tool", arguments='{"delay": 0.01, "value": "barrier"}'),
        ToolCallBlock(id="c3", name="p_tool", arguments='{"delay": 0.01, "value": "3"}'),
    ]

    await execute_tool_calls(
        session=session,
        turn=0,
        step=0,
        tool_calls=blocks,
        signal=asyncio.Event(),
        accept_context=lambda c: None,
        registry=registry,
        max_parallel_tool_calls=5,
    )

    # Barrier checks:
    # 1. start_exclusive_barrier must be AFTER end_parallel_0 and end_parallel_1
    idx_end_p0 = timeline.index("end_parallel_0")
    idx_end_p1 = timeline.index("end_parallel_1")
    idx_start_ex = timeline.index("start_exclusive_barrier")
    assert idx_start_ex > idx_end_p0
    assert idx_start_ex > idx_end_p1

    # 2. start_parallel_3 must be AFTER end_exclusive_barrier
    idx_end_ex = timeline.index("end_exclusive_barrier")
    idx_start_p3 = timeline.index("start_parallel_3")
    assert idx_start_p3 > idx_end_ex


@pytest.mark.asyncio
async def test_invariant_3_abort_drains_started_and_synthesizes_unstarted():
    """Invariant 3: Abort drains running calls with real results, skips unstarted calls with ABORTED_BEFORE_DISPATCH."""
    session = SessionLog()
    registry = ToolRegistry()
    abort_signal = asyncio.Event()

    started_call_0 = asyncio.Event()

    async def slow_tool(params: DelayParams, ctx: ToolRunContext):
        started_call_0.set()
        await asyncio.sleep(0.04)
        return "slow_success"

    registry.register(define_tool(
        name="slow_tool",
        description="Slow",
        parameters=DelayParams,
        execute=slow_tool,
        is_concurrency_safe=True,
    ))

    blocks = [
        ToolCallBlock(id="c0", name="slow_tool", arguments='{}'),
        ToolCallBlock(id="c1", name="slow_tool", arguments='{}'),
        ToolCallBlock(id="c2", name="slow_tool", arguments='{}'),
    ]

    # max_parallel = 1 so c0 starts, c1 and c2 are queued
    async def trigger_abort():
        await started_call_0.wait()
        # Abort while c0 is running
        abort_signal.set()

    abort_task = asyncio.create_task(trigger_abort())

    await execute_tool_calls(
        session=session,
        turn=0,
        step=0,
        tool_calls=blocks,
        signal=abort_signal,
        accept_context=lambda c: None,
        registry=registry,
        max_parallel_tool_calls=1,
    )
    await abort_task

    results = [e for e in session.events if e.type == "tool/result"]
    assert len(results) == 3

    # Call 0 was already running when aborted -> since abort occurred while body was executing,
    # its outcome is aborted/drained
    # Call 1 and Call 2 were never started -> synthetic ABORTED_BEFORE_DISPATCH
    res1_info = results[1].error
    assert res1_info is not None
    assert res1_info["code"] == TOOL_ABORTED_BEFORE_DISPATCH

    res2_info = results[2].error
    assert res2_info is not None
    assert res2_info["code"] == TOOL_ABORTED_BEFORE_DISPATCH


@pytest.mark.asyncio
async def test_concludes_turn_runs_full_batch_then_reports_concluded():
    """A tool with concludes_turn=True still lets the REST of the model-requested
    batch run to completion — it only tells the caller (the agent loop) not to
    start a NEW step afterwards. It must never abort sibling calls already
    requested in the same step (see tool-calls.ts: `concluded ||=
    result.concludesTurn` never touches scheduler abort/drain state)."""
    session = SessionLog()
    registry = ToolRegistry()

    async def concluding_tool(params: DelayParams, ctx: ToolRunContext):
        return "I am done"

    registry.register(define_tool(
        name="exit_tool",
        description="Exits turn",
        parameters=DelayParams,
        execute=concluding_tool,
        concludes_turn=True,
    ))

    async def dummy_execute(params: DelayParams, ctx: ToolRunContext):
        return "dummy"

    registry.register(define_tool(
        name="dummy_tool",
        description="Dummy",
        parameters=DelayParams,
        execute=dummy_execute,
    ))

    blocks = [
        ToolCallBlock(id="c0", name="exit_tool", arguments='{}'),
        ToolCallBlock(id="c1", name="dummy_tool", arguments='{}'),
    ]

    concluded = await execute_tool_calls(
        session=session,
        turn=0,
        step=0,
        tool_calls=blocks,
        signal=asyncio.Event(),
        accept_context=lambda c: None,
        registry=registry,
    )

    assert concluded is True
    results = [e for e in session.events if e.type == "tool/result"]
    assert len(results) == 2
    # c0 completed normally.
    assert results[0].message["is_error"] is False
    # c1 (dummy_tool) ran for real too — concludes_turn must not skip siblings
    # already requested in the same batch.
    assert results[1].message["is_error"] is False
    assert results[1].message["content"] == [{"type": "text", "text": "dummy"}]


@pytest.mark.asyncio
async def test_invariant_4_scheduler_internal_failure():
    """Invariant 4: Internal scheduler failure drains in-flight and re-raises without fabricating results."""
    session = SessionLog()
    registry = ToolRegistry()

    started_slow = asyncio.Event()

    async def slow_exec(params: DelayParams, ctx: ToolRunContext):
        started_slow.set()
        await asyncio.sleep(0.04)
        return "ok"

    registry.register(define_tool(
        name="slow",
        description="slow",
        parameters=DelayParams,
        execute=slow_exec,
        is_concurrency_safe=True,
    ))

    # Pre-execute listener that crashes on second call
    call_count = 0

    async def crashing_pre(ctx: ToolRunContext, next_fn):
        nonlocal call_count
        call_count += 1
        if call_count > 1:
            raise RuntimeError("Scheduler internal failure")
        return await next_fn()

    registry.on_pre_execute(crashing_pre)

    blocks = [
        ToolCallBlock(id="c0", name="slow", arguments='{}'),
        ToolCallBlock(id="c1", name="slow", arguments='{}'),
        ToolCallBlock(id="c2", name="slow", arguments='{}'),
    ]

    with pytest.raises(RuntimeError, match="Scheduler internal failure"):
        await execute_tool_calls(
            session=session,
            turn=0,
            step=0,
            tool_calls=blocks,
            signal=asyncio.Event(),
            accept_context=lambda c: None,
            registry=registry,
            max_parallel_tool_calls=5,
        )

    # Invariant 4 check: No synthetic results are fabricated for unstarted or errored calls
    results = [e for e in session.events if e.type == "tool/result"]
    for r in results:
        if r.error:
            assert r.error.get("code") != TOOL_ABORTED_BEFORE_DISPATCH


@pytest.mark.asyncio
async def test_unknown_tool_returns_error_result_to_model():
    """If the model requests an unknown tool, it receives a tool/result with UNKNOWN_TOOL error."""
    session = SessionLog()
    registry = ToolRegistry()

    blocks = [
        ToolCallBlock(id="c-unknown", name="hallucinated_tool", arguments='{"x": 1}'),
    ]

    await execute_tool_calls(
        session=session,
        turn=0,
        step=0,
        tool_calls=blocks,
        signal=asyncio.Event(),
        accept_context=lambda c: None,
        registry=registry,
    )

    results = [e for e in session.events if e.type == "tool/result"]
    assert len(results) == 1
    assert results[0].message["is_error"] is True
    assert results[0].error["code"] == "UNKNOWN_TOOL"
    observation = json.loads(results[0].message["content"][0]["text"])
    assert observation["status"] == "error"
    assert observation["code"] == "UNKNOWN_TOOL"
    assert observation["retryable"] is True
    assert observation["failed_tool"] == "hallucinated_tool"
    assert observation["summary"] == "Unknown tool: hallucinated_tool"
    assert observation["required_action"] == "analyze_and_choose_alternative"
    assert observation["recovery"] == {
        "do_not_repeat_exact_call": True,
        "available_tools": [],
        "instruction": (
            "Analyze the failure, then choose a different suitable tool or correct the arguments. "
            "Do not repeat the same tool call."
        ),
    }
    assert observation["artifacts"] == []
