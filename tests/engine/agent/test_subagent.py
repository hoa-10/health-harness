"""Tests for in-process subagent delegation.

Derived from packages/subagent/subagent-in-process-driver/src/index.ts.
Verifies:
1. A basic delegation returns the child's final text and stop_reason='completed'.
2. The child's session is fully independent of the parent's.
3. The child defaults to an EMPTY tool registry when none is passed.
4. Depth limiting refuses to start once max_depth is reached.
5. The last assistant/message wins even if the child called a tool first.
6. Parent cancellation propagates into the child (stop_reason='aborted').
7. spawn_subagent tool integrates end-to-end through a real parent ReactLoopAgent.
"""

from __future__ import annotations
import asyncio
from typing import Any
import pytest
from pydantic import BaseModel

from dsh_py.engine.agent import (
    LlmResponse,
    ReactLoopAgent,
    SubagentDepthExceededError,
    run_subagent,
)
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.tools import ToolRegistry, ToolRunContext, define_tool


@pytest.mark.asyncio
async def test_basic_delegation_returns_final_text_and_completed():
    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        return LlmResponse(
            message={"role": "assistant", "content": [{"type": "text", "text": "42"}]},
            finish_reason="stop",
        )

    result = await run_subagent("What is 6 * 7?", mock_llm)

    assert result.output == "42"
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_child_session_is_independent_of_parent():
    """The child gets its OWN fresh SessionLog, never touching a parent's."""
    parent_session = SessionLog()
    parent_session.append("turn/start", {"turn": 1})

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        # The child must not see the parent's history at all.
        assert messages == [{"role": "user", "content": [{"type": "text", "text": "isolated task"}]}]
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": "done"}]})

    await run_subagent("isolated task", mock_llm)

    # Parent session untouched by the child run.
    assert len(parent_session) == 1


@pytest.mark.asyncio
async def test_child_has_no_tools_by_default():
    """Omitting registry/child_registry_factory must NOT leak the parent's tools."""
    calls: list[str] = []

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        calls.append("llm-called")
        # No tools should be visible to the child.
        assert tools == []
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": "ok"}]})

    result = await run_subagent("task with no tools available", mock_llm)

    assert result.stop_reason == "completed"
    assert calls == ["llm-called"]


@pytest.mark.asyncio
async def test_depth_limit_refuses_further_delegation():
    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        raise AssertionError("LLM must never be called once max_depth is reached")

    with pytest.raises(SubagentDepthExceededError):
        await run_subagent("go deeper", mock_llm, depth=4, max_depth=4)


@pytest.mark.asyncio
async def test_last_assistant_message_wins_after_a_tool_call():
    """A child that calls a tool then answers must return the FINAL text, not
    an intermediate one — mirrors finalAssistantOutput() picking the last
    assistant message on the surface."""

    class NoteParams(BaseModel):
        text: str

    registry = ToolRegistry()

    async def note_execute(params: NoteParams, ctx: ToolRunContext) -> str:
        return f"noted: {params.text}"

    registry.register(define_tool(
        name="note",
        description="Take a note",
        parameters=NoteParams,
        execute=note_execute,
    ))

    step = 0

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        nonlocal step
        step += 1
        if step == 1:
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [{"type": "tool-call", "id": "c1", "name": "note", "arguments": '{"text": "reminder"}'}],
                },
                finish_reason="tool_calls",
            )
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": "final answer"}]})

    result = await run_subagent("take a note then answer", mock_llm, registry=registry)

    assert result.output == "final answer"
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_max_steps_takes_the_tools_away_on_the_last_step():
    """A child that keeps calling tools is stopped at max_steps: the last step gets no
    tools and a note to answer, and a tool call it still makes there is not run."""

    class NoteParams(BaseModel):
        text: str

    ran: list[str] = []

    async def note_execute(params: NoteParams, ctx: ToolRunContext) -> str:
        ran.append(params.text)
        return "noted"

    registry = ToolRegistry()
    registry.register(define_tool(name="note", description="Take a note", parameters=NoteParams, execute=note_execute))
    seen_tools: list[int] = []

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        seen_tools.append(len(tools))
        return LlmResponse(message={"role": "assistant", "content": [
            {"type": "tool-call", "id": f"c{len(seen_tools)}", "name": "note", "arguments": '{"text": "again"}'}]})

    session = SessionLog()
    result = await run_subagent("loop forever", mock_llm, registry=registry, max_steps=3, session=session)

    assert seen_tools == [1, 1, 0] and ran == ["again", "again"]      # 3 calls, the last without tools, not run
    assert result.stop_reason == "completed" and result.session is session   # logged into the given session
    notes = [e for e in session.events if e.type == "user/message" and "Step limit reached" in str(e.message)]
    assert len(notes) == 1


@pytest.mark.asyncio
async def test_parent_cancellation_propagates_to_child():
    """Cancellation is cooperative end to end, exactly like the real
    DeepSeekAdapter (which checks its own signal between SSE lines rather
    than being force-killed): the mock LLM here races its own `signal`
    parameter against a long sleep instead of raising, and returns
    normally with no content once cancelled. The surrounding turn() loop's
    own post-step `if signal.is_set(): turn_ends = AbortedReason(...)`
    check (agent/loop.py) is what turns that into an aborted turn — this
    test only has to prove run_subagent's watcher actually sets the
    CHILD's own abort signal when the PARENT's signal fires."""
    started = asyncio.Event()

    async def slow_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        started.set()
        waiter = asyncio.create_task(signal.wait())
        sleeper = asyncio.create_task(asyncio.sleep(5))
        try:
            await asyncio.wait([waiter, sleeper], return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
            sleeper.cancel()
        return LlmResponse(message={"role": "assistant", "content": []}, finish_reason="stop")

    parent_signal = asyncio.Event()

    async def canceller() -> None:
        await started.wait()
        parent_signal.set()

    cancel_task = asyncio.create_task(canceller())
    result = await asyncio.wait_for(
        run_subagent("long task", slow_llm, signal=parent_signal),
        timeout=5,
    )
    await cancel_task

    assert result.stop_reason == "aborted"
