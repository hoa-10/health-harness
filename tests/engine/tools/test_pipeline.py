"""Tests for tool registry and 5-stage guarded execution pipeline.

Corresponds to Milestone 2 in PYTHON_PORT_PLAN.md.
"""

from __future__ import annotations
import asyncio
from typing import Any
import pytest
from pydantic import BaseModel, Field

from dsh_py.engine.tools import (
    AcceptDecision,
    AllowDecision,
    BaseTool,
    BlockDecision,
    DenyDecision,
    PostToolDecision,
    PreToolDecision,
    TOOL_ABORTED,
    TOOL_ABORTED_BEFORE_DISPATCH,
    ToolCall,
    ToolDefinition,
    ToolExecutionFailure,
    ToolExecutionInput,
    ToolExecutionResult,
    ToolExecutionSuccess,
    ToolNotFoundError,
    ToolRegistry,
    ToolResult,
    ToolRunContext,
    define_tool,
)


class EchoParams(BaseModel):
    message: str


class AddParams(BaseModel):
    a: int
    b: int


class MultiplyTool(BaseTool):
    """Class-based tool used to verify the public BaseTool contract."""

    def name(self) -> str:
        return "multiply"

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name(),
            description="Multiply two integers",
            parameters=AddParams,
            execute=self.execute,
            is_concurrency_safe=True,
        )

    async def execute(self, arguments: AddParams, context: ToolRunContext) -> int:
        return arguments.a * arguments.b


@pytest.mark.asyncio
async def test_base_tool_contract_register_discover_route_and_execute():
    """Registry bridges the agent engine to a class-based tool contract."""
    registry = ToolRegistry()
    dispose = registry.register(MultiplyTool())
    registry.register(define_tool(
        name="hidden_echo", description="not granted", parameters=EchoParams,
        execute=lambda arguments, context: arguments.message,
    ))

    available = registry.get_available_tools(allowed_names={"multiply"})
    assert [tool.name for tool in available] == ["multiply"]
    assert available[0].parameters["required"] == ["a", "b"]

    call = ToolCall(
        call_id="multiply-1", name="multiply", arguments={"a": 6, "b": 7},
    )
    assert isinstance(call, ToolExecutionInput)
    result: ToolResult = await registry.execute(call)
    assert isinstance(result, ToolExecutionSuccess)
    assert result.value == 42

    dispose()
    assert registry.get("multiply") is None


def test_base_tool_definition_name_must_match_contract_name():
    class InvalidTool(MultiplyTool):
        def definition(self) -> ToolDefinition:
            definition = super().definition()
            definition.name = "different_name"
            return definition

    with pytest.raises(ValueError, match="does not match"):
        ToolRegistry().register(InvalidTool())


@pytest.mark.asyncio
async def test_unknown_tool_raises_before_pipeline():
    """UNKNOWN_TOOL is raised before entering the pipeline; pre-execute is not called."""
    registry = ToolRegistry()
    pre_called = False

    async def pre_listener(ctx: ToolRunContext, next_fn):
        nonlocal pre_called
        pre_called = True
        return await next_fn()

    registry.on_pre_execute(pre_listener)

    inp = ToolExecutionInput(
        call_id="call-1",
        name="non_existent_tool",
        arguments={},
    )

    with pytest.raises(ToolNotFoundError) as exc_info:
        await registry.execute(inp)

    assert exc_info.value.code == "UNKNOWN_TOOL"
    assert exc_info.value.tool_name == "non_existent_tool"
    assert not pre_called


@pytest.mark.asyncio
async def test_pre_execute_deny_stops_pipeline():
    """Pre-execute listener returning DenyDecision halts pipeline without invoking execute."""
    registry = ToolRegistry()
    body_invoked = False

    async def echo_exec(params: EchoParams, ctx: ToolRunContext) -> str:
        nonlocal body_invoked
        body_invoked = True
        return params.message

    tool = define_tool(
        name="echo",
        description="Echo message back",
        parameters=EchoParams,
        execute=echo_exec,
    )
    registry.register(tool)

    async def deny_listener(ctx: ToolRunContext, next_fn):
        return DenyDecision(reason="Access denied by policy")

    dispose = registry.on_pre_execute(deny_listener)

    inp = ToolExecutionInput(
        call_id="call-2",
        name="echo",
        arguments={"message": "hello"},
    )
    result = await registry.execute(inp)

    assert isinstance(result, ToolExecutionFailure)
    assert result.is_error is True
    assert result.error.message == "Access denied by policy"
    assert result.error.info.code == "DENIED"
    assert not body_invoked

    # Remove the denying listener
    dispose()
    result2 = await registry.execute(inp)
    assert isinstance(result2, ToolExecutionSuccess)
    assert result2.is_error is False
    assert result2.value == "hello"
    assert body_invoked


@pytest.mark.asyncio
async def test_six_step_pipeline_order():
    """Verify that execution visits all 6 stages in exact order:
    1. tools/pre-execute
    2. guard
    3. tools/execute
    4. tools/post-execute
    5. finalize_content
    6. tools/result
    """
    registry = ToolRegistry()
    order: list[str] = []

    def finalize(ctx: ToolRunContext, res: ToolExecutionResult):
        order.append("finalize_content")
        return res.content

    async def tool_body(params: EchoParams, ctx: ToolRunContext) -> str:
        order.append("tool_body")
        return f"Echoed: {params.message}"

    tool = define_tool(
        name="echo",
        description="Echoes text",
        parameters=EchoParams,
        execute=tool_body,
        finalize_content=finalize,
    )
    registry.register(tool)

    # 1. Pre-execute
    async def pre_listener(ctx: ToolRunContext, next_fn):
        order.append("pre_execute")
        return await next_fn()

    registry.on_pre_execute(pre_listener)

    # 2. Guard
    def monotonic_guard(ctx: ToolRunContext):
        order.append("guard")
        return None  # allow

    registry.guard(monotonic_guard)

    # 3. Execute wrapper
    async def exec_wrapper(ctx: ToolRunContext, next_fn):
        order.append("execute")
        return await next_fn()

    registry.on_execute(exec_wrapper)

    # 4. Post-execute
    async def post_listener(ctx: ToolRunContext, current_res: ToolExecutionResult, next_fn):
        order.append("post_execute")
        return await next_fn()

    registry.on_post_execute(post_listener)

    # 6. Result observer
    def result_observer(ctx: ToolRunContext, res: ToolExecutionResult):
        order.append("result")

    registry.on_result(result_observer)

    inp = ToolExecutionInput(
        call_id="call-order",
        name="echo",
        arguments={"message": "test-order"},
    )
    res = await registry.execute(inp)

    assert isinstance(res, ToolExecutionSuccess)
    expected_order = [
        "pre_execute",
        "guard",
        "execute",
        "tool_body",
        "post_execute",
        "finalize_content",
        "result",
    ]
    assert order == expected_order


@pytest.mark.asyncio
async def test_monotonic_guard_denial():
    """Monotonic guard can only tighten (deny); returning a string denies call."""
    registry = ToolRegistry()
    body_called = False

    async def tool_exec(params: EchoParams, ctx: ToolRunContext):
        nonlocal body_called
        body_called = True
        return "ok"

    registry.register(define_tool(
        name="echo",
        description="Echo",
        parameters=EchoParams,
        execute=tool_exec,
    ))

    registry.guard(lambda ctx: "Blocked by guard: forbidden action")

    inp = ToolExecutionInput(
        call_id="call-guard",
        name="echo",
        arguments={"message": "hi"},
    )
    res = await registry.execute(inp)

    assert isinstance(res, ToolExecutionFailure)
    assert res.error.info.code == "GUARD_DENIED"
    assert "forbidden action" in res.error.message
    assert not body_called


@pytest.mark.asyncio
async def test_cancellation_aborted_before_dispatch():
    """Pre-set signal causes ABORTED_BEFORE_DISPATCH without invoking body."""
    registry = ToolRegistry()
    body_called = False

    async def tool_exec(params: EchoParams, ctx: ToolRunContext):
        nonlocal body_called
        body_called = True
        return "ok"

    registry.register(define_tool(
        name="echo",
        description="Echo",
        parameters=EchoParams,
        execute=tool_exec,
    ))

    abort_signal = asyncio.Event()
    abort_signal.set()  # Cancelled before dispatch

    inp = ToolExecutionInput(
        call_id="call-abort-early",
        name="echo",
        arguments={"message": "hi"},
        signal=abort_signal,
    )
    res = await registry.execute(inp)

    assert isinstance(res, ToolExecutionFailure)
    assert res.error.info.code == TOOL_ABORTED_BEFORE_DISPATCH
    assert not body_called


@pytest.mark.asyncio
async def test_cancellation_aborted_during_execution():
    """Signal set during execution replaces successful outcome with ABORTED."""
    registry = ToolRegistry()
    abort_signal = asyncio.Event()

    async def tool_exec(params: EchoParams, ctx: ToolRunContext):
        # Trigger abort while body is executing
        abort_signal.set()
        return "body finished but aborted"

    registry.register(define_tool(
        name="echo",
        description="Echo",
        parameters=EchoParams,
        execute=tool_exec,
    ))

    inp = ToolExecutionInput(
        call_id="call-abort-mid",
        name="echo",
        arguments={"message": "hi"},
        signal=abort_signal,
    )
    res = await registry.execute(inp)

    assert isinstance(res, ToolExecutionFailure)
    assert res.error.info.code == TOOL_ABORTED


@pytest.mark.asyncio
async def test_cancellation_preserves_prior_tool_body_error():
    """If tool body raised an error, abort does not overwrite it with ABORTED."""
    registry = ToolRegistry()
    abort_signal = asyncio.Event()

    async def tool_exec(params: EchoParams, ctx: ToolRunContext):
        abort_signal.set()
        raise ValueError("Original body error")

    registry.register(define_tool(
        name="echo",
        description="Echo",
        parameters=EchoParams,
        execute=tool_exec,
    ))

    inp = ToolExecutionInput(
        call_id="call-abort-err",
        name="echo",
        arguments={"message": "hi"},
        signal=abort_signal,
    )
    res = await registry.execute(inp)

    assert isinstance(res, ToolExecutionFailure)
    # The original tool body error must be preserved
    assert res.error.info.code == "TOOL_ERROR"
    assert "Original body error" in res.error.message


@pytest.mark.asyncio
async def test_post_execute_block_decision():
    """Post-execute waterfall can return BlockDecision to turn success into failure."""
    registry = ToolRegistry()

    async def tool_exec(params: EchoParams, ctx: ToolRunContext):
        return "sensitive output"

    registry.register(define_tool(
        name="echo",
        description="Echo",
        parameters=EchoParams,
        execute=tool_exec,
    ))

    async def blocker(ctx: ToolRunContext, res: ToolExecutionResult, next_fn):
        return BlockDecision(feedback="Redacted: content violates safety policy")

    registry.on_post_execute(blocker)

    inp = ToolExecutionInput(
        call_id="call-block",
        name="echo",
        arguments={"message": "secret"},
    )
    res = await registry.execute(inp)

    assert isinstance(res, ToolExecutionFailure)
    assert res.error.info.code == "POST_EXECUTE_BLOCKED"
    assert "safety policy" in res.error.message


@pytest.mark.asyncio
async def test_finalize_content_runs_for_all_outcomes():
    """finalize_content hook runs for both success, error, and denial outcomes."""
    registry = ToolRegistry()
    finalized_outcomes: list[bool] = []

    def finalize_hook(ctx: ToolRunContext, res: ToolExecutionResult):
        finalized_outcomes.append(res.is_error)
        return [{"type": "text", "text": "finalized"}]

    async def tool_exec(params: EchoParams, ctx: ToolRunContext):
        if params.message == "fail":
            raise RuntimeError("Boom")
        return "Success"

    registry.register(define_tool(
        name="echo",
        description="Echo",
        parameters=EchoParams,
        execute=tool_exec,
        finalize_content=finalize_hook,
    ))

    # 1. Success run
    res1 = await registry.execute(ToolExecutionInput(call_id="c1", name="echo", arguments={"message": "ok"}))
    assert res1.content == [{"type": "text", "text": "finalized"}]

    # 2. Error run
    res2 = await registry.execute(ToolExecutionInput(call_id="c2", name="echo", arguments={"message": "fail"}))
    assert res2.content == [{"type": "text", "text": "finalized"}]

    assert finalized_outcomes == [False, True]


@pytest.mark.asyncio
async def test_pydantic_parameter_validation():
    """Invalid arguments fail validation and return structured ToolExecutionFailure."""
    registry = ToolRegistry()

    async def add_exec(params: AddParams, ctx: ToolRunContext) -> int:
        return params.a + params.b

    registry.register(define_tool(
        name="add",
        description="Add two numbers",
        parameters=AddParams,
        execute=add_exec,
    ))

    # Valid arguments
    res_valid = await registry.execute(ToolExecutionInput(
        call_id="add-1",
        name="add",
        arguments={"a": 10, "b": 25},
    ))
    assert isinstance(res_valid, ToolExecutionSuccess)
    assert res_valid.value == 35

    # Invalid arguments (missing 'b')
    res_invalid = await registry.execute(ToolExecutionInput(
        call_id="add-2",
        name="add",
        arguments={"a": 10},
    ))
    assert isinstance(res_invalid, ToolExecutionFailure)
    assert res_invalid.error.info.code == "INVALID_ARGUMENTS"
