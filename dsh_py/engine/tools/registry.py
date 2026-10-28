"""Tool registry and guarded execution pipeline for dsh_py.

Derived from packages/core/tools/src/index.ts.
Implements the 5-stage pipeline:
1. tools/pre-execute (waterfall allow/deny/cancel/ask)
2. guard (monotonic denial)
3. tools/execute (around-dispatch wrapper, timeout/retry)
4. tools/post-execute (waterfall inspect/replace/block)
5. finalize_content (tool-defined hook for all outcomes)
6. tools/result (read-only observation)
"""

from __future__ import annotations
import asyncio
import inspect
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable, Collection, Literal, Sequence
from pydantic import BaseModel, ValidationError

from dsh_py.engine.tools.pipeline import (
    AllowDecision,
    AskDecision,
    CancelDecision,
    DenyDecision,
    PostToolDecision,
    PreToolDecision,
    TOOL_ABORTED,
    TOOL_ABORTED_BEFORE_DISPATCH,
    ToolErrorInfo,
    ToolExecutionFailure,
    ToolExecutionInput,
    ToolExecutionResult,
    ToolExecutionSuccess,
    ToolFailure,
    ToolNotFoundError,
    make_tool_aborted,
    make_tool_aborted_before_dispatch,
)
from dsh_py.engine.tools.schema import BaseTool, ToolDefinition, ToolRunContext, ToolSchema

PreExecuteListener = Callable[[ToolRunContext, Callable[[], Awaitable[PreToolDecision]]], Awaitable[PreToolDecision]]
ExecuteListener = Callable[[ToolRunContext, Callable[[], Awaitable[ToolExecutionResult]]], Awaitable[ToolExecutionResult]]
PostExecuteListener = Callable[[ToolRunContext, ToolExecutionResult, Callable[[], Awaitable[PostToolDecision]]], Awaitable[PostToolDecision]]
ResultObserver = Callable[[ToolRunContext, ToolExecutionResult], Any]
ToolGuard = Callable[[ToolRunContext], str | None]


@dataclass
class PreparedExecution:
    """Outcome of Stage 1 & 2 (pre-execute + guard) before tool body dispatch."""
    kind: Literal["dispatch", "post-result"]
    context: ToolRunContext
    tool: ToolDefinition
    result: ToolExecutionResult | None = None


class ToolRegistry:
    """Registry and execution engine for model-facing tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._pre_execute_listeners: list[PreExecuteListener] = []
        self._execute_listeners: list[ExecuteListener] = []
        self._post_execute_listeners: list[PostExecuteListener] = []
        self._result_observers: list[ResultObserver] = []
        self._guards: list[ToolGuard] = []

    def register(self, tool: ToolDefinition | BaseTool) -> Callable[[], None]:
        """Register a class-based or functional tool and return its disposer."""
        if isinstance(tool, BaseTool):
            declared_name = tool.name()
            definition = tool.definition()
            if definition.name != declared_name:
                raise ValueError(
                    f"BaseTool name '{declared_name}' does not match definition name "
                    f"'{definition.name}'"
                )
            # The executable method belongs to the BaseTool contract. Replacing
            # it here prevents a stale or accidental callable in definition().
            definition = replace(definition, execute=tool.execute)
        elif isinstance(tool, ToolDefinition):
            definition = tool
        else:
            raise TypeError("tool must be a BaseTool or ToolDefinition")

        if definition.name in self._tools:
            raise ValueError(f"Tool '{definition.name}' is already registered")
        self._tools[definition.name] = definition

        def dispose() -> None:
            self._tools.pop(definition.name, None)

        return dispose

    def get(self, name: str) -> ToolDefinition | None:
        """Retrieve a tool definition by name."""
        return self._tools.get(name)

    def schemas(self) -> list[ToolSchema]:
        """Compatibility alias for :meth:`get_available_tools`."""
        return self.get_available_tools()

    def get_available_tools(
        self,
        allowed_names: Collection[str] | None = None,
    ) -> list[ToolSchema]:
        """Return model-facing tools, optionally restricted to an allowlist.

        Registration order is preserved so prompts and benchmark traces remain
        deterministic. Unknown allowlist entries expose nothing and never
        broaden a subagent's action space.
        """
        allowed = set(allowed_names) if allowed_names is not None else None
        return [
            tool.to_schema()
            for name, tool in self._tools.items()
            if allowed is None or name in allowed
        ]

    def execution_mode(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Return 'parallel' or 'exclusive' for a given tool and arguments."""
        tool = self._tools.get(name)
        if not tool or not tool.is_concurrency_safe:
            return "exclusive"
        try:
            if callable(tool.is_concurrency_safe):
                return "parallel" if tool.is_concurrency_safe(arguments or {}) else "exclusive"
            return "parallel" if tool.is_concurrency_safe is True else "exclusive"
        except Exception:
            return "exclusive"

    # --- Extension points ---

    def on_pre_execute(self, listener: PreExecuteListener) -> Callable[[], None]:
        self._pre_execute_listeners.append(listener)
        return lambda: self._pre_execute_listeners.remove(listener) if listener in self._pre_execute_listeners else None

    def on_execute(self, listener: ExecuteListener) -> Callable[[], None]:
        self._execute_listeners.append(listener)
        return lambda: self._execute_listeners.remove(listener) if listener in self._execute_listeners else None

    def on_post_execute(self, listener: PostExecuteListener) -> Callable[[], None]:
        self._post_execute_listeners.append(listener)
        return lambda: self._post_execute_listeners.remove(listener) if listener in self._post_execute_listeners else None

    def on_result(self, observer: ResultObserver) -> Callable[[], None]:
        self._result_observers.append(observer)
        return lambda: self._result_observers.remove(observer) if observer in self._result_observers else None

    def guard(self, guard_fn: ToolGuard) -> Callable[[], None]:
        """Register a monotonic guard. Returning a string denies the call."""
        self._guards.append(guard_fn)
        return lambda: self._guards.remove(guard_fn) if guard_fn in self._guards else None

    # --- Pipeline Execution ---

    async def prepare(self, input_data: ToolExecutionInput) -> PreparedExecution:
        """Stage 1 & 2: Pre-execute waterfall and monotonic guards."""
        tool = self._tools.get(input_data.name)
        if tool is None:
            # Per section 5.2: UNKNOWN_TOOL is raised/returned before pipeline
            raise ToolNotFoundError(input_data.name)

        run_context = ToolRunContext(
            call_id=input_data.call_id,
            name=input_data.name,
            arguments=input_data.arguments,
            agent=input_data.agent,
            signal=input_data.signal,
        )

        signal = input_data.signal
        if signal and signal.is_set():
            return PreparedExecution(
                kind="post-result",
                context=run_context,
                tool=tool,
                result=make_tool_aborted_before_dispatch(input_data.call_id),
            )

        # Stage 1: tools/pre-execute waterfall
        pre_decision = await self._run_pre_execute_waterfall(run_context)
        if isinstance(pre_decision, CancelDecision):
            return PreparedExecution(
                kind="post-result",
                context=run_context,
                tool=tool,
                result=make_tool_aborted_before_dispatch(input_data.call_id),
            )
        if isinstance(pre_decision, AskDecision):
            # ponytail: no approval UI is ported, so 'ask' fails closed as a denial.
            # Add an approver callback here when an interactive front-end exists.
            pre_decision = DenyDecision(
                reason=pre_decision.reason or "approval required but no approver is configured",
                info=ToolErrorInfo(name="ApprovalRequired", code="APPROVAL_REQUIRED", reason=pre_decision.reason),
            )
        if isinstance(pre_decision, DenyDecision):
            denial_result = ToolExecutionFailure(
                error=ToolFailure(
                    message=pre_decision.reason,
                    info=pre_decision.info or ToolErrorInfo(name="DenialError", code="DENIED", reason=pre_decision.reason),
                ),
                content=[{"type": "text", "text": f"Error: {pre_decision.reason}"}],
            )
            return PreparedExecution(
                kind="post-result",
                context=run_context,
                tool=tool,
                result=denial_result,
            )

        # Stage 2: Monotonic guards
        for g in self._guards:
            denial_reason = g(run_context)
            if denial_reason:
                denial_result = ToolExecutionFailure(
                    error=ToolFailure(
                        message=denial_reason,
                        info=ToolErrorInfo(name="GuardError", code="GUARD_DENIED", reason=denial_reason),
                    ),
                    content=[{"type": "text", "text": f"Error: {denial_reason}"}],
                )
                return PreparedExecution(
                    kind="post-result",
                    context=run_context,
                    tool=tool,
                    result=denial_result,
                )

        if signal and signal.is_set():
            return PreparedExecution(
                kind="post-result",
                context=run_context,
                tool=tool,
                result=make_tool_aborted_before_dispatch(input_data.call_id),
            )

        return PreparedExecution(
            kind="dispatch",
            context=run_context,
            tool=tool,
        )

    async def dispatch(self, context: ToolRunContext, tool: ToolDefinition) -> ToolExecutionResult:
        """Stage 3: Parameter validation, around-execute wrapper, and body execution."""
        signal = context.signal

        async def invoke_body() -> ToolExecutionResult:
            if signal and signal.is_set():
                return make_tool_aborted_before_dispatch(context.call_id)

            # Parameter validation
            args_payload = context.arguments
            if isinstance(tool.parameters, type) and issubclass(tool.parameters, BaseModel):
                try:
                    args_payload = tool.parameters.model_validate(args_payload)
                except ValidationError as e:
                    return ToolExecutionFailure(
                        error=ToolFailure(
                            message=f"Invalid arguments for tool '{tool.name}': {e}",
                            info=ToolErrorInfo(name="ValidationError", code="INVALID_ARGUMENTS"),
                        ),
                        content=[{"type": "text", "text": f"Error: Invalid arguments: {e}"}],
                    )

            try:
                async def execute_body() -> Any:
                    if tool.execution_kind == "thread":
                        value = await asyncio.to_thread(tool.execute, args_payload, context)
                    else:
                        value = tool.execute(args_payload, context)
                    # Be tolerant of adapters that return an awaitable even
                    # when wrapped by a synchronous compatibility function.
                    return await value if inspect.isawaitable(value) else value

                if tool.timeout_seconds:
                    res_val = await asyncio.wait_for(
                        execute_body(),
                        timeout=tool.timeout_seconds,
                    )
                else:
                    res_val = await execute_body()

                # If cancelled during/after execution -> ABORTED
                if signal and signal.is_set():
                    return make_tool_aborted()

                content = (
                    [{"type": "text", "text": str(res_val)}]
                    if isinstance(res_val, (str, int, float, bool))
                    else ([{"type": "text", "text": str(res_val)}] if res_val is not None else [])
                )

                return ToolExecutionSuccess(
                    value=res_val,
                    content=content,
                    additional_contexts=list(context.additional_contexts),
                    concludes_turn=tool.concludes_turn,
                )
            except asyncio.CancelledError:
                return make_tool_aborted()
            except asyncio.TimeoutError:
                return ToolExecutionFailure(
                    error=ToolFailure(
                        message=f"Tool '{tool.name}' timed out after {tool.timeout_seconds}s",
                        info=ToolErrorInfo(name="TimeoutError", code="TOOL_TIMEOUT"),
                    ),
                    content=[{"type": "text", "text": f"Error: Tool '{tool.name}' timed out."}],
                )
            except Exception as ex:
                return ToolExecutionFailure(
                    error=ToolFailure(
                        message=str(ex),
                        info=ToolErrorInfo(name=type(ex).__name__, code="TOOL_ERROR"),
                    ),
                    content=[{"type": "text", "text": f"Error: {ex}"}],
                )

        exec_result = await self._run_execute_waterfall(context, invoke_body)

        # If cancelled after body invoked, replace success with ABORTED
        if signal and signal.is_set() and not exec_result.is_error:
            exec_result = make_tool_aborted(exec_result)

        return exec_result

    async def finalize(
        self,
        context: ToolRunContext,
        tool: ToolDefinition,
        result: ToolExecutionResult,
    ) -> ToolExecutionResult:
        """Stage 4, 5, & 6: Post-execute waterfall, finalize_content hook, and observers."""
        signal = context.signal

        # Stage 4: tools/post-execute waterfall
        post_result = await self._run_post_execute_waterfall(context, result)

        # If cancelled during post-execute and not error -> ABORTED
        if signal and signal.is_set() and not post_result.is_error:
            post_result = make_tool_aborted(post_result)

        # Stage 5 & 6: finalizeContent & tools/result
        return await self._finalize_and_notify(context, post_result, tool)

    async def execute(self, input_data: ToolExecutionInput) -> ToolExecutionResult:
        """Run the full 5-stage tool execution pipeline."""
        prep = await self.prepare(input_data)
        if prep.kind == "dispatch":
            dispatched = await self.dispatch(prep.context, prep.tool)
            return await self.finalize(prep.context, prep.tool, dispatched)
        else:
            return await self.finalize(prep.context, prep.tool, prep.result)

    # --- Waterfall Runner Helpers (Section 8.5) ---

    async def _run_pre_execute_waterfall(self, context: ToolRunContext) -> PreToolDecision:
        listeners = list(self._pre_execute_listeners)

        async def dispatch_step(index: int) -> PreToolDecision:
            if index >= len(listeners):
                return AllowDecision()
            listener = listeners[index]
            return await listener(context, lambda: dispatch_step(index + 1))

        return await dispatch_step(0)

    async def _run_execute_waterfall(
        self,
        context: ToolRunContext,
        terminal: Callable[[], Awaitable[ToolExecutionResult]],
    ) -> ToolExecutionResult:
        listeners = list(self._execute_listeners)

        async def dispatch_step(index: int) -> ToolExecutionResult:
            if index >= len(listeners):
                return await terminal()
            listener = listeners[index]
            return await listener(context, lambda: dispatch_step(index + 1))

        return await dispatch_step(0)

    async def _run_post_execute_waterfall(
        self,
        context: ToolRunContext,
        current_result: ToolExecutionResult,
    ) -> ToolExecutionResult:
        listeners = list(self._post_execute_listeners)

        async def dispatch_step(index: int, res: ToolExecutionResult) -> ToolExecutionResult:
            if index >= len(listeners):
                return res
            listener = listeners[index]

            async def next_step() -> PostToolDecision:
                return await dispatch_step(index + 1, res)

            decision = await listener(context, res, next_step)
            if hasattr(decision, "kind") and decision.kind == "block":
                return ToolExecutionFailure(
                    error=ToolFailure(
                        message=decision.feedback,
                        info=ToolErrorInfo(name="PostExecutionBlock", code="POST_EXECUTE_BLOCKED"),
                    ),
                    content=[{"type": "text", "text": f"Blocked: {decision.feedback}"}],
                    additional_contexts=list(decision.additional_contexts),
                )
            if hasattr(decision, "kind") and decision.kind == "accept":
                if decision.content is not None:
                    res = res.model_copy(update={"content": decision.content})
                if decision.value is not None and not res.is_error:
                    res = res.model_copy(update={"value": decision.value})
            return res

        return await dispatch_step(0, current_result)

    async def _finalize_and_notify(
        self,
        context: ToolRunContext,
        result: ToolExecutionResult,
        tool: ToolDefinition,
    ) -> ToolExecutionResult:
        finalized_result = result
        # Stage 5: definition-owned finalize_content runs for ALL outcomes
        if tool.finalize_content:
            try:
                transformed_content = tool.finalize_content(context, finalized_result)
                if transformed_content is not None:
                    finalized_result = finalized_result.model_copy(update={"content": transformed_content})
            except Exception:
                # finalize_content must not crash the pipeline
                pass

        # Stage 6: tools/result read-only observation
        for obs in self._result_observers:
            try:
                res = obs(context, finalized_result)
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass

        return finalized_result
