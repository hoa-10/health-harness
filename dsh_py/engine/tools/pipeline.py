"""Tool execution pipeline contracts, results, and cancellation types.

Derived from packages/core/tools/src/types.ts and index.ts.
"""

from __future__ import annotations
import asyncio
from typing import Any, Callable, Literal, Union
from pydantic import BaseModel, ConfigDict, Field
from dsh_py.engine.tools.schema import ToolRunContext

TOOL_ABORTED = "ABORTED"
TOOL_ABORTED_BEFORE_DISPATCH = "ABORTED_BEFORE_DISPATCH"


class ToolNotFoundError(Exception):
    """Raised when the model requests an unregistered tool."""

    def __init__(self, tool_name: str, message: str | None = None) -> None:
        msg = message or f"unknown tool \"{tool_name}\""
        super().__init__(msg)
        self.tool_name = tool_name
        self.code = "UNKNOWN_TOOL"


class ToolErrorInfo(BaseModel):
    """Structured error information alongside the human message."""
    model_config = ConfigDict(frozen=True)

    name: str
    code: str
    reason: str | None = None


class ToolFailure(BaseModel):
    """Failure detail for a failed tool invocation."""
    model_config = ConfigDict(frozen=True)

    message: str
    info: ToolErrorInfo | None = None


class ToolExecutionInput(BaseModel):
    """Caller input to ToolRuntime.execute()."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    call_id: str
    root_call_id: str | None = None
    name: str
    # Parsed JSON — usually a dict, but invalid JSON stays the raw string (and
    # a non-object JSON value stays as-is) so schema validation reports it.
    arguments: Any
    agent: str | None = None
    signal: asyncio.Event | None = None


class ToolExecutionSuccess(BaseModel):
    """Successful tool execution outcome."""
    model_config = ConfigDict(frozen=True)

    is_error: Literal[False] = False
    value: Any = None
    content: list[dict[str, Any]] = Field(default_factory=list)
    meta: Any = None
    additional_contexts: list[dict[str, Any]] = Field(default_factory=list)
    concludes_turn: bool = False


class ToolExecutionFailure(BaseModel):
    """Failed tool execution outcome."""
    model_config = ConfigDict(frozen=True)

    is_error: Literal[True] = True
    error: ToolFailure
    content: list[dict[str, Any]] = Field(default_factory=list)
    meta: Any = None
    additional_contexts: list[dict[str, Any]] = Field(default_factory=list)
    concludes_turn: bool = False


ToolExecutionResult = Union[ToolExecutionSuccess, ToolExecutionFailure]

# Public architecture names. The longer names remain compatibility aliases for
# callers that need to emphasize the registry execution boundary.
ToolCall = ToolExecutionInput
ToolResult = ToolExecutionResult


# --- Pipeline decisions ---

class AllowDecision(BaseModel):
    kind: Literal["allow"] = "allow"


class DenyDecision(BaseModel):
    kind: Literal["deny"] = "deny"
    reason: str
    info: ToolErrorInfo | None = None


class CancelDecision(BaseModel):
    kind: Literal["cancel"] = "cancel"


class AskDecision(BaseModel):
    kind: Literal["ask"] = "ask"
    reason: str | None = None


PreToolDecision = Union[AllowDecision, DenyDecision, CancelDecision, AskDecision]


class AcceptDecision(BaseModel):
    kind: Literal["accept"] = "accept"
    content: list[dict[str, Any]] | None = None
    value: Any = None


class BlockDecision(BaseModel):
    kind: Literal["block"] = "block"
    feedback: str
    additional_contexts: list[dict[str, Any]] = Field(default_factory=list)


PostToolDecision = Union[AcceptDecision, BlockDecision]


def make_tool_aborted_before_dispatch(call_id: str = "") -> ToolExecutionFailure:
    """Outcome when execution is cancelled before the tool body runs."""
    return ToolExecutionFailure(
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


def make_tool_aborted(prior_result: ToolExecutionResult | None = None) -> ToolExecutionFailure:
    """Outcome when execution is cancelled after tool body started/completed."""
    return ToolExecutionFailure(
        error=ToolFailure(
            message="Tool execution was cancelled during or after execution",
            info=ToolErrorInfo(
                name="AbortError",
                code=TOOL_ABORTED,
                reason="cancelled after tool body started",
            ),
        ),
        content=[{"type": "text", "text": "Error: Tool execution was aborted."}],
        additional_contexts=prior_result.additional_contexts if prior_result else [],
    )
