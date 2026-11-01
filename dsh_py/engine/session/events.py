"""Core session event vocabulary for dsh_py.

Derived directly from packages/core/session/src/types.ts and known-event-types.ts.
Contains the 13 core events that form the immutable session log spine.
"""

from __future__ import annotations
from typing import Annotated, Any, Literal, Union
from pydantic import BaseModel, ConfigDict, Field
from dsh_py.engine.session.surface import SurfaceOp, is_surface_eligible_type


# --- Branded ID types (Section 8.2: class con của str) ---

class SessionId(str):
    """Stable identifier for a Session."""
    pass


class MessageId(str):
    """Stable identifier for a Message."""
    pass


class ToolCallId(str):
    """Identifier correlating a tool call with its tool result."""
    pass


# --- TurnEndReason: Union đóng 6 biến thể (Section 5.1) ---

class CompletedReason(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["completed"] = "completed"


class AbortedReason(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["aborted"] = "aborted"
    reason: Any = "user"


class BlockedReason(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["blocked"] = "blocked"


class ErrorReason(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["error"] = "error"
    error: dict[str, Any]


class MaxTokensReason(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["max-tokens"] = "max-tokens"


class InterruptedReason(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["interrupted"] = "interrupted"


TurnEndReason = Annotated[
    Union[
        CompletedReason,
        AbortedReason,
        BlockedReason,
        ErrorReason,
        MaxTokensReason,
        InterruptedReason,
    ],
    Field(discriminator="kind"),
]


# --- Base Session Event ---

class BaseSessionEvent(BaseModel):
    """Base model for all session events.
    
    seq and time are assigned strictly by SessionLog.append().
    """
    model_config = ConfigDict(frozen=True)

    seq: int = Field(ge=0, description="Monotonic sequence number starting from 0")
    time: int = Field(description="Unix timestamp in milliseconds")
    surface_op: SurfaceOp | None = Field(default=None, description="Surface operation if model-visible")


# --- The 13 Core Event Models ---

class TurnStartEvent(BaseSessionEvent):
    type: Literal["turn/start"] = "turn/start"
    turn: int = Field(ge=0)


class TurnEndEvent(BaseSessionEvent):
    type: Literal["turn/end"] = "turn/end"
    turn: int = Field(ge=0)
    reason: TurnEndReason


class StepStartEvent(BaseSessionEvent):
    type: Literal["step/start"] = "step/start"
    turn: int = Field(ge=0)
    step: int = Field(ge=0)


class StepEndEvent(BaseSessionEvent):
    type: Literal["step/end"] = "step/end"
    turn: int = Field(ge=0)
    step: int = Field(ge=0)


class UserMessageEvent(BaseSessionEvent):
    type: Literal["user/message"] = "user/message"
    message: dict[str, Any]


class SystemMessageEvent(BaseSessionEvent):
    type: Literal["system/message"] = "system/message"
    turn: int = Field(ge=0)
    step: int = Field(ge=0)
    message: dict[str, Any]


class AssistantMessageEvent(BaseSessionEvent):
    type: Literal["assistant/message"] = "assistant/message"
    turn: int = Field(ge=0)
    step: int = Field(ge=0)
    message: dict[str, Any]
    stream: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
    interrupted: bool = False


class AssistantAttemptEvent(BaseSessionEvent):
    type: Literal["assistant/attempt"] = "assistant/attempt"
    turn: int = Field(ge=0)
    step: int = Field(ge=0)
    stream: list[dict[str, Any]] = Field(default_factory=list)


class ToolCallEvent(BaseSessionEvent):
    type: Literal["tool/call"] = "tool/call"
    turn: int = Field(ge=0)
    step: int = Field(ge=0)
    call_id: str
    name: str
    arguments: str  # Raw JSON string as produced by LLM (unparsed)


class ToolResultEvent(BaseSessionEvent):
    type: Literal["tool/result"] = "tool/result"
    turn: int = Field(ge=0)
    step: int = Field(ge=0)
    message: dict[str, Any]
    error: dict[str, Any] | None = None
    meta: Any = None


class RequestHeaderEvent(BaseSessionEvent):
    type: Literal["request/header"] = "request/header"
    header: dict[str, Any]
    reason: Literal["initial", "resume", "change", "series"]
    starts_series: bool = False


class RequestContextEvent(BaseSessionEvent):
    type: Literal["request/context"] = "request/context"
    provider: str
    model: str
    context_window: int | None = None
    system_prompt_update: str | None = None


class SessionEndSeedEvent(BaseSessionEvent):
    type: Literal["session/end-seed"] = "session/end-seed"
    inherited: bool = False


class RouteDecisionEvent(BaseSessionEvent):
    """Log-only: the task tier chosen before execution (dsh_py/orchestration/router.py)."""
    type: Literal["route/decision"] = "route/decision"
    tier: Literal["easy", "medium", "hard", "lead"]
    jev_tier: str | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    model: str | None = None
    cost: float | None = None
    error: str | None = None
    forced: bool = False


class PipelineStepEvent(BaseSessionEvent):
    """Log-only trace of the planned pipeline (dsh_py/orchestration/planned.py):
    plan, node attempts, merge, output judge."""
    type: Literal["pipeline/step"] = "pipeline/step"
    stage: str
    data: dict[str, Any] = Field(default_factory=dict)


class LlmAttemptEvent(BaseSessionEvent):
    """Log-only record of one backend/model attempt; never contains credentials."""
    type: Literal["llm/attempt"] = "llm/attempt"
    role: str
    provider: str
    model: str
    outcome: Literal["success", "failure", "skipped"]
    reason: str | None = None
    elapsed_ms: float = Field(ge=0)


SessionEvent = Annotated[
    Union[
        TurnStartEvent,
        TurnEndEvent,
        StepStartEvent,
        StepEndEvent,
        UserMessageEvent,
        SystemMessageEvent,
        AssistantMessageEvent,
        AssistantAttemptEvent,
        ToolCallEvent,
        ToolResultEvent,
        RequestHeaderEvent,
        RequestContextEvent,
        SessionEndSeedEvent,
        RouteDecisionEvent,
        PipelineStepEvent,
        LlmAttemptEvent,
    ],
    Field(discriminator="type"),
]

SessionEventType = Literal[
    "turn/start",
    "turn/end",
    "step/start",
    "step/end",
    "user/message",
    "system/message",
    "assistant/message",
    "assistant/attempt",
    "tool/call",
    "tool/result",
    "request/header",
    "request/context",
    "session/end-seed",
    "route/decision",
    "pipeline/step",
    "llm/attempt",
]

CORE_EVENT_CLASS_MAP: dict[str, type[BaseSessionEvent]] = {
    "turn/start": TurnStartEvent,
    "turn/end": TurnEndEvent,
    "step/start": StepStartEvent,
    "step/end": StepEndEvent,
    "user/message": UserMessageEvent,
    "system/message": SystemMessageEvent,
    "assistant/message": AssistantMessageEvent,
    "assistant/attempt": AssistantAttemptEvent,
    "tool/call": ToolCallEvent,
    "tool/result": ToolResultEvent,
    "request/header": RequestHeaderEvent,
    "request/context": RequestContextEvent,
    "session/end-seed": SessionEndSeedEvent,
    "route/decision": RouteDecisionEvent,
    "pipeline/step": PipelineStepEvent,
    "llm/attempt": LlmAttemptEvent,
}
