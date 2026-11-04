"""Base types, requests, and interfaces for LLM adapters in dsh_py.

Derived from packages/llm/llm/src/*.
"""

from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal, Protocol, Sequence, Union
from pydantic import BaseModel, ConfigDict, Field


@dataclass
class LlmRequest:
    """Request payload sent to an LLM provider."""
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    signal: asyncio.Event | None = None


# --- Assistant Stream Events ---

class TextDeltaEvent(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["text-delta"] = "text-delta"
    text: str


class ReasoningDeltaEvent(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["reasoning-delta"] = "reasoning-delta"
    text: str


class ToolCallDeltaEvent(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["tool-call-delta"] = "tool-call-delta"
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""
    # provider data the call must carry back unchanged (Gemini 3: extra_content.google.thought_signature)
    extra_content: dict[str, Any] | None = None


class UsageEvent(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["usage"] = "usage"
    input_tokens: int
    output_tokens: int
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    cache_read_tokens: int | None = None
    cost: float | None = None   # USD, when the provider reports it (OpenRouter)
    model: str | None = None    # model that actually served the request (routers)


class FinishEvent(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["finish"] = "finish"
    reason: Literal["stop", "tool-calls", "max-tokens", "interrupted", "error"]
    error: str | None = None


class LlmRequestError(RuntimeError):
    """Raised when a provider request fails (non-2xx HTTP, transport error,
    or an aborted stream). Carries the raw provider error text so a caller
    (the agent loop, then the CLI) can surface exactly what went wrong
    instead of silently completing an empty turn."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


AssistantStreamEvent = Union[
    TextDeltaEvent,
    ReasoningDeltaEvent,
    ToolCallDeltaEvent,
    UsageEvent,
    FinishEvent,
]


class LlmAdapter(Protocol):
    """Protocol for streaming LLM providers."""

    async def stream(self, request: LlmRequest) -> AsyncIterator[AssistantStreamEvent]:
        """Stream chunks from the model response."""
        ...
