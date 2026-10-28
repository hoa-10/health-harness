"""Surface layer definitions on top of the session event log.

The surface represents events that produce LLM messages. The append-only
log remains the underlying source of truth.
"""

from __future__ import annotations
from typing import Literal, Union
from pydantic import BaseModel, ConfigDict, Field

SURFACE_EVENT_TYPES: frozenset[str] = frozenset([
    "system/message",
    "user/message",
    "assistant/message",
    "tool/result",
])


def is_surface_eligible_type(event_type: str) -> bool:
    """Return True if event_type can produce a model-visible message."""
    return event_type in SURFACE_EVENT_TYPES


class ReplaceSurfaceOp(BaseModel):
    """Replaces an existing contiguous range of surface nodes [start_seq, end_seq]."""
    model_config = ConfigDict(frozen=True)

    op: Literal["replace"] = "replace"
    start_seq: int = Field(ge=0)
    end_seq: int = Field(ge=0)


SurfaceOp = Union[Literal["append"], ReplaceSurfaceOp]
SurfaceOpType = Union[Literal["append"], ReplaceSurfaceOp]
