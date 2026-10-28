"""Append-only SessionLog implementation for dsh_py.

Derived from packages/core/session/src/index.ts.
Enforces the fundamental invariants:
1. seq is monotonic starting from 0, assigned exclusively by SessionLog.append().
2. Append-only: no APIs exist to modify or delete committed events.
3. surface_op is allowed only on the 4 surface-eligible event types.
"""

from __future__ import annotations
import time
from typing import Any, Mapping, Sequence

from dsh_py.engine.session.events import (
    BaseSessionEvent,
    CORE_EVENT_CLASS_MAP,
    SessionEvent,
    SessionEventType,
)
from dsh_py.engine.session.surface import SurfaceOp, is_surface_eligible_type


class SessionLog:
    """An append-only log of session events."""

    def __init__(self) -> None:
        self._events: list[BaseSessionEvent] = []

    @property
    def events(self) -> Sequence[BaseSessionEvent]:
        """Read-only view of recorded events in sequence order."""
        return tuple(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def __getitem__(self, index: int) -> BaseSessionEvent:
        return self._events[index]

    def append(
        self,
        event_type: SessionEventType | str,
        data: Mapping[str, Any] | None = None,
        *,
        surface_op: SurfaceOp | None = None,
    ) -> BaseSessionEvent:
        """Append a new event to the log.

        Args:
            event_type: The discriminated event type.
            data: Payload dictionary for the event. Must NOT contain 'seq' or 'time'.
            surface_op: Optional surface operation for model-visible events.

        Returns:
            The committed, frozen SessionEvent.

        Raises:
            ValueError: If 'seq' or 'time' is provided in data.
            ValueError: If surface_op is attached to an ineligible event type.
            KeyError: If event_type is not a recognized core event type.
        """
        payload = dict(data or {})

        # Invariant check: seq cannot be manually assigned
        if "seq" in payload:
            raise ValueError("seq cannot be explicitly provided; it is assigned by SessionLog")
        if "time" in payload:
            raise ValueError("time cannot be explicitly provided; it is assigned by SessionLog")

        # Invariant check: only 4 event types can carry surface_op
        if surface_op is not None and not is_surface_eligible_type(event_type):
            raise ValueError(
                f"surface_op is not permitted on event type '{event_type}'. "
                f"Only surface-eligible types (system/message, user/message, assistant/message, tool/result) can carry surface_op."
            )

        event_cls = CORE_EVENT_CLASS_MAP.get(event_type)
        if event_cls is None:
            raise KeyError(f"Unknown session event type: '{event_type}'")

        next_seq = len(self._events)
        now_ms = int(time.time() * 1000)

        event_dict = {
            **payload,
            "type": event_type,
            "seq": next_seq,
            "time": now_ms,
            "surface_op": surface_op,
        }

        event = event_cls.model_validate(event_dict)
        self._events.append(event)
        return event
