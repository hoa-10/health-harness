"""Agent inbox for managing pending user and step messages.

Derived from packages/core/agent-loop/src/inbox.ts.
Provides durable/in-memory staging of:
- 'next-turn': Messages awaiting subsequent turns (e.g. follow-up user messages).
- 'next-step': Messages staged for the next step boundary (e.g. tool deferred context, steering).
"""

from __future__ import annotations
from typing import Any, Literal

InboxTarget = Literal["next-turn", "next-step"]


class AgentInbox:
    """Manages pending turn and step inputs for an agent loop."""

    def __init__(self) -> None:
        self._next_turn: list[dict[str, Any]] = []
        self._next_step: list[dict[str, Any]] = []

    @property
    def next_turn(self) -> list[dict[str, Any]]:
        """Messages awaiting the next turn."""
        return list(self._next_turn)

    @property
    def next_step(self) -> list[dict[str, Any]]:
        """Messages awaiting the next step boundary."""
        return list(self._next_step)

    @property
    def has_pending(self) -> bool:
        """Whether either queue has pending messages."""
        return bool(self._next_turn or self._next_step)

    def push(self, message: dict[str, Any], target: InboxTarget = "next-turn") -> None:
        """Enqueue a message to the specified target."""
        if target == "next-turn":
            self._next_turn.append(message)
        elif target == "next-step":
            self._next_step.append(message)
        else:
            raise ValueError(f"Unknown inbox target: {target}")

    def claim(self, target: InboxTarget) -> list[dict[str, Any]]:
        """Claim and remove all pending messages for the given target."""
        if target == "next-turn":
            claimed = list(self._next_turn)
            self._next_turn.clear()
            return claimed
        elif target == "next-step":
            claimed = list(self._next_step)
            self._next_step.clear()
            return claimed
        else:
            raise ValueError(f"Unknown inbox target: {target}")

    def clear(self) -> None:
        """Clear all pending messages."""
        self._next_turn.clear()
        self._next_step.clear()
