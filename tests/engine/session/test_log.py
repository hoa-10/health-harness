"""Tests for Milestone 0: Session event log invariants and models."""

import pytest
from dsh_py.engine.session.events import (
    TurnStartEvent,
    TurnEndEvent,
    StepStartEvent,
    StepEndEvent,
    UserMessageEvent,
    CompletedReason,
)
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.session.surface import ReplaceSurfaceOp


def test_append_events_monotonic_seq() -> None:
    """Append 5 events and verify monotonic seq starting from 0."""
    log = SessionLog()

    e0 = log.append("turn/start", {"turn": 0})
    e1 = log.append("step/start", {"turn": 0, "step": 0})
    e2 = log.append("user/message", {"message": {"role": "user", "content": "hello"}}, surface_op="append")
    e3 = log.append("step/end", {"turn": 0, "step": 0})
    e4 = log.append("turn/end", {"turn": 0, "reason": {"kind": "completed"}})

    assert len(log) == 5
    assert [e.seq for e in log.events] == [0, 1, 2, 3, 4]
    assert isinstance(e0, TurnStartEvent)
    assert isinstance(e1, StepStartEvent)
    assert isinstance(e2, UserMessageEvent)
    assert isinstance(e3, StepEndEvent)
    assert isinstance(e4, TurnEndEvent)
    assert isinstance(e4.reason, CompletedReason)

    # Verify order preservation and time assignment
    assert log[0].type == "turn/start"
    assert log[1].type == "step/start"
    assert log[2].type == "user/message"
    assert log[3].type == "step/end"
    assert log[4].type == "turn/end"
    assert all(e.time > 0 for e in log.events)


def test_cannot_assign_manual_seq_or_time() -> None:
    """Manual seq or time in payload must be rejected."""
    log = SessionLog()

    with pytest.raises(ValueError, match="seq cannot be explicitly provided"):
        log.append("turn/start", {"turn": 0, "seq": 99})

    with pytest.raises(ValueError, match="time cannot be explicitly provided"):
        log.append("turn/start", {"turn": 0, "time": 123456})


def test_append_only_immutability() -> None:
    """Verify log exposes no mutating methods (pop, remove, clear, delete)."""
    log = SessionLog()
    log.append("turn/start", {"turn": 0})

    assert not hasattr(log, "pop")
    assert not hasattr(log, "remove")
    assert not hasattr(log, "clear")
    assert not hasattr(log, "delete")

    # Verify events tuple cannot be mutated in place
    events = log.events
    assert isinstance(events, tuple)
    with pytest.raises(TypeError):
        events[0] = None  # type: ignore[index]

    # Verify event objects are frozen Pydantic models
    with pytest.raises(Exception):
        log[0].turn = 999  # type: ignore[misc]


def test_surface_op_restrictions() -> None:
    """Only the 4 surface-eligible event types may carry a surface_op."""
    log = SessionLog()

    # Valid: user/message with 'append'
    e_user = log.append("user/message", {"message": {"role": "user", "content": "hi"}}, surface_op="append")
    assert e_user.surface_op == "append"

    # Valid: user/message with ReplaceSurfaceOp
    e_replace = log.append(
        "user/message",
        {"message": {"role": "user", "content": "new"}},
        surface_op=ReplaceSurfaceOp(start_seq=0, end_seq=0),
    )
    assert isinstance(e_replace.surface_op, ReplaceSurfaceOp)

    # Invalid: turn/start cannot have surface_op
    with pytest.raises(ValueError, match="surface_op is not permitted on event type 'turn/start'"):
        log.append("turn/start", {"turn": 0}, surface_op="append")

    # Invalid: tool/call is log-only, not surface-eligible (only tool/result is surface-eligible)
    with pytest.raises(ValueError, match="surface_op is not permitted on event type 'tool/call'"):
        log.append(
            "tool/call",
            {"turn": 0, "step": 0, "call_id": "call_1", "name": "test", "arguments": "{}"},
            surface_op="append",
        )
