"""Direct execution policy for routed easy and medium requests.

The router has already decided how much effort the request deserves. This
policy gives one general health-data agent the request, its tier prompt, and
the tier's bounded tools. There is no planner, worker hand-off, or second
writer call; the agent's final response is the run answer.
"""

from __future__ import annotations

import time

from dsh_py import prompts as hp
from dsh_py.engine.agent.loop import LlmCallable
from dsh_py.engine.session.log import SessionLog
from dsh_py.orchestration import agents as ha
from dsh_py.state import NodeState, RunState, timeout


async def run_direct(
    state: RunState,
    *,
    level: str,
    session: SessionLog,
    llm: LlmCallable,
    make_registry: ha.MakeRegistry,
) -> None:
    """Run one bounded ReAct agent and write its outcome into ``state``."""
    if level not in {"easy", "medium"}:
        raise ValueError("direct execution supports only easy and medium")

    budget = state.budget
    node = NodeState("direct", ha.GENERAL, state.input.model_input)
    node.status = "running"
    node.started_at = time.time()
    node.attempts = 1
    state.nodes[node.id] = node
    options = getattr(state.input.data, "options", None) or {}
    request = f"{state.input.model_input}\n\n{state.input.clock}"

    session.append("pipeline/step", {
        "stage": "direct/started",
        "data": {"tier": level, "agent": ha.GENERAL},
    })
    try:
        async with timeout(budget.remaining_seconds()):
            result = await ha.run_agent(
                ha.GENERAL,
                level,
                request,
                budget.wrap(llm),
                make_registry,
                hp.DIRECT_MULTIPLE_CHOICE if options else "",
                state.input.output_format,
                node_id=node.id,
                session=session,
            )
        events = result.session.events if result.session else []
        node.tools = ha.tools_called(events)
        node.trace = ha.trace_of(events)
        if result.stop_reason != "completed":
            detail = result.output.strip()[:300]
            raise RuntimeError(
                f"direct agent stopped: {result.stop_reason}" + (f": {detail}" if detail else "")
            )
        if not result.output.strip():
            raise RuntimeError("direct agent produced an empty answer")
        node.conclusion = result.output.strip()
        node.status = "done"
        state.answer = node.conclusion
        session.append("pipeline/step", {
            "stage": "direct/completed",
            "data": {"tier": level, "tools": node.tools},
        })
    except Exception as error:  # noqa: BLE001 - ordinary run failures belong in RunState
        node.status = "failed"
        node.problems = [f"{type(error).__name__}: {error}"]
        state.failure = node.problems[0]
        session.append("pipeline/step", {
            "stage": "direct/failed",
            "data": {"tier": level, "error": state.failure},
        })
    finally:
        node.finished_at = time.time()
