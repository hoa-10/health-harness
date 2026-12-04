"""Tests for ReactLoopAgent turn/step loop.

Corresponds to Milestone 3b in PYTHON_PORT_PLAN.md.
Verifies:
1. Simple text generation: turn/start -> step/start -> assistant/message -> step/end -> turn/end{completed}.
2. Tool call loop: tool/call + tool/result logged between step/start and step/end, model invoked again in step 2.
3. Multi-turn execution.
4. Cancellation during turn produces turn/end with aborted reason.
5. max-tokens finish reason produces turn/end with max-tokens reason.
"""

from __future__ import annotations
import asyncio
import json
from typing import Any
import pytest
from pydantic import BaseModel

from dsh_py.engine.agent import LlmResponse, LoopBudget, ReactLoopAgent
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.system_prompt import SystemPromptAssembly
from dsh_py.engine.tools import ToolRegistry, ToolRunContext, define_tool


class CalculateParams(BaseModel):
    expr: str


def test_default_parallel_tool_pool_is_bounded_for_local_analysis():
    agent = ReactLoopAgent(session=SessionLog())
    assert agent.max_parallel_tool_calls == 4


@pytest.mark.asyncio
async def test_simple_text_response_event_sequence():
    """Mock LLM returns simple text -> verifies exact event sequence."""
    session = SessionLog()
    prompt = SystemPromptAssembly()
    prompt.register_section("role", order=0, text="You are a helpful assistant.")

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        return LlmResponse(
            message={
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello, how can I help you?"}],
            },
            finish_reason="stop",
        )

    agent = ReactLoopAgent(
        session=session,
        llm=mock_llm,
        system_prompt=prompt,
    )

    agent.followup("Hello!")
    await agent.kick()

    event_types = [e.type for e in session.events]
    expected_types = [
        "turn/start",
        "step/start",
        "system/message",
        "user/message",
        "assistant/message",
        "step/end",
        "turn/end",
    ]
    assert event_types == expected_types

    turn_end = session.events[-1]
    assert turn_end.type == "turn/end"
    assert turn_end.reason.kind == "completed"
    assert turn_end.turn == 1


@pytest.mark.asyncio
async def test_tool_call_multi_step_loop():
    """Mock LLM returns tool call in step 1, then text in step 2."""
    session = SessionLog()
    registry = ToolRegistry()

    tool_executed = False

    async def calc_exec(params: CalculateParams, ctx: ToolRunContext) -> str:
        nonlocal tool_executed
        tool_executed = True
        return "42"

    registry.register(define_tool(
        name="calculate",
        description="Compute mathematical expression",
        parameters=CalculateParams,
        execute=calc_exec,
    ))

    step_counter = 0

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        nonlocal step_counter
        step_counter += 1

        if step_counter == 1:
            # Step 1: Model asks to call the calculate tool
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "call-calc-1",
                            "name": "calculate",
                            "arguments": '{"expr": "6 * 7"}',
                        }
                    ],
                },
                finish_reason="tool_calls",
            )
        else:
            # Step 2: Model sees the tool result in conversation history and produces final answer
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [{"type": "text", "text": "The answer is 42."}],
                },
                finish_reason="stop",
            )

    prompt = SystemPromptAssembly()
    prompt.register_section("role", order=0, text="You are a calculator.")

    agent = ReactLoopAgent(
        session=session,
        registry=registry,
        system_prompt=prompt,
        llm=mock_llm,
    )

    agent.followup("What is 6 * 7?")
    await agent.kick()

    assert tool_executed is True
    assert step_counter == 2

    event_types = [e.type for e in session.events]
    expected_sequence = [
        "turn/start",
        # Step 1
        "step/start",
        "system/message",
        "user/message",
        "assistant/message",
        "tool/call",
        "tool/result",
        "step/end",
        # Step 2
        "step/start",
        "assistant/message",
        "step/end",
        # Turn finish
        "turn/end",
    ]
    assert event_types == expected_sequence

    # Verify tool result has the returned value
    tool_res_event = [e for e in session.events if e.type == "tool/result"][0]
    assert tool_res_event.message["tool_call_id"] == "call-calc-1"
    assert tool_res_event.message["content"] == [{"type": "text", "text": "42"}]


@pytest.mark.asyncio
async def test_multi_turn_execution():
    """Agent executes across multiple separate turns with advancing turn numbers."""
    session = SessionLog()

    turn_counter = 0

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        nonlocal turn_counter
        turn_counter += 1
        return LlmResponse(
            message={
                "role": "assistant",
                "content": [{"type": "text", "text": f"Response {turn_counter}"}],
            },
            finish_reason="stop",
        )

    agent = ReactLoopAgent(
        session=session,
        llm=mock_llm,
    )

    # Turn 1
    agent.followup("Turn 1 prompt")
    await agent.kick()

    # Turn 2
    agent.followup("Turn 2 prompt")
    await agent.kick()

    turns_started = [e for e in session.events if e.type == "turn/start"]
    turns_ended = [e for e in session.events if e.type == "turn/end"]

    assert len(turns_started) == 2
    assert len(turns_ended) == 2
    assert turns_started[0].turn == 1
    assert turns_started[1].turn == 2


@pytest.mark.asyncio
async def test_max_tokens_turn_end_reason():
    """When LLM returns max_tokens, turn ends with max-tokens reason."""
    session = SessionLog()

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        return LlmResponse(
            message={
                "role": "assistant",
                "content": [{"type": "text", "text": "Truncated output..."}],
            },
            finish_reason="max_tokens",
        )

    agent = ReactLoopAgent(session=session, llm=mock_llm)
    agent.followup("Generate a long story")
    await agent.kick()

    turn_end = [e for e in session.events if e.type == "turn/end"][0]
    assert turn_end.reason.kind == "max-tokens"


@pytest.mark.asyncio
async def test_max_tokens_uses_one_bounded_conclusion_recovery_when_a_step_remains():
    """A capped partial reply gets one tool-free chance to state its conclusion."""
    session = SessionLog()
    calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        calls.append((messages, tools))
        if len(calls) == 1:
            return LlmResponse(
                message={"role": "assistant", "content": [{"type": "text", "text": "Long partial analysis"}]},
                finish_reason="max_tokens",
            )
        return LlmResponse(
            message={"role": "assistant", "content": [{"type": "text", "text": "Answer: C"}]},
        )

    agent = ReactLoopAgent(
        session=session,
        llm=mock_llm,
        loop_budget=LoopBudget(max_steps=3, max_recovery_attempts=1),
    )
    agent.followup("Choose one answer")
    await agent.kick()

    assert len(calls) == 2
    assert calls[1][1] == []
    recovery_text = str(calls[1][0][-1])
    assert "concise final conclusion" in recovery_text
    turn_end = [e for e in session.events if e.type == "turn/end"][0]
    assert turn_end.reason.kind == "completed"


@pytest.mark.asyncio
async def test_agent_cancellation():
    """Cancelling during execution stops the loop and marks turn aborted."""
    session = SessionLog()

    async def slow_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        await asyncio.sleep(0.05)
        return LlmResponse(
            message={"role": "assistant", "content": [{"type": "text", "text": "done"}]},
        )

    agent = ReactLoopAgent(session=session, llm=slow_llm)
    agent.followup("Cancel me")

    kick_task = asyncio.create_task(agent.kick())
    await asyncio.sleep(0.01)
    agent.cancel()

    await kick_task

    turn_end = [e for e in session.events if e.type == "turn/end"][0]
    assert turn_end.reason.kind == "aborted"


@pytest.mark.asyncio
async def test_loop_budget_blocks_repeated_tool_call_and_forces_final_step():
    """A repeated action is a terminal no-progress signal, not another real tool execution."""
    session = SessionLog()
    registry = ToolRegistry()
    executed: list[str] = []

    async def calc_exec(params: CalculateParams, ctx: ToolRunContext) -> str:
        executed.append(params.expr)
        return "42"

    registry.register(define_tool(
        name="calculate", description="Calculate", parameters=CalculateParams, execute=calc_exec,
    ))
    calls = 0
    tools_seen: list[int] = []

    async def looping_llm(messages, tools, signal):
        nonlocal calls
        calls += 1
        tools_seen.append(len(tools))
        if calls <= 2:
            return LlmResponse(message={"role": "assistant", "content": [{
                "type": "tool-call", "id": f"c{calls}", "name": "calculate",
                "arguments": '{"expr": "6 * 7"}',
            }]})
        return LlmResponse(message={"role": "assistant", "content": [
            {"type": "text", "text": "42"}
        ]})

    agent = ReactLoopAgent(
        session=session,
        registry=registry,
        llm=looping_llm,
        loop_budget=LoopBudget(max_steps=5, max_tool_calls=2, max_tool_errors=1,
                               max_no_progress_steps=1),
    )
    agent.followup("calculate")
    await agent.kick()

    assert executed == ["6 * 7"]
    assert tools_seen == [1, 1, 0]
    errors = [e for e in session.events if e.type == "tool/result" and e.message["is_error"]]
    observation = json.loads(errors[0].message["content"][0]["text"])
    assert observation["code"] == "REPEATED_TOOL_CALL"
    assert observation["retryable"] is False
    assert observation["required_action"] == "return_conclusion"


@pytest.mark.asyncio
async def test_retryable_tool_failure_is_returned_to_model_then_alternative_tool_recovers():
    """One retryable failure gets a bounded recovery round, even at the easy error limit."""
    session = SessionLog()
    registry = ToolRegistry()
    executed: list[str] = []

    async def broken_exec(params: CalculateParams, ctx: ToolRunContext) -> str:
        executed.append("broken")
        raise ValueError("metric is unavailable in this source")

    async def fallback_exec(params: CalculateParams, ctx: ToolRunContext) -> str:
        executed.append("fallback")
        return "42"

    registry.register(define_tool(
        name="broken_lookup", description="Primary lookup", parameters=CalculateParams,
        execute=broken_exec,
    ))
    registry.register(define_tool(
        name="fallback_lookup", description="Alternative lookup", parameters=CalculateParams,
        execute=fallback_exec,
    ))
    model_calls = 0

    async def healing_llm(messages, tools, signal):
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            return LlmResponse(message={"role": "assistant", "content": [{
                "type": "tool-call", "id": "bad", "name": "broken_lookup",
                "arguments": '{"expr": "steps"}',
            }]})
        if model_calls == 2:
            tool_message = next(message for message in reversed(messages) if message["role"] == "tool")
            observation = json.loads(tool_message["content"][0]["text"])
            assert observation["status"] == "error"
            assert observation["failed_tool"] == "broken_lookup"
            assert observation["required_action"] == "analyze_and_choose_alternative"
            assert observation["recovery"]["do_not_repeat_exact_call"] is True
            assert observation["recovery"]["available_tools"] == ["fallback_lookup"]
            assert {tool["name"] for tool in tools} == {"broken_lookup", "fallback_lookup"}
            return LlmResponse(message={"role": "assistant", "content": [{
                "type": "tool-call", "id": "good", "name": "fallback_lookup",
                "arguments": '{"expr": "steps"}',
            }]})
        return LlmResponse(message={"role": "assistant", "content": [
            {"type": "text", "text": "The supported result is 42."}
        ]})

    agent = ReactLoopAgent(
        session=session, registry=registry, llm=healing_llm,
        loop_budget=LoopBudget(
            max_steps=4, max_tool_calls=2, max_tool_errors=1,
            max_no_progress_steps=1, max_recovery_attempts=1,
        ),
    )
    agent.followup("look up steps")
    await agent.kick()

    assert executed == ["broken", "fallback"]
    assert model_calls == 3
    assert agent._runtime.recovery_attempts == 1


@pytest.mark.asyncio
async def test_self_healing_stops_after_recovery_budget_is_exhausted():
    """A failed fallback forces a final answer instead of starting an unbounded repair loop."""
    session = SessionLog()
    registry = ToolRegistry()

    async def always_fails(params: CalculateParams, ctx: ToolRunContext) -> str:
        raise RuntimeError(f"cannot read {params.expr}")

    for name in ("first_lookup", "second_lookup", "third_lookup"):
        registry.register(define_tool(
            name=name, description=name, parameters=CalculateParams, execute=always_fails,
        ))
    model_calls = 0
    tools_seen: list[int] = []

    async def llm(messages, tools, signal):
        nonlocal model_calls
        model_calls += 1
        tools_seen.append(len(tools))
        if model_calls <= 2:
            name = "first_lookup" if model_calls == 1 else "second_lookup"
            return LlmResponse(message={"role": "assistant", "content": [{
                "type": "tool-call", "id": f"c{model_calls}", "name": name,
                "arguments": '{"expr": "steps"}',
            }]})
        return LlmResponse(message={"role": "assistant", "content": [{
            "type": "text", "text": "The data could not be retrieved reliably."
        }]})

    agent = ReactLoopAgent(
        session=session, registry=registry, llm=llm,
        loop_budget=LoopBudget(
            max_steps=5, max_tool_calls=3, max_tool_errors=1,
            max_no_progress_steps=1, max_recovery_attempts=1,
        ),
    )
    agent.followup("look up steps")
    await agent.kick()

    assert model_calls == 3
    assert tools_seen == [3, 3, 0]
    assert agent._runtime.terminal_code == "TOOL_ERROR_BUDGET_EXHAUSTED"


@pytest.mark.asyncio
async def test_loop_budget_caps_a_multi_call_batch():
    """One model response cannot bypass the run's tool budget by emitting a large batch."""
    session = SessionLog()
    registry = ToolRegistry()
    executed: list[str] = []

    async def calc_exec(params: CalculateParams, ctx: ToolRunContext) -> str:
        executed.append(params.expr)
        return params.expr

    registry.register(define_tool(
        name="calculate", description="Calculate", parameters=CalculateParams, execute=calc_exec,
    ))
    call = 0

    async def llm(messages, tools, signal):
        nonlocal call
        call += 1
        if call == 1:
            return LlmResponse(message={"role": "assistant", "content": [
                {"type": "tool-call", "id": "c1", "name": "calculate", "arguments": '{"expr": "one"}'},
                {"type": "tool-call", "id": "c2", "name": "calculate", "arguments": '{"expr": "two"}'},
            ]})
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": "done"}]})

    agent = ReactLoopAgent(
        session=session, registry=registry, llm=llm,
        loop_budget=LoopBudget(max_steps=3, max_tool_calls=1, max_tool_errors=1,
                               max_no_progress_steps=1),
    )
    agent.followup("run")
    await agent.kick()

    assert executed == ["one"]
    errors = [e for e in session.events if e.type == "tool/result" and e.message["is_error"]]
    assert json.loads(errors[0].message["content"][0]["text"])["code"] == "TOOL_CALL_BUDGET_EXHAUSTED"


@pytest.mark.asyncio
async def test_context_budget_compacts_old_tool_transcript_into_fact_ledger():
    """Large old observations are deterministically clipped before the next model request."""
    session = SessionLog()
    registry = ToolRegistry()

    async def calc_exec(params: CalculateParams, ctx: ToolRunContext) -> str:
        return "x" * 4000

    registry.register(define_tool(
        name="calculate", description="Calculate", parameters=CalculateParams, execute=calc_exec,
    ))
    seen: list[list[dict[str, Any]]] = []

    async def llm(messages, tools, signal):
        seen.append(messages)
        if len(seen) == 1:
            return LlmResponse(message={"role": "assistant", "content": [{
                "type": "tool-call", "id": "large", "name": "calculate", "arguments": '{"expr": "large"}',
            }]})
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": "done"}]})

    agent = ReactLoopAgent(
        session=session, registry=registry, llm=llm,
        loop_budget=LoopBudget(max_steps=3, max_tool_calls=2, max_tool_errors=1,
                               max_no_progress_steps=2, max_context_tokens=500,
                               compact_at_fraction=0.5),
    )
    agent.followup("use the large tool")
    await agent.kick()

    second = json.dumps(seen[1], ensure_ascii=False)
    assert "CONTEXT_FACT_LEDGER" in second
    assert "x" * 1000 not in second
    assert len(second) < 2000


# --- digests, budget notes, final checks, repeated calls --------------------------------------------------

def _calc_agent(llm, results: list[str], **budget: Any) -> tuple[ReactLoopAgent, SessionLog]:
    """An agent whose `calculate` tool returns `results` in turn."""
    session, registry, out = SessionLog(), ToolRegistry(), iter(results)

    async def calc_exec(params: CalculateParams, ctx: ToolRunContext) -> str:
        return next(out)

    registry.register(define_tool(name="calculate", description="Calculate", parameters=CalculateParams,
                                  execute=calc_exec))
    return ReactLoopAgent(session=session, registry=registry, llm=llm, loop_budget=LoopBudget(**budget)), session


def _call(expr: str, call_id: str) -> LlmResponse:
    return LlmResponse(message={"role": "assistant", "content": [{
        "type": "tool-call", "id": call_id, "name": "calculate", "arguments": json.dumps({"expr": expr})}]})


def _say(text: str) -> LlmResponse:
    return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": text}]})


def test_a_digest_keeps_the_numbers_of_a_json_result_and_the_conclusions_of_a_delegation():
    from dsh_py.engine.agent.loop import digest_tool_result
    big = json.dumps({"metric": "rhr", "summary": {"mean": 61.4, "n": 28}, "days": [{"d": i} for i in range(50)]})
    assert digest_tool_result("[F2] " + big) == "[F2] metric=rhr; summary.mean=61.4; summary.n=28; days=[50 items]"
    tasks = "What each task concluded:\n\nTASK a (x): q\nCONCLUSION: up 5%\nEVIDENCE: long text\nNOT DELIVERED: hrv"
    assert digest_tool_result(tasks) == "TASK a (x): q\nCONCLUSION: up 5%\nNOT DELIVERED: hrv"
    assert len(digest_tool_result("y" * 5000)) < 410


@pytest.mark.asyncio
async def test_old_results_are_digested_in_place_and_the_recent_ones_stay_whole():
    seen: list[list[dict[str, Any]]] = []
    results = [json.dumps({"i": i, "pad": "p" * 1500}) for i in range(5)]

    async def llm(messages, tools, signal):
        seen.append(messages)
        n = len(seen)
        return _call(f"e{n}", f"c{n}") if n <= 5 else _say("done")

    agent, _ = _calc_agent(llm, results, max_steps=8, max_tool_calls=8, max_context_tokens=3000,
                           compact_at_fraction=0.7)
    agent.followup("go")
    await agent.kick()
    last = seen[-1]
    tool_texts = [json.dumps(m["content"]) for m in last if m["role"] == "tool"]
    assert len(tool_texts) == 5                                           # every call keeps its result, in place
    assert all("digest of an earlier result" in t for t in tool_texts[:2])
    assert all("digest" not in t and "p" * 1500 in t for t in tool_texts[2:])
    assert "i=0" in tool_texts[0]                                         # the digest keeps the numbers
    # once digested, a result stays digested: the prefix sent to the model does not change between steps
    first_digest_step = next(i for i, msgs in enumerate(seen) if "digest of" in json.dumps(msgs))
    assert json.dumps(seen[first_digest_step][:3]) == json.dumps(seen[-1][:3])


@pytest.mark.asyncio
async def test_the_model_is_told_the_budget_it_has_left_after_tool_results():
    seen = []

    async def llm(messages, tools, signal):
        seen.append(messages)
        return _call("1+1", "c1") if len(seen) == 1 else _say("2")

    agent, session = _calc_agent(llm, ["2"], max_steps=4, max_tool_calls=3)
    agent.followup("add")
    await agent.kick()
    assert "[budget left: 2 tool calls, 2 replies that may still call tools]" in json.dumps(seen[1][-1])
    stored = next(e for e in session.events if e.type == "tool/result").message["content"]
    assert "budget left" not in json.dumps(stored)                       # model-facing only


@pytest.mark.asyncio
async def test_a_repeated_call_is_answered_without_spending_the_budget():
    calls = 0

    async def llm(messages, tools, signal):
        nonlocal calls
        calls += 1
        return _call("same", f"c{calls}") if calls <= 3 else _say("done")

    agent, session = _calc_agent(llm, ["r1", "r2", "r3"], max_steps=6, max_tool_calls=1, strict_final=False,
                                 block_repeated_tool_calls=False)
    agent.followup("go")
    await agent.kick()
    results = [e for e in session.events if e.type == "tool/result"]
    assert len(results) == 3 and not any(r.message.get("is_error") for r in results)


@pytest.mark.asyncio
async def test_a_final_reply_that_fails_the_check_goes_back_once_then_stands():
    replies = iter(["no answer line", "still none", "never asked"])
    seen = []

    async def llm(messages, tools, signal):
        seen.append(messages)
        return _say(next(replies))

    def check(text: str) -> list[str]:
        return [] if "Answer:" in text else ["end with `Answer: <letter>`"]

    agent = ReactLoopAgent(session=SessionLog(), llm=llm, check_final=check, max_final_checks=1)
    agent.followup("question")
    await agent.kick()
    assert len(seen) == 2                                                 # one fix, then the reply stands
    assert "Your answer was not accepted yet" in json.dumps(seen[1][-1]) and "Answer: <letter>" in json.dumps(seen[1][-1])
    assert any(getattr(e, "stage", "") == "final/check" for e in agent.session.events)
