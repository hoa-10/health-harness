"""Regression tests for the review fixes: wire serialization, 'ask' fail-closed,
invalid tool-call JSON, interrupted streams, and signal-driven shell kill."""

from __future__ import annotations
import asyncio
import json
import sys

import httpx
import pytest
from pydantic import BaseModel

from dsh_py.engine.agent.loop import LlmResponse, ReactLoopAgent
from dsh_py.engine.agent.tool_calls import ToolCallBlock, execute_tool_calls
from dsh_py.engine.infra.shell import LocalShellExecutor, ShellExecRequest
from dsh_py.llm import DeepSeekAdapter, LlmRequest
from dsh_py.llm.deepseek_adapter import to_wire_messages
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.tools.pipeline import AskDecision, ToolExecutionInput
from dsh_py.engine.tools.registry import ToolRegistry
from dsh_py.engine.tools.schema import define_tool


class EchoParams(BaseModel):
    text: str


async def _echo(params: EchoParams, ctx) -> str:
    return params.text


def _registry() -> ToolRegistry:
    r = ToolRegistry()
    r.register(define_tool("echo", "echo", EchoParams, _echo))
    return r


def test_wire_messages_use_tool_calls_and_string_content():
    internal = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [
            {"type": "text", "text": "ok"},
            {"type": "tool-call", "id": "c1", "name": "echo", "arguments": '{"text":"x"}'},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "x"}], "is_error": False},
    ]
    assert to_wire_messages(internal) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"text":"x"}'}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "x"},
    ]


async def test_adapter_sends_wire_format():
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = DeepSeekAdapter(api_key="k", client=client)
        await adapter.complete(LlmRequest(model="m", messages=[
            {"role": "assistant", "content": [{"type": "tool-call", "id": "c", "name": "n", "arguments": "{}"}]},
        ]))
    assert sent["messages"][0]["tool_calls"][0]["function"]["name"] == "n"


async def test_ask_decision_fails_closed():
    registry = _registry()
    ran = []

    async def ask(ctx, nxt):
        return AskDecision(reason="needs approval")

    registry.on_pre_execute(ask)
    registry.on_execute(lambda ctx, nxt: (ran.append(1), nxt())[1])
    result = await registry.execute(ToolExecutionInput(call_id="1", name="echo", arguments={"text": "x"}))
    assert result.is_error and result.error.info.code == "APPROVAL_REQUIRED"
    assert ran == []


async def test_invalid_json_arguments_become_tool_error_not_crash():
    session = SessionLog()
    await execute_tool_calls(
        session=session, turn=1, step=1,
        tool_calls=[ToolCallBlock(id="c1", name="echo", arguments="{not json")],
        signal=asyncio.Event(), accept_context=lambda c: None, registry=_registry(),
    )
    result = [e for e in session.events if e.type == "tool/result"][0]
    assert result.error["code"] == "INVALID_ARGUMENTS"


async def test_interrupted_stream_keeps_text_and_skips_tools():
    session = SessionLog()
    calls = []

    async def llm(messages, tools, signal):
        calls.append(1)
        signal.set()
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": "part"}]},
                           finish_reason="interrupted")

    agent = ReactLoopAgent(session=session, registry=_registry(), llm=llm)
    agent.followup("go")
    await agent.kick()
    msg = [e for e in session.events if e.type == "assistant/message"][0]
    assert msg.interrupted and msg.message["content"][0]["text"] == "part"
    assert session[-1].reason.kind == "aborted"
    assert calls == [1]


async def test_signal_kills_running_shell_command():
    cmd = "ping -n 30 127.0.0.1 > nul" if sys.platform == "win32" else "sleep 30"
    signal = asyncio.Event()
    run = asyncio.create_task(LocalShellExecutor().run(
        ShellExecRequest(command=cmd, timeout_seconds=60, signal=signal)))
    await asyncio.sleep(0.3)
    signal.set()
    res = await asyncio.wait_for(run, timeout=10)
    assert res.aborted
