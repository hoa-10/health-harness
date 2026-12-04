"""Tests for DeepSeek SSE chat-completions adapter using mock HTTP.

Corresponds to Milestone 4 in PYTHON_PORT_PLAN.md.
All tests use httpx.MockTransport without live API calls.
"""

from __future__ import annotations
import asyncio
import json
import httpx
import pytest

from dsh_py.llm import (
    DeepSeekAdapter,
    FinishEvent,
    LlmRequest,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    UsageEvent,
)


@pytest.mark.asyncio
async def test_text_stream_and_complete():
    """Verify SSE text streaming and aggregated complete() outcome."""
    sse_body = (
        'data: {"id":"1","choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n'
        'data: {"id":"1","choices":[{"delta":{"content":" world!"},"finish_reason":null}]}\n\n'
        'data: {"id":"1","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: {"id":"1","usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n'
        'data: [DONE]\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert "/chat/completions" in str(request.url)
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, content=sse_body.encode("utf-8"))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = DeepSeekAdapter(api_key="test-key", client=client)

        req = LlmRequest(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Hi"}],
        )

        events = []
        async for event in adapter.stream(req):
            events.append(event)

        # Check events
        text_events = [e for e in events if isinstance(e, TextDeltaEvent)]
        assert len(text_events) == 2
        assert text_events[0].text == "Hello"
        assert text_events[1].text == " world!"

        finish_events = [e for e in events if isinstance(e, FinishEvent)]
        assert len(finish_events) == 1
        assert finish_events[0].reason == "stop"

        usage_events = [e for e in events if isinstance(e, UsageEvent)]
        assert len(usage_events) == 1
        assert usage_events[0].input_tokens == 10
        assert usage_events[0].output_tokens == 5

        # Test complete() helper
        response = await adapter.complete(req)
        assert response.finish_reason == "stop"
        assert response.message["content"] == [{"type": "text", "text": "Hello world!"}]


@pytest.mark.asyncio
async def test_tool_calls_stream_and_aggregation():
    """Verify streaming and aggregation of tool calls."""
    sse_body = (
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_123","function":{"name":"search","arguments":""}}]},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"q\\": "}}]},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"python\\"}"}}]},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        'data: [DONE]\n\n'
    )

    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=sse_body.encode("utf-8")))
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = DeepSeekAdapter(api_key="test-key", client=client)

        req = LlmRequest(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Search python"}],
            tools=[{"name": "search", "description": "Search tool", "parameters": {}}],
        )

        response = await adapter.complete(req)
        assert response.finish_reason == "tool-calls"
        assert len(response.message["content"]) == 1
        tool_call = response.message["content"][0]
        assert tool_call["type"] == "tool-call"
        assert tool_call["id"] == "call_123"
        assert tool_call["name"] == "search"
        assert tool_call["arguments"] == '{"q": "python"}'


@pytest.mark.asyncio
async def test_reasoning_content_stream():
    """Verify DeepSeek R1 reasoning_content stream parsing."""
    sse_body = (
        'data: {"choices":[{"delta":{"reasoning_content":"Let me think."},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Final answer."},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: [DONE]\n\n'
    )

    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=sse_body.encode("utf-8")))
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = DeepSeekAdapter(api_key="test-key", client=client)

        req = LlmRequest(
            model="deepseek-reasoner",
            messages=[{"role": "user", "content": "Riddle"}],
        )

        events = []
        async for event in adapter.stream(req):
            events.append(event)

        reasoning = [e for e in events if isinstance(e, ReasoningDeltaEvent)]
        assert len(reasoning) == 1
        assert reasoning[0].text == "Let me think."

        text = [e for e in events if isinstance(e, TextDeltaEvent)]
        assert len(text) == 1
        assert text[0].text == "Final answer."


@pytest.mark.asyncio
async def test_error_status_code_handling():
    """Non-200 responses yield an error FinishEvent."""
    transport = httpx.MockTransport(lambda req: httpx.Response(401, text="Unauthorized: Invalid API key"))
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = DeepSeekAdapter(api_key="bad-key", client=client)

        req = LlmRequest(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Hi"}],
        )

        events = []
        async for event in adapter.stream(req):
            events.append(event)

        assert len(events) == 1
        assert isinstance(events[0], FinishEvent)
        assert events[0].reason == "error"
        assert "401" in events[0].error


def test_provider_data_on_a_tool_call_is_sent_back_unchanged():
    """Gemini 3 rejects a follow-up turn whose tool call lost its thought_signature."""
    from dsh_py.llm.deepseek_adapter import to_wire_messages
    sig = {"google": {"thought_signature": "abc"}}
    wire = to_wire_messages([{"role": "assistant", "content": [
        {"type": "tool-call", "id": "c1", "name": "query_metric", "arguments": "{}", "extra_content": sig},
        {"type": "tool-call", "id": "c2", "name": "query_metric", "arguments": "{}"}]}])
    calls = wire[0]["tool_calls"]
    assert calls[0]["extra_content"] == sig and "extra_content" not in calls[1]


@pytest.mark.asyncio
async def test_parallel_tool_calls_without_an_index_stay_separate():
    """Gemini streams each parallel call whole and without `index`; they must not merge into one call."""
    sse_body = (
        'data: {"choices":[{"delta":{"tool_calls":[{"extra_content":{"google":{"thought_signature":"s"}},'
        '"function":{"arguments":"{\\"city\\":\\"Paris\\"}","name":"weather"},"id":"c1","type":"function"}]},"index":0}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\\"city\\":\\"Tokyo\\"}","name":"weather"},'
        '"id":"c2","type":"function"}]},"index":0}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop","index":0}]}\n\n'
        'data: [DONE]\n\n'
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=sse_body.encode("utf-8")))
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = DeepSeekAdapter(api_key="k", client=client)
        resp = await adapter.complete(LlmRequest(model="m", messages=[{"role": "user", "content": "hi"}]))
    calls = [b for b in resp.message["content"] if b["type"] == "tool-call"]
    assert [(c["id"], json.loads(c["arguments"])["city"]) for c in calls] == [("c1", "Paris"), ("c2", "Tokyo")]
    assert calls[0]["extra_content"] == {"google": {"thought_signature": "s"}} and "extra_content" not in calls[1]
