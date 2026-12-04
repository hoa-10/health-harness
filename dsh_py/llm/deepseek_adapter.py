"""DeepSeek Chat Completions SSE adapter for dsh_py.

Derived from packages/llm/llm-deepseek/src/protocols/chat-completions/*.
Handles SSE streaming, chunk translation, tool calls, and usage accounting.
"""

from __future__ import annotations
import asyncio
import json
from typing import Any, AsyncIterator
import httpx

from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.llm.base import (
    AssistantStreamEvent,
    FinishEvent,
    LlmAdapter,
    LlmRequest,
    LlmRequestError,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    UsageEvent,
)

DONE = "[DONE]"


def _text_of(content: Any) -> str:
    """Flatten internal content (str or list of {"type":"text"} blocks) to a string."""
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"
    )


def to_wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize internal surface messages into chat-completions wire format
    (the role of protocols/chat-completions/serialize.ts).

    Internal assistant messages carry `{"type":"tool-call"}` content blocks and
    tool results carry block lists plus an `is_error` flag; the API accepts
    neither, so they are mapped to `tool_calls` / plain-string content.
    """
    wire: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            blocks = m.get("content") or []
            if isinstance(blocks, str):
                blocks = [{"type": "text", "text": blocks}]
            out: dict[str, Any] = {"role": "assistant", "content": _text_of(blocks)}
            calls = [
                {
                    "id": b.get("id", ""),
                    "type": "function",
                    "function": {"name": b.get("name", ""), "arguments": b.get("arguments") or "{}"},
                    **({"extra_content": b["extra_content"]} if b.get("extra_content") else {}),
                }
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "tool-call"
            ]
            if calls:
                out["tool_calls"] = calls
            wire.append(out)
        elif role == "tool":
            wire.append({
                "role": "tool",
                "tool_call_id": m.get("tool_call_id", ""),
                "content": _text_of(m.get("content")),
            })
        else:
            wire.append({"role": role, "content": _text_of(m.get("content"))})
    return wire


class DeepSeekAdapter:
    """Client adapter for OpenAI-compatible chat completions with SSE streaming
    (DeepSeek directly, or any model through OpenRouter)."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.deepseek.com",
        client: httpx.AsyncClient | None = None,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.api_key = api_key
        # extra request fields, e.g. {"chat_template_kwargs": {"enable_thinking": False}} for a local Qwen
        self.extra_body = extra_body or {}
        # e.g. OpenRouter's optional app attribution: HTTP-Referer / X-Title
        self.extra_headers = extra_headers or {}
        self.base_url = base_url.rstrip("/")
        self._external_client = client
        self._timeout = timeout

    async def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        return httpx.AsyncClient(timeout=self._timeout)

    async def stream(self, request: LlmRequest) -> AsyncIterator[AssistantStreamEvent]:
        """Stream SSE chunks from DeepSeek chat completions API."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **self.extra_headers,
        }

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": to_wire_messages(request.messages),
            "stream": True,
            "stream_options": {"include_usage": True},
            **self.extra_body,
        }
        if request.tools:
            # Map tools to OpenAI/DeepSeek function format
            payload["tools"] = [
                {"type": "function", "function": t} if "name" in t and "type" not in t else t
                for t in request.tools
            ]
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        url = f"{self.base_url}/chat/completions"

        owns_client = self._external_client is None
        client = await self._get_client()

        try:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    yield FinishEvent(
                        reason="error",
                        error=f"HTTP {response.status_code}: {error_text.decode('utf-8', errors='replace')}",
                    )
                    return

                next_index, last_call_id = 0, None   # tool-call numbering when the provider omits it
                async for line in response.aiter_lines():
                    if request.signal and request.signal.is_set():
                        yield FinishEvent(reason="interrupted")
                        return

                    line = line.strip()
                    if not line or line.startswith(":"):
                        # Keep-alive comment or empty line
                        continue

                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == DONE:
                            break

                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        # OpenRouter mid-stream error: {"error": {"code", "message"}, ...}
                        if chunk.get("error"):
                            err = chunk["error"]
                            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            yield FinishEvent(reason="error", error=f"provider error: {msg}")
                            return

                        # Usage chunk
                        if "usage" in chunk and chunk["usage"]:
                            u = chunk["usage"]
                            cache_read = (
                                (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                                or u.get("prompt_cache_hit_tokens")
                                or 0
                            )
                            reasoning = (
                                (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
                            )
                            yield UsageEvent(
                                input_tokens=u.get("prompt_tokens", 0) - cache_read,
                                output_tokens=u.get("completion_tokens", 0),
                                total_tokens=u.get("total_tokens"),
                                reasoning_tokens=reasoning,
                                cache_read_tokens=cache_read if cache_read else None,
                                cost=u.get("cost"),
                                model=chunk.get("model"),
                            )

                        choices = chunk.get("choices", [])
                        if not choices:
                            continue

                        choice = choices[0]
                        delta = choice.get("delta", {})

                        # Text delta
                        content = delta.get("content")
                        if content:
                            yield TextDeltaEvent(text=content)

                        # Reasoning content delta (DeepSeek R1)
                        # (DeepSeek: reasoning_content, OpenRouter: reasoning)
                        reasoning_content = delta.get("reasoning_content") or delta.get("reasoning")
                        if reasoning_content:
                            yield ReasoningDeltaEvent(text=reasoning_content)

                        # Tool call deltas
                        tool_calls = delta.get("tool_calls", [])
                        for tc in tool_calls:
                            # Gemini sends each call whole and without an index: a new id is a new call
                            if "index" in tc:
                                index = tc["index"]
                            elif tc.get("id") and tc["id"] != last_call_id:
                                index = next_index
                            else:
                                index = max(next_index - 1, 0)
                            next_index = max(next_index, index + 1)
                            last_call_id = tc.get("id") or last_call_id
                            yield ToolCallDeltaEvent(
                                index=index,
                                id=tc.get("id"),
                                name=tc.get("function", {}).get("name") if "function" in tc else None,
                                arguments=tc.get("function", {}).get("arguments", "") if "function" in tc else "",
                                extra_content=tc.get("extra_content"),
                            )

                        # Finish reason
                        finish_reason = choice.get("finish_reason")
                        if finish_reason:
                            reason_map = {
                                "stop": "stop",
                                "tool_calls": "tool-calls",
                                "length": "max-tokens",
                            }
                            mapped = reason_map.get(finish_reason)
                            yield (FinishEvent(reason=mapped) if mapped else
                                   FinishEvent(reason="error", error=f"finish_reason={finish_reason}"))

        finally:
            if owns_client:
                await client.aclose()

    async def complete(self, request: LlmRequest) -> LlmResponse:
        """Consume stream and aggregate into an LlmResponse."""
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_map: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        usage_dict: dict[str, Any] | None = None

        async for event in self.stream(request):
            if event.type == "text-delta":
                text_parts.append(event.text)
            elif event.type == "reasoning-delta":
                reasoning_parts.append(event.text)
            elif event.type == "tool-call-delta":
                if event.index not in tool_calls_map:
                    tool_calls_map[event.index] = {"id": "", "name": "", "arguments": ""}
                if event.id:
                    tool_calls_map[event.index]["id"] = event.id
                if event.name:
                    tool_calls_map[event.index]["name"] = event.name
                if event.arguments:
                    tool_calls_map[event.index]["arguments"] += event.arguments
                if event.extra_content:
                    tool_calls_map[event.index]["extra_content"] = event.extra_content
            elif event.type == "finish":
                finish_reason = event.reason
                if event.reason == "error":
                    # A non-2xx response or a transport failure yielded this
                    # (see stream(), the `response.status_code != 200` branch).
                    # Raise instead of silently returning an empty successful
                    # LlmResponse: the caller (ReactLoopAgent.step) has no
                    # other signal that the request failed, so swallowing
                    # this here previously made an auth/network failure look
                    # like a normal empty-output "completed" turn.
                    raise LlmRequestError(event.error or "LLM request failed with no error detail")
            elif event.type == "usage":
                usage_dict = event.model_dump()

        content_blocks: list[dict[str, Any]] = []
        if text_parts:
            content_blocks.append({"type": "text", "text": "".join(text_parts)})

        # An interrupted stream keeps its partial text but not its tool calls:
        # their argument JSON may be truncated and they must not be dispatched.
        if finish_reason == "interrupted":
            tool_calls_map = {}
        for idx in sorted(tool_calls_map.keys()):
            tc = tool_calls_map[idx]
            content_blocks.append({
                "type": "tool-call",
                "id": tc["id"],
                "name": tc["name"],
                "arguments": tc["arguments"],
                **({"extra_content": tc["extra_content"]} if tc.get("extra_content") else {}),
            })

        return LlmResponse(
            message={
                "role": "assistant",
                "content": content_blocks,
            },
            usage=usage_dict,
            finish_reason=finish_reason,
        )
