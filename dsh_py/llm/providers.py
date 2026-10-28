"""Where the harness's LLM calls go: local llama.cpp, OpenRouter, or 9Router.

    local_qwen()          Qwen3.5-9B served by llama-server (see instruction_qwen3.5.md)
    openrouter(api_key)   any OpenRouter model, one per role
    nine_router()         an OpenAI-compatible model exposed by a local 9Router proxy

Both speak OpenAI chat-completions, so the same adapter serves them. Jev
(routing and judging) only exists on OpenRouter and is configured separately
(`run_task(jev_api_key=...)`), so a local model can still be routed and judged
by Jev when an OpenRouter key is available.
"""

from __future__ import annotations
import os
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from dsh_py.llm.base import LlmRequest, LlmRequestError
from dsh_py.llm.deepseek_adapter import DeepSeekAdapter

# Roles the runner asks for: one per tier, plus the hard tier's DAG workers.
ROLES = ("easy", "medium", "hard", "node")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS: dict[str, str] = {
    "easy": "~deepseek/deepseek-flash-latest",
    "medium": "~deepseek/deepseek-pro-latest",
    "hard": "~anthropic/claude-sonnet-latest",  # hard: planner and final writer
    "node": "~deepseek/deepseek-pro-latest",     # hard: each task-DAG worker
}

LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
LOCAL_QWEN_MODEL = "unsloth/Qwen3.5-9B-GGUF:Q4_K_M"
NINEROUTER_BASE_URL = "http://127.0.0.1:20128/v1"
NINEROUTER_MODEL = "gh/gpt-4.1"

# Complexity route across the connected 9Router accounts.  These IDs are
# intentionally explicit: /v1/models confirmed that all four are exposed by
# the user's Antigravity, GitHub Copilot, and Cline connections, and a live
# function-call probe confirmed that they can call tools.
NINEROUTER_AUTO_MODELS: dict[str, str] = {
    "easy": "cl/~deepseek/deepseek-flash-latest",
    "medium": "ag/gemini-3.8-flash-low",
    "hard": "ag/gemini-3.8-flash-medium",
    "node": "gh/gpt-4o-mini",
}
NINEROUTER_AUTO_CHAINS: dict[str, tuple[str, ...]] = {
    "easy": (
        "cl/~deepseek/deepseek-flash-latest",
        "kr/claude-haiku-4.5-agentic",
        "ag/gemini-3.8-flash-low",
        "gh/gpt-4o-mini",
    ),
    "medium": (
        "ag/gemini-3.8-flash-low",
        "kr/claude-haiku-4.5-agentic",
        "gh/gpt-4o-mini",
        "cl/~deepseek/deepseek-flash-latest",
    ),
    "hard": (
        "ag/gemini-3.8-flash-medium",
        "kr/claude-sonnet-4.5-agentic",
        "ag/claude-sonnet-4-6",
        "gh/gpt-4.1",
    ),
    "node": (
        "gh/gpt-4o-mini",
        "kr/claude-haiku-4.5-agentic",
        "ag/gemini-3.8-flash-low",
        "cl/~deepseek/deepseek-flash-latest",
    ),
}


@dataclass(frozen=True)
class LlmProvider:
    name: str
    base_url: str
    api_key: str
    models: dict[str, str]           # role -> model id, for every role in ROLES
    timeout: float = 60.0            # seconds to wait for each streamed read
    max_parallel: int = 4            # concurrent requests worth sending
    context_window: int | None = None
    temperature: float | None = None   # None = the server's default
    max_tokens: int | None = None      # cap on each reply; small local models can loop without one
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)   # extra request fields for every call
    model_chains: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [r for r in ROLES if not self.models.get(r)]
        if missing:
            raise ValueError(f"provider {self.name!r} has no model for roles {missing}")
        invalid = [r for r, chain in self.model_chains.items() if r not in ROLES or not chain]
        if invalid:
            raise ValueError(f"provider {self.name!r} has invalid model chains for {invalid}")


def local_qwen(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> LlmProvider:
    """The local llama-server. One model plays every role.

    Matches the server flags in instruction_qwen3.5.md: `-np 1` means one
    request at a time (others queue), so max_parallel=1 and a long timeout
    (a queued request waits for the one ahead at ~16 tok/s); `-c 32768` is the
    whole context window. Override with LOCAL_LLM_BASE_URL / LOCAL_LLM_API_KEY /
    LOCAL_LLM_MODEL (e.g. a bigger model served elsewhere and reached through an SSH tunnel).
    """
    return LlmProvider(
        name="local-qwen",
        base_url=base_url or os.environ.get("LOCAL_LLM_BASE_URL", LOCAL_BASE_URL),
        api_key=api_key or os.environ.get("LOCAL_LLM_API_KEY", "sk-1"),
        models=dict.fromkeys(ROLES, model or os.environ.get("LOCAL_LLM_MODEL", LOCAL_QWEN_MODEL)),
        timeout=600.0,
        max_parallel=1,
        context_window=32768,
        # a greedy 9B model once looped for 17k tokens (11 minutes) in one reply
        max_tokens=int(os.environ.get("LOCAL_LLM_MAX_TOKENS", "2048")),
        # Qwen3 models think before answering unless told not to; the thinking eats the token cap
        # (a 27B served with thinking on hit max_tokens before writing its plan). LOCAL_LLM_THINKING=on keeps it.
        extra_body={} if os.environ.get("LOCAL_LLM_THINKING", "off") == "on"
        else {"chat_template_kwargs": {"enable_thinking": False}},
    )


def openrouter(api_key: str | None = None, models: dict[str, str] | None = None) -> LlmProvider:
    """OpenRouter, reading OPENROUTER_API_KEY when no key is given."""
    key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise ValueError("no OpenRouter API key: pass api_key or set OPENROUTER_API_KEY")
    return LlmProvider(
        name="openrouter",
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
        models={**OPENROUTER_MODELS, **(models or {})},
        extra_headers={"X-Title": "dsh_py health-sensor harness"},
    )


def nine_router(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> LlmProvider:
    """A local 9Router OpenAI-compatible proxy.

    9Router may run with API-key enforcement disabled, so an empty key is valid.
    Set NINEROUTER_API_KEY when enforcement is enabled. One selected upstream
    model plays every harness role unless a custom provider is constructed.
    """
    route_mode = os.environ.get("NINEROUTER_ROUTE_MODE", "auto").strip().lower()
    if model is not None:
        route_mode = "fixed"
    if route_mode not in {"auto", "fixed"}:
        raise ValueError("NINEROUTER_ROUTE_MODE must be 'auto' or 'fixed'")

    if route_mode == "fixed":
        selected_model = model or os.environ.get("NINEROUTER_MODEL", NINEROUTER_MODEL)
        models = dict.fromkeys(ROLES, selected_model)
        chains = {role: (selected_model,) for role in ROLES}
    else:
        models = {
            role: os.environ.get(f"NINEROUTER_{role.upper()}_MODEL", default)
            for role, default in NINEROUTER_AUTO_MODELS.items()
        }
        chains = {}
        for role in ROLES:
            primary = models[role]
            chains[role] = (primary, *(candidate for candidate in NINEROUTER_AUTO_CHAINS[role]
                                       if candidate != primary))
    return LlmProvider(
        name="9router",
        base_url=(base_url or os.environ.get("NINEROUTER_BASE_URL", NINEROUTER_BASE_URL)).rstrip("/"),
        api_key=api_key if api_key is not None else os.environ.get("NINEROUTER_API_KEY", ""),
        models=models,
        timeout=float(os.environ.get("NINEROUTER_TIMEOUT", "180")),
        max_parallel=max(1, int(os.environ.get("NINEROUTER_MAX_PARALLEL", "4"))),
        context_window=int(os.environ["NINEROUTER_CONTEXT_WINDOW"])
        if os.environ.get("NINEROUTER_CONTEXT_WINDOW") else None,
        max_tokens=int(os.environ.get("NINEROUTER_MAX_TOKENS", "2048")),
        model_chains=chains,
    )


def provider_by_name(name: str) -> LlmProvider:
    """Resolve the provider names used by benchmark entrypoints."""
    normalized = name.strip().lower().replace("_", "-")
    if normalized in {"local", "local-qwen"}:
        return local_qwen()
    if normalized == "openrouter":
        return openrouter()
    if normalized in {"9router", "nine-router", "ninerouter"}:
        return nine_router()
    raise ValueError(f"unknown LLM provider {name!r}; choose local, openrouter, or 9router")


def make_llm(provider: LlmProvider, role: str, temperature: float | None = None):
    """An agent-loop LLM callable `(messages, tools, signal)` for one role."""
    adapter = DeepSeekAdapter(
        api_key=provider.api_key,
        base_url=provider.base_url,
        timeout=provider.timeout,
        extra_headers=provider.extra_headers,
        extra_body=provider.extra_body,
    )
    models = provider.model_chains.get(role, (provider.models[role],))

    def retryable_reason(exc: Exception) -> str | None:
        if isinstance(exc, (httpx.TimeoutException, httpx.TransportError, TimeoutError)):
            return type(exc).__name__
        if not isinstance(exc, LlmRequestError):
            return None
        message = str(exc)
        status = re.search(r"HTTP (408|409|425|429|500|502|503|504)\b", message)
        if status:
            return status.group(0)
        lowered = message.lower()
        if "http 400" in lowered and any(token in lowered for token in (
            "function_declarations", "function declaration", "tool schema", "tools[",
        )):
            # Upstream providers implement slightly different function-schema
            # dialects. A schema rejected by one connected model can still be
            # accepted by the next model in the role's fallback chain.
            return "tool schema rejected"
        if any(token in lowered for token in (
            "rate limit", "quota", "capacity", "overloaded", "temporarily unavailable",
            "timeout", "timed out", "connection reset", "connection refused",
        )):
            return "transient provider error"
        return None

    async def llm(messages, tools, signal):
        for index, selected_model in enumerate(models):
            try:
                return await adapter.complete(LlmRequest(
                    model=selected_model,
                    messages=messages,
                    tools=tools,
                    signal=signal,
                    temperature=provider.temperature if temperature is None else temperature,
                    max_tokens=provider.max_tokens,
                ))
            except Exception as exc:
                reason = retryable_reason(exc)
                if reason is None or index == len(models) - 1:
                    raise
                llm.route_events.append({
                    "from_model": selected_model,
                    "to_model": models[index + 1],
                    "reason": reason,
                })
    llm.context_window = provider.context_window
    llm.max_output_tokens = provider.max_tokens
    llm.models = models
    llm.route_events = []
    return llm
