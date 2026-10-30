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
import asyncio
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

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
ITERACOMPUTE_BASE_URL = "https://api.iteracompute.com/v1"
ITERACOMPUTE_MODEL = "qwen/qwen3.8-27b"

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
    # hidden reasoning (reasoning_content) also counts against max_tokens: this allowance is added on top of
    # every reply cap, so a thinking model is not cut off before it writes the reply
    thinking_tokens: int = 0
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
    thinking = os.environ.get("LOCAL_LLM_THINKING", "off") == "on"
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
        extra_body={} if thinking else {"chat_template_kwargs": {"enable_thinking": False}},
        thinking_tokens=int(os.environ.get("LOCAL_LLM_THINKING_TOKENS", "4096")) if thinking else 0,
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


def iteracompute(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> LlmProvider:
    """IteraCompute's OpenAI-compatible hosted Qwen3.8-27B endpoint.

    The official environment name is ``ITERACOMPUTE_API_KEY``. ``ITERA_API_KEY``
    and the existing lowercase ``itera_api_key`` are accepted for compatibility
    with local .env files; the secret is never copied into source or logs.
    """
    key = (
        api_key
        or os.environ.get("ITERACOMPUTE_API_KEY")
        or os.environ.get("ITERA_API_KEY")
        or os.environ.get("itera_api_key")
        or ""
    )
    if not key:
        raise ValueError(
            "no IteraCompute API key: set ITERACOMPUTE_API_KEY (or legacy itera_api_key)"
        )
    selected_model = model or os.environ.get("ITERACOMPUTE_MODEL", ITERACOMPUTE_MODEL)
    thinking = os.environ.get("ITERACOMPUTE_THINKING", "on").strip().lower() != "off"
    return LlmProvider(
        name="iteracompute",
        base_url=(base_url or os.environ.get("ITERACOMPUTE_BASE_URL", ITERACOMPUTE_BASE_URL)).rstrip("/"),
        api_key=key,
        models=dict.fromkeys(ROLES, selected_model),
        timeout=float(os.environ.get("ITERACOMPUTE_TIMEOUT", "600")),
        max_parallel=max(1, int(os.environ.get("ITERACOMPUTE_MAX_PARALLEL", "2"))),
        context_window=131072,
        # The service allows 8192, but the harness deliberately keeps each
        # phase bounded. Override only for a controlled experiment.
        max_tokens=int(os.environ.get("ITERACOMPUTE_MAX_TOKENS", "2048")),
        # The model thinks before replying; the reasoning arrives as reasoning_content, which the adapter keeps
        # out of the reply and the conversation, so the visible reply stays the output template.
        # ITERACOMPUTE_THINKING=off restores the verified control that suppresses reasoning completely.
        extra_body={"reasoning_effort": "low" if thinking else "none"},
        thinking_tokens=int(os.environ.get("ITERACOMPUTE_THINKING_TOKENS", "4096")) if thinking else 0,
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
    if route_mode not in {"auto", "fixed", "pinned"}:
        raise ValueError("NINEROUTER_ROUTE_MODE must be 'auto', 'fixed', or 'pinned'")

    if route_mode == "fixed":
        selected_model = model or os.environ.get("NINEROUTER_MODEL", NINEROUTER_MODEL)
        models = dict.fromkeys(ROLES, selected_model)
        chains = {role: (selected_model,) for role in ROLES}
    else:
        models = {
            role: os.environ.get(f"NINEROUTER_{role.upper()}_MODEL", default)
            for role, default in NINEROUTER_AUTO_MODELS.items()
        }
        if route_mode == "pinned":
            chains = {role: (models[role],) for role in ROLES}
        else:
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
    if normalized in {"itera", "iteracompute", "itera-compute"}:
        return iteracompute()
    if normalized == "openrouter":
        return openrouter()
    if normalized in {"9router", "nine-router", "ninerouter"}:
        return nine_router()
    raise ValueError(f"unknown LLM provider {name!r}; choose local, openrouter, or 9router")


TRANSIENT_RETRY_DELAY = 2.0   # seconds before the one retry of a model after a transient failure


def dropped_connection(exc: Exception) -> bool:
    """The request was lost in transit or by an overloaded gateway (not refused by the model or its quota)."""
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException, TimeoutError)):
        return True
    message = str(exc).lower()
    return (any(token in message for token in ("stream ended", "connection reset"))
            or re.search(r"http (502|503|504)\b", message) is not None)


def retryable_reason(exc: Exception) -> str | None:
    """Provider/model failures that may safely be retried elsewhere."""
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
        return "tool schema rejected"
    if any(token in lowered for token in (
        "rate limit", "quota", "capacity", "overloaded", "temporarily unavailable",
        "timeout", "timed out", "connection reset", "connection refused", "stream ended",
    )):
        return "transient provider error"
    return None


class ResilientLlmClient:
    """One run-scoped client routing roles across ordered providers.

    Model-chain retries happen inside a provider; after all of them fail for a
    retryable reason, the provider circuit opens briefly and the next provider
    is tried. Provider semaphores preserve a local server's concurrency limit.
    """

    def __init__(
        self,
        providers: Sequence[LlmProvider],
        *,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        cooldown_seconds: float = 30.0,
    ) -> None:
        if not providers:
            raise ValueError("ResilientLlmClient requires at least one provider")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative")
        self.providers = tuple(providers)
        self.event_sink = event_sink
        self.cooldown_seconds = cooldown_seconds
        self.route_events: list[dict[str, Any]] = []
        self.attempt_events: list[dict[str, Any]] = []
        self._unavailable_until: dict[int, float] = {}
        self._last_errors: dict[int, Exception] = {}
        self._limits = [asyncio.Semaphore(provider.max_parallel) for provider in self.providers]
        self._adapters = [DeepSeekAdapter(
            api_key=provider.api_key,
            base_url=provider.base_url,
            timeout=provider.timeout,
            extra_headers=provider.extra_headers,
            extra_body=provider.extra_body,
        ) for provider in self.providers]

    def _emit(self, event: dict[str, Any]) -> None:
        clean = dict(event)
        self.attempt_events.append(clean)
        if self.event_sink is not None:
            self.event_sink(clean)

    def for_role(
        self,
        role: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        if role not in ROLES:
            raise ValueError(f"unknown LLM role {role!r}")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive or None")
        context_windows = [p.context_window for p in self.providers if p.context_window is not None]
        output_limits = [
            min(limit for limit in (provider.max_tokens, max_tokens) if limit is not None)
            for provider in self.providers
            if provider.max_tokens is not None or max_tokens is not None
        ]
        role_models = tuple(
            model
            for provider in self.providers
            for model in provider.model_chains.get(role, (provider.models[role],))
        )

        async def llm(messages, tools, signal):
            now = time.monotonic()
            last_error: Exception | None = None
            for provider_index, (provider, adapter, limit) in enumerate(
                zip(self.providers, self._adapters, self._limits)
            ):
                if self._unavailable_until.get(provider_index, 0.0) > now:
                    self._emit({
                        "role": role, "provider": provider.name, "model": provider.models[role],
                        "outcome": "skipped", "reason": "circuit_open", "elapsed_ms": 0.0,
                    })
                    last_error = self._last_errors.get(provider_index, last_error)
                    continue

                models = provider.model_chains.get(role, (provider.models[role],))
                reply_limit = min(
                    (limit for limit in (provider.max_tokens, max_tokens) if limit is not None),
                    default=None,
                )
                if reply_limit is not None and provider.thinking_tokens:
                    reply_limit += provider.thinking_tokens
                provider_failed = False
                for model_index, selected_model in enumerate(models):
                    for retry in (False, True):
                        started = time.perf_counter()
                        try:
                            async with limit:
                                response = await adapter.complete(LlmRequest(
                                    model=selected_model,
                                    messages=messages,
                                    tools=tools,
                                    signal=signal,
                                    temperature=provider.temperature if temperature is None else temperature,
                                    max_tokens=reply_limit,
                                ))
                        except Exception as exc:
                            reason = retryable_reason(exc)
                            self._emit({
                                "role": role, "provider": provider.name, "model": selected_model,
                                "outcome": "failure", "reason": reason or "nonretryable",
                                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                            })
                            if reason is None:
                                raise
                            last_error = exc
                            provider_failed = True
                            if not retry and dropped_connection(exc):
                                # a dropped connection says nothing about the model: try it once more
                                await asyncio.sleep(TRANSIENT_RETRY_DELAY)
                                continue
                            break
                        self._emit({
                            "role": role, "provider": provider.name, "model": selected_model,
                            "outcome": "success", "reason": None,
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                        })
                        return response
                    if model_index + 1 < len(models):
                        self.route_events.append({
                            "from_provider": provider.name, "to_provider": provider.name,
                            "from_model": selected_model, "to_model": models[model_index + 1],
                            "reason": retryable_reason(last_error),
                        })

                if provider_failed:
                    self._last_errors[provider_index] = last_error  # type: ignore[assignment]
                    self._unavailable_until[provider_index] = time.monotonic() + self.cooldown_seconds
                    if provider_index + 1 < len(self.providers):
                        next_provider = self.providers[provider_index + 1]
                        self.route_events.append({
                            "from_provider": provider.name, "to_provider": next_provider.name,
                            "from_model": models[-1], "to_model": next_provider.models[role],
                            "reason": retryable_reason(last_error) if last_error else "provider unavailable",
                        })

            if last_error is not None:
                raise last_error
            raise RuntimeError("all LLM providers are temporarily in circuit-breaker cooldown")

        llm.context_window = min(context_windows) if context_windows else None
        llm.max_output_tokens = min(output_limits) if output_limits else None
        llm.models = role_models
        llm.route_events = self.route_events
        llm.attempt_events = self.attempt_events
        return llm


def make_llm(provider: LlmProvider, role: str, temperature: float | None = None):
    """Compatibility helper for a single-provider resilient client."""
    return ResilientLlmClient([provider]).for_role(role, temperature)
