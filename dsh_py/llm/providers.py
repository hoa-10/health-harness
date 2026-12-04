"""Where the harness's LLM calls go: the IteraCompute API, or a local llama.cpp server.

    iteracompute()   hosted Qwen3.8-27B (OpenAI-compatible API)
    local_qwen()     a model served by llama-server (e.g. on the HPC)

Both speak OpenAI chat-completions, so the same adapter serves them.
"""

from __future__ import annotations
import asyncio
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import httpx

from dsh_py.llm.base import LlmRequest, LlmRequestError
from dsh_py.llm.deepseek_adapter import DeepSeekAdapter

# Roles the runner asks for: one per tier, plus the hard tier's DAG workers.
ROLES = ("easy", "medium", "hard", "node")

LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
LOCAL_QWEN_MODEL = "Qwen3.8-27B-UD-Q4_K_XL"   # the llama-server on the HPC node
ITERACOMPUTE_BASE_URL = "https://api.iteracompute.com/v1"
ITERACOMPUTE_MODEL = "qwen/qwen3.8-27b"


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
    # request fields that switch thinking off, for the roles that should not think (ResilientLlmClient.for_role)
    thinking_off_body: dict[str, Any] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)   # extra request fields for every call
    # further keys for the same endpoint: when a key's quota is spent the next one takes over (ResilientLlmClient)
    extra_api_keys: tuple[str, ...] = ()
    model_chains: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def api_keys(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(k for k in (self.api_key, *self.extra_api_keys) if k)) or (self.api_key,)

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
        # requests sent at once: the server's slot count (llama-server -np); more only queue
        max_parallel=max(1, int(os.environ.get("LOCAL_LLM_MAX_PARALLEL", "1"))),
        context_window=int(os.environ.get("LOCAL_LLM_CONTEXT", "32768")),   # per-slot n_ctx of the server
        # a greedy 9B model once looped for 17k tokens (11 minutes) in one reply
        max_tokens=int(os.environ.get("LOCAL_LLM_MAX_TOKENS", "2048")),
        # Qwen3 models think before answering unless told not to; the thinking eats the token cap
        # (a 27B served with thinking on hit max_tokens before writing its plan). LOCAL_LLM_THINKING=on keeps it.
        extra_body={} if thinking else {"chat_template_kwargs": {"enable_thinking": False}},
        thinking_off_body={"chat_template_kwargs": {"enable_thinking": False}},
        thinking_tokens=int(os.environ.get("LOCAL_LLM_THINKING_TOKENS", "4096")) if thinking else 0,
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
    # The key pool is the comma-separated list shared with baselines/sdk/run_sdk_agents.py (SDK_AGENT_API_KEYS, or
    # ITERACOMPUTE_API_KEYS to override it); a single key is used only when no list is configured.
    pool = os.environ.get("ITERACOMPUTE_API_KEYS") or os.environ.get("SDK_AGENT_API_KEYS") or ""
    single = os.environ.get("ITERACOMPUTE_API_KEY") or os.environ.get("ITERA_API_KEY") or os.environ.get("itera_api_key")
    candidates = [api_key] if api_key else (pool.split(",") if pool.strip() else [single or ""])
    keys = list(dict.fromkeys(k.strip() for k in candidates if k and k.strip()))
    key = keys[0] if keys else ""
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
        extra_api_keys=tuple(keys[1:]),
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
        thinking_off_body={"reasoning_effort": "none"},
        thinking_tokens=int(os.environ.get("ITERACOMPUTE_THINKING_TOKENS", "4096")) if thinking else 0,
    )


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "google/gemini-3-flash-preview"


def openrouter(api_key: str | None = None, model: str | None = None) -> LlmProvider:
    """Any model on OpenRouter (default Gemini 3 Flash). OPENROUTER_API_KEY, OPENROUTER_MODEL,
    OPENROUTER_MAX_PARALLEL; OPENROUTER_THINKING=off asks the model not to reason."""
    key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise ValueError("no OpenRouter API key: set OPENROUTER_API_KEY")
    thinking = os.environ.get("OPENROUTER_THINKING", "on").strip().lower() != "off"
    return LlmProvider(
        name="openrouter",
        base_url=os.environ.get("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL).rstrip("/"),
        api_key=key,
        models=dict.fromkeys(ROLES, model or os.environ.get("OPENROUTER_MODEL", OPENROUTER_MODEL)),
        timeout=float(os.environ.get("OPENROUTER_TIMEOUT", "300")),
        max_parallel=max(1, int(os.environ.get("OPENROUTER_MAX_PARALLEL", "4"))),
        context_window=int(os.environ.get("OPENROUTER_CONTEXT", "131072")),
        max_tokens=int(os.environ.get("OPENROUTER_MAX_TOKENS", "4096")),
        # reasoning.enabled=false turns thinking off; a model that cannot drop it reasons at its minimum
        extra_body={"reasoning": {"effort": "low"}} if thinking else {"reasoning": {"enabled": False}},
        thinking_off_body={"reasoning": {"enabled": False}},
        thinking_tokens=int(os.environ.get("OPENROUTER_THINKING_TOKENS", "4096")) if thinking else 0,
    )


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"


def deepseek(api_key: str | None = None, model: str | None = None) -> LlmProvider:
    """DeepSeek's own API (default the flash model). DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_MAX_PARALLEL;
    DEEPSEEK_THINKING=off answers without reasoning (thinking.type=disabled)."""
    key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise ValueError("no DeepSeek API key: set DEEPSEEK_API_KEY")
    thinking = os.environ.get("DEEPSEEK_THINKING", "on").strip().lower() != "off"
    return LlmProvider(
        name="deepseek",
        base_url=os.environ.get("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL).rstrip("/"),
        api_key=key,
        models=dict.fromkeys(ROLES, model or os.environ.get("DEEPSEEK_MODEL", DEEPSEEK_MODEL)),
        timeout=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")),
        max_parallel=max(1, int(os.environ.get("DEEPSEEK_MAX_PARALLEL", "8"))),
        context_window=int(os.environ.get("DEEPSEEK_CONTEXT", "131072")),
        max_tokens=int(os.environ.get("DEEPSEEK_MAX_TOKENS", "4096")),
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        thinking_off_body={"thinking": {"type": "disabled"}},
        thinking_tokens=int(os.environ.get("DEEPSEEK_THINKING_TOKENS", "4096")) if thinking else 0,
    )


GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GOOGLE_MODEL = "gemini-3.5-flash-lite"


def google(api_key: str | None = None, model: str | None = None) -> LlmProvider:
    """Gemini on Google's OpenAI-compatible endpoint. GOOGLE_API_KEY, GOOGLE_MODEL, GOOGLE_MAX_PARALLEL;
    GOOGLE_THINKING=off. Gemini 3 cannot drop thinking entirely: "off" is its minimal effort."""
    key = api_key or os.environ.get("GOOGLE_API_KEY", "")
    if not key:
        raise ValueError("no Google API key: set GOOGLE_API_KEY")
    thinking = os.environ.get("GOOGLE_THINKING", "on").strip().lower() != "off"
    off = {"reasoning_effort": "minimal"}
    return LlmProvider(
        name="google",
        base_url=GOOGLE_BASE_URL,
        api_key=key,
        models=dict.fromkeys(ROLES, model or os.environ.get("GOOGLE_MODEL", GOOGLE_MODEL)),
        timeout=float(os.environ.get("GOOGLE_TIMEOUT", "300")),
        max_parallel=max(1, int(os.environ.get("GOOGLE_MAX_PARALLEL", "8"))),
        context_window=int(os.environ.get("GOOGLE_CONTEXT", "1000000")),
        max_tokens=int(os.environ.get("GOOGLE_MAX_TOKENS", "8192")),
        extra_body={"reasoning_effort": os.environ.get("GOOGLE_EFFORT", "low")} if thinking else off,
        thinking_off_body=off,
        thinking_tokens=int(os.environ.get("GOOGLE_THINKING_TOKENS", "4096")) if thinking else 0,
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
    if normalized == "deepseek":
        return deepseek()
    if normalized in {"google", "gemini"}:
        return google()
    raise ValueError(f"unknown LLM provider {name!r}; choose itera, local, openrouter, deepseek or google")


TRANSIENT_RETRY_DELAY = 2.0   # seconds before the one retry of a model after a transient failure


# Keys whose quota is spent or that the endpoint rejects, for the whole process: every later run skips them.
_SPENT_KEYS: set[str] = set()
_SPENT_MARKERS = (
    "monthly token quota", "quota exhausted", "insufficient_quota", "quota exceeded", "exceeded monthly quota",
    "token balance exhausted", "insufficient_credits", "insufficient balance", "invalid_api_key",
    "invalid api key", "authentication failed", "http 401", "http 402", "http 403",
)


# Keys resting after a rate limit (per-minute caps are per account), until a monotonic time; process-wide.
_KEY_REST_UNTIL: dict[str, float] = {}
KEY_REST_SECONDS = 60.0
MAX_KEY_RESTS = 3   # per call and key: a server that only ever answers 429 still ends in an error


def rate_limited(exc: Exception) -> bool:
    """A temporary per-account limit (HTTP 429 / rate limit), not a spent or rejected key."""
    message = str(exc).lower()
    return ("http 429" in message or "rate limit" in message or "rate_limit" in message) and not key_spent(exc)


def key_spent(exc: Exception) -> bool:
    """This key cannot serve again (quota spent, unpaid or rejected); a plain rate limit is not. Any limit
    stated per month counts as spent, whatever its wording: it will not lift during a run."""
    message = str(exc).lower()
    # a quota stated per minute (Google free tier: "quota exceeded ... per minute ... retry in 4s") lifts soon
    if re.search(r"per ?minute|perminute|retry in \d", message):
        return False
    monthly = re.search(r"\bmonth(ly)?\b", message) and re.search(r"limit|quota|token", message)
    return bool(monthly) or any(marker in message for marker in _SPENT_MARKERS)


def dropped_connection(exc: Exception) -> bool:
    """The request was lost in transit, by an overloaded gateway or to a rate limit: worth one more try."""
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException, TimeoutError)):
        return True
    message = str(exc).lower()
    return (any(token in message for token in ("stream ended", "connection reset", "rate limit",
                                                  "internal error", "idle timeout"))
            or re.search(r"http (429|500|502|503|504)\b", message) is not None)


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
        self._adapters: dict[tuple[int, str, bool], DeepSeekAdapter] = {}

    def _adapter(self, provider_index: int, key: str, thinking: bool = True) -> DeepSeekAdapter:
        if (provider_index, key, thinking) not in self._adapters:
            provider = self.providers[provider_index]
            body = provider.extra_body if thinking else {**provider.extra_body, **provider.thinking_off_body}
            self._adapters[(provider_index, key, thinking)] = DeepSeekAdapter(
                api_key=key,
                base_url=provider.base_url,
                timeout=provider.timeout,
                extra_headers=provider.extra_headers,
                extra_body=body,
            )
        return self._adapters[(provider_index, key, thinking)]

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
        thinking: bool = True,
    ):
        """`thinking=False` sends the provider's thinking-off fields and no thinking allowance."""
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
            for provider_index, (provider, limit) in enumerate(zip(self.providers, self._limits)):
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
                if reply_limit is not None and provider.thinking_tokens and thinking:
                    reply_limit += provider.thinking_tokens
                provider_failed = False
                for model_index, selected_model in enumerate(models):
                    retried = False
                    rests = 0
                    while True:
                        live = [k for k in provider.api_keys if k not in _SPENT_KEYS]
                        ready = [k for k in live if _KEY_REST_UNTIL.get(k, 0.0) <= time.monotonic()]
                        if live and not ready:
                            # every live key is resting after a rate limit: wait for the first one to return
                            await asyncio.sleep(max(0.0, min(_KEY_REST_UNTIL[k] for k in live) - time.monotonic()))
                            continue
                        key = ready[0] if ready else None
                        if key is None:
                            last_error = LlmRequestError(
                                f"{provider.name}: all {len(provider.api_keys)} API keys are spent (quota exhausted)")
                            provider_failed = True
                            break
                        started = time.perf_counter()
                        try:
                            async with limit:
                                response = await self._adapter(provider_index, key, thinking).complete(LlmRequest(
                                    model=selected_model,
                                    messages=messages,
                                    tools=tools,
                                    signal=signal,
                                    temperature=provider.temperature if temperature is None else temperature,
                                    max_tokens=reply_limit,
                                ))
                        except Exception as exc:
                            if key_spent(exc):
                                # this key is done for the whole process; the next configured key takes over
                                _SPENT_KEYS.add(key)
                                left = [k for k in provider.api_keys if k not in _SPENT_KEYS]
                                n = len(provider.api_keys)
                                print(f"[llm] {provider.name}: key {provider.api_keys.index(key) + 1}/{n} spent "
                                      f"({str(exc)[:120]}); " + (f"switching to key {provider.api_keys.index(left[0]) + 1}/{n}"
                                                                if left else "no key left"),
                                      file=sys.stderr, flush=True)
                                self._emit({
                                    "role": role, "provider": provider.name, "model": selected_model,
                                    "outcome": "failure", "reason": "key_spent",
                                    "key": f"{provider.api_keys.index(key) + 1}/{len(provider.api_keys)}",
                                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                                })
                                continue
                            if rate_limited(exc) and rests < MAX_KEY_RESTS * len(provider.api_keys):
                                # the account's per-minute limit: this key rests, the next one serves now
                                rests += 1
                                _KEY_REST_UNTIL[key] = time.monotonic() + KEY_REST_SECONDS
                                self._emit({
                                    "role": role, "provider": provider.name, "model": selected_model,
                                    "outcome": "failure", "reason": "key_rate_limited",
                                    "key": f"{provider.api_keys.index(key) + 1}/{len(provider.api_keys)}",
                                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                                })
                                continue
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
                            if not retried and dropped_connection(exc):
                                # a dropped connection or rate limit says nothing about the model: one more try
                                retried = True
                                await asyncio.sleep(TRANSIENT_RETRY_DELAY)
                                continue
                            break
                        self._emit({
                            "role": role, "provider": provider.name, "model": selected_model,
                            "outcome": "success", "reason": None,
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                        })
                        return response
                    if key is None:
                        break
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
