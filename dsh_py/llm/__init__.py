"""LLM adapter interfaces, the OpenAI-compatible chat-completions adapter, and providers
(IteraCompute or a local llama.cpp server)."""

from dsh_py.llm.base import (
    AssistantStreamEvent,
    FinishEvent,
    LlmAdapter,
    LlmRequest,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    UsageEvent,
)
from dsh_py.llm.deepseek_adapter import DeepSeekAdapter
from dsh_py.llm.providers import (
    LlmProvider,
    ResilientLlmClient,
    iteracompute,
    local_qwen,
    make_llm,
    provider_by_name,
)

__all__ = [
    "AssistantStreamEvent",
    "DeepSeekAdapter",
    "FinishEvent",
    "LlmAdapter",
    "LlmProvider",
    "ResilientLlmClient",
    "LlmRequest",
    "ReasoningDeltaEvent",
    "TextDeltaEvent",
    "ToolCallDeltaEvent",
    "UsageEvent",
    "iteracompute",
    "local_qwen",
    "make_llm",
    "provider_by_name",
]
