"""Tool definition and schema helpers for dsh_py.

Derived from packages/core/tools/src/schema.ts and types.ts.
Uses Pydantic BaseModel for parameter schema generation.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Sequence
from pydantic import BaseModel, ConfigDict, Field


@dataclass
class ToolSchema:
    """Model-facing declaration of a tool's capabilities."""
    name: str
    description: str
    parameters: dict[str, Any]


class ToolRunContext(BaseModel):
    """Execution context provided to a running tool body."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    call_id: str
    name: str
    arguments: Any  # see ToolExecutionInput.arguments
    agent: str | None = None
    signal: Any = None  # asyncio.Event or similar cooperative cancellation token
    additional_contexts: list[dict[str, Any]] = Field(default_factory=list)

    def defer_context(self, context: dict[str, Any]) -> None:
        """Add context to be returned after tool completes."""
        self.additional_contexts.append(context)


@dataclass
class ToolDefinition:
    """Registered capability in the tool registry."""
    name: str
    description: str
    parameters: type[BaseModel] | dict[str, Any]
    execute: Callable[[Any, ToolRunContext], Awaitable[Any] | Any]
    is_concurrency_safe: Callable[[dict[str, Any]], bool] | bool = False
    # ``async`` executes on the event loop and is appropriate for native async
    # I/O. ``thread`` moves a blocking/synchronous body off the event loop so
    # concurrency-safe calls in the same model-requested batch can truly
    # overlap. Exclusivity remains a separate scheduling concern controlled by
    # ``is_concurrency_safe``.
    execution_kind: Literal["async", "thread"] = "async"
    timeout_seconds: float | None = None
    finalize_content: Callable[[ToolRunContext, Any], list[dict[str, Any]] | None] | None = None
    concludes_turn: bool = False

    def to_schema(self) -> ToolSchema:
        """Project model-facing tool schema."""
        if isinstance(self.parameters, type) and issubclass(self.parameters, BaseModel):
            # Titles only repeat the property names, and the schema is resent with every call
            parameters_dict = _drop_titles(self.parameters.model_json_schema())
        elif isinstance(self.parameters, dict):
            parameters_dict = self.parameters
        else:
            parameters_dict = {"type": "object", "properties": {}}

        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=parameters_dict,
        )


def _drop_titles(node: Any) -> Any:
    """Remove pydantic's generated `title` keys at every level (a property named "title" is kept)."""
    if isinstance(node, list):
        return [_drop_titles(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {key: (_drop_titles(value) if key != "properties" else
                  {name: _drop_titles(prop) for name, prop in value.items()})
            for key, value in node.items() if not (key == "title" and isinstance(value, str))}


class BaseTool(ABC):
    """Class-based contract implemented by every stateful or reusable tool.

    ``definition`` declares the model-facing action and execution policy;
    ``execute`` is the only tool body the registry dispatches. Functional
    tools may continue to use :func:`define_tool` as a lightweight adapter.
    """

    @abstractmethod
    def name(self) -> str:
        """Return the stable registry and model-facing tool name."""

    @abstractmethod
    def definition(self) -> ToolDefinition:
        """Return this tool's schema and execution policy contract."""

    @abstractmethod
    async def execute(self, arguments: Any, context: ToolRunContext) -> Any:
        """Execute validated arguments and return the raw tool value."""


def define_tool(
    name: str,
    description: str,
    parameters: type[BaseModel] | dict[str, Any],
    execute: Callable[[Any, ToolRunContext], Awaitable[Any] | Any],
    *,
    is_concurrency_safe: Callable[[dict[str, Any]], bool] | bool = False,
    execution_kind: Literal["async", "thread"] = "async",
    timeout_seconds: float | None = None,
    finalize_content: Callable[[ToolRunContext, Any], list[dict[str, Any]] | None] | None = None,
    concludes_turn: bool = False,
) -> ToolDefinition:
    """Helper to construct a typed ToolDefinition."""
    return ToolDefinition(
        name=name,
        description=description,
        parameters=parameters,
        execute=execute,
        is_concurrency_safe=is_concurrency_safe,
        execution_kind=execution_kind,
        timeout_seconds=timeout_seconds,
        finalize_content=finalize_content,
        concludes_turn=concludes_turn,
    )
