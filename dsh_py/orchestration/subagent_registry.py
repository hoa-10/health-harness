"""Typed subagent catalog shared by planning, validation, and execution."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping


CatalogView = Literal["all", "planner", "plan"]


@dataclass(frozen=True)
class AgentSpec:
    """Internal contract for one selectable worker.

    Tool and metric scopes are authorization data and are intentionally absent
    from model-facing catalog renderers.
    """

    role: str
    tools: tuple[str, ...]
    metrics: tuple[str, ...]
    prompt_file: bool = False
    planner_visible: bool = True
    plan_allowed: bool = True
    requires_literature: bool = False


class SubagentRegistryError(ValueError):
    """Base error for invalid subagent catalog operations."""


class DuplicateSubagentError(SubagentRegistryError):
    """Raised when a stable subagent name is registered twice."""


class UnknownSubagentError(SubagentRegistryError):
    """Raised when planning or execution requests an unknown subagent."""


class SubagentRegistry:
    """Ordered registry bridging the planner and subagent execution layer."""

    def __init__(self) -> None:
        self._agents: dict[str, AgentSpec] = {}

    @property
    def mapping(self) -> Mapping[str, AgentSpec]:
        """Read-only compatibility view of all registered agents."""
        return MappingProxyType(self._agents)

    def register(self, name: str, spec: AgentSpec) -> None:
        """Register one stable subagent contract."""
        normalized = name.strip()
        if not normalized:
            raise ValueError("subagent name must not be empty")
        if normalized in self._agents:
            raise DuplicateSubagentError(f"subagent {normalized!r} is already registered")
        self._agents[normalized] = spec

    def get(self, name: str) -> AgentSpec:
        """Resolve one exact name or raise an actionable typed error."""
        try:
            return self._agents[name]
        except KeyError as exc:
            available = ", ".join(self._agents) or "(none)"
            raise UnknownSubagentError(
                f"unknown subagent {name!r}; available: {available}"
            ) from exc

    def list(
        self,
        *,
        view: CatalogView = "all",
        literature_search: bool = True,
    ) -> tuple[str, ...]:
        """List names in deterministic registration order for one audience."""
        if view not in ("all", "planner", "plan"):
            raise ValueError(f"unknown catalog view {view!r}")
        names: list[str] = []
        for name, spec in self._agents.items():
            if spec.requires_literature and not literature_search:
                continue
            if view == "planner" and not spec.planner_visible:
                continue
            if view == "plan" and not spec.plan_allowed:
                continue
            names.append(name)
        return tuple(names)

    def render_markdown(
        self,
        *,
        view: CatalogView = "planner",
        literature_search: bool = True,
    ) -> str:
        """Render the compact capability catalog placed in the planner prompt."""
        return "\n".join(
            f"- {name}: {self.get(name).role}"
            for name in self.list(view=view, literature_search=literature_search)
        )

    def render_structured(
        self,
        *,
        view: CatalogView = "planner",
        literature_search: bool = True,
    ) -> list[dict[str, str]]:
        """Render safe structured catalog data for validation, logs, and judges."""
        return [
            {"name": name, "role": self.get(name).role}
            for name in self.list(view=view, literature_search=literature_search)
        ]
