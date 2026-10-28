from __future__ import annotations

import pytest

from dsh_py.orchestration import agents as health_agents
from dsh_py.orchestration.subagent_registry import (
    AgentSpec,
    DuplicateSubagentError,
    SubagentRegistry,
    UnknownSubagentError,
)


def spec(role: str, **kwargs) -> AgentSpec:
    return AgentSpec(role=role, tools=("internal_tool",), metrics=("private_metric",), **kwargs)


def test_registry_register_get_and_list_preserve_order():
    registry = SubagentRegistry()
    first = spec("Analyzes movement patterns.")
    second = spec("Analyzes sleep patterns.")

    registry.register("activity_agent", first)
    registry.register("sleep_agent", second)

    assert registry.get("activity_agent") is first
    assert registry.list() == ("activity_agent", "sleep_agent")


def test_registry_rejects_duplicate_and_unknown_names_with_typed_errors():
    registry = SubagentRegistry()
    registry.register("activity_agent", spec("Analyzes movement patterns."))

    with pytest.raises(DuplicateSubagentError, match="activity_agent"):
        registry.register("activity_agent", spec("Replacement"))
    with pytest.raises(UnknownSubagentError, match="available: activity_agent"):
        registry.get("missing_agent")


def test_registry_views_centralize_planner_visibility_and_runtime_permission():
    registry = SubagentRegistry()
    registry.register("visible", spec("Visible role."))
    registry.register("dashboard", spec("Dashboard role.", planner_visible=False))
    registry.register(
        "evidence", spec("Evidence role.", requires_literature=True),
    )
    registry.register(
        "general", spec("Internal role.", planner_visible=False, plan_allowed=False),
    )

    assert registry.list(view="planner") == ("visible", "evidence")
    assert registry.list(view="planner", literature_search=False) == ("visible",)
    assert registry.list(view="plan") == ("visible", "dashboard", "evidence")
    assert registry.list(view="plan", literature_search=False) == ("visible", "dashboard")


def test_model_facing_renderers_expose_roles_but_not_metrics_or_tools():
    registry = SubagentRegistry()
    registry.register("activity_agent", spec("Measures and compares movement patterns over time."))

    markdown = registry.render_markdown()
    structured = registry.render_structured()

    assert markdown == "- activity_agent: Measures and compares movement patterns over time."
    assert structured == [{
        "name": "activity_agent",
        "role": "Measures and compares movement patterns over time.",
    }]
    assert "private_metric" not in markdown
    assert "internal_tool" not in markdown
    assert set(structured[0]) == {"name", "role"}


def test_health_registry_compatibility_views_use_one_source_of_truth():
    assert health_agents.SUBAGENTS.list() == tuple(health_agents.AGENTS)
    assert health_agents.catalog_text() == health_agents.SUBAGENTS.render_markdown(view="planner")
    assert health_agents.plannable() == list(health_agents.SUBAGENTS.list(view="plan"))
    assert health_agents.planner_catalog() == {
        item["name"]: item["role"]
        for item in health_agents.SUBAGENTS.render_structured(view="planner")
    }
    catalog = health_agents.catalog_text().lower()
    assert "metrics:" not in catalog
    assert "tools:" not in catalog
