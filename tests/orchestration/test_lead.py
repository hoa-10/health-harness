"""The lead agent works each request in a tool loop: it surveys the data itself, answers when the results settle
the request, and delegates to specialists only when it needs to. Its final reply is checked by code and reviewed
once by an independent model call."""

from __future__ import annotations

import json

import pytest

from dsh_py import prompts as hp
from dsh_py.llm import DeepSeekAdapter
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.lead import LEAD_MEASURE_TOOLS, LEAD_TOOLS, parse_review
from dsh_py.orchestration.planned import RunConfig
from dsh_py.runner import run_task
from dsh_py.wearable.tools import WEARABLE_TOOLS
from tests.fixtures import PASS, call, daily, delegate, fake_provider, make_input, reply, role_of, tool_results

MEASURING = RunConfig(lead_tools=LEAD_MEASURE_TOOLS)            # single-agent ablation: the lead measures itself
NO_REVIEW = RunConfig(verification_enabled=False, lead_tools=LEAD_MEASURE_TOOLS)


def _input() -> str:
    return make_input({"RHR": daily(28, lambda i: 60.0), "Steps": daily(28, lambda i: 8000.0)})


def _last_user(req) -> str:
    return json.dumps(next(m["content"] for m in reversed(req.messages) if m["role"] == "user"), ensure_ascii=False)


async def _run(monkeypatch, tmp_path, script, config=None):
    """`script(role, req, seen)` answers every model call; returns (result, [(role, req)])."""
    seen = []

    async def complete(self, req):
        role = role_of(req.messages[0]["content"])
        seen.append((role, req))
        return script(role, req, seen)

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await run_task(_input(), provider=fake_provider(), workspace=tmp_path, config=config)
    return result, seen


def test_lead_prompts_are_generic_and_split_by_purpose():
    for text in (hp.LEAD, hp.ANSWER, hp.DELEGATE.template):
        assert not [tool for tool in WEARABLE_TOOLS if tool in text]       # tools describe themselves
    assert "Answer: <letter>" in hp.ANSWER and "Answer: <letter>" not in hp.LEAD   # option rules only with options
    rendered = hp.DELEGATE.substitute(agents=ha.catalog_text())
    assert "$agents" not in rendered and "cardio_agent" in rendered


@pytest.mark.asyncio
async def test_the_lead_surveys_with_its_own_tools_and_answers_without_delegating(tmp_path, monkeypatch):
    def script(role, req, seen):
        if role == "lead":
            if not tool_results(req.messages):
                return call("analyze_metric", {"metric": "rhr"})
            return reply("Mean RHR is 60.0 bpm.\nAnswer: A")
        assert role == "review"
        return reply(PASS)

    result, seen = await _run(monkeypatch, tmp_path, script, MEASURING)
    state = result.state
    assert [role for role, _ in seen] == ["lead", "lead", "review"]
    assert [t["name"] for t in seen[0][1].tools] == [*LEAD_MEASURE_TOOLS, "delegate"]
    assert state.choice == "A" and state.ok and state.mode == "DIRECT" and state.plan.nodes == []
    assert list(state.findings) == ["F1"] and '"summary"' in state.findings["F1"]
    assert tool_results(seen[1][1].messages)[0].startswith("[F1] ")         # the lead can refer to it by tag
    assert "[budget left:" in json.dumps(seen[1][1].messages[-1])          # it knows what it has left
    assert state.verifications == [{"status": "pass", "issues": [], "round": 1}]
    assert state.nodes["lead"].tools == ["analyze_metric"]


@pytest.mark.asyncio
async def test_a_reply_without_an_answer_line_is_sent_back_once_to_fix(tmp_path, monkeypatch):
    def script(role, req, seen):
        return reply("Mean RHR is 60.0 bpm.") if len(seen) == 1 else reply("Mean RHR is 60.0 bpm.\nAnswer: A")

    result, seen = await _run(monkeypatch, tmp_path, script, NO_REVIEW)
    assert result.state.choice == "A" and len(seen) == 2
    assert "Your answer was not accepted yet" in _last_user(seen[1][1]) and "Answer: <letter>" in _last_user(seen[1][1])


@pytest.mark.asyncio
async def test_a_figure_no_tool_returned_is_sent_back_to_fix(tmp_path, monkeypatch):
    def script(role, req, seen):
        return reply("Mean RHR is 75 bpm.\nAnswer: B") if len(seen) == 1 else reply("Mean RHR is 60 bpm.\nAnswer: A")

    result, seen = await _run(monkeypatch, tmp_path, script, NO_REVIEW)
    assert "75" in _last_user(seen[1][1]) and result.state.choice == "A"
    numbers_off = RunConfig(verification_enabled=False, output_policy=False)
    result, seen = await _run(monkeypatch, tmp_path, lambda role, req, seen: reply("RHR 75 bpm.\nAnswer: B"),
                              numbers_off)
    assert result.state.choice == "B" and len(seen) == 1                    # benchmark scoring skips the check


@pytest.mark.asyncio
async def test_a_review_that_asks_for_revision_sends_the_issues_back_to_the_lead(tmp_path, monkeypatch):
    def script(role, req, seen):
        if role == "review":
            return reply('{"status": "revise", "issues": ["option B contradicts the measured mean"]}')
        lead_calls = [r for r, _ in seen if r == "lead"]
        return reply("Answer: B") if len(lead_calls) == 1 else reply("Answer: A")

    result, seen = await _run(monkeypatch, tmp_path, script)
    assert [role for role, _ in seen] == ["lead", "review", "lead"]
    assert "An independent review of your answer raised" in _last_user(seen[2][1])
    assert "option B contradicts" in _last_user(seen[2][1])
    review_input = _last_user(seen[1][1])
    assert "Proposed answer:" in review_input and "=== OPTIONS" in review_input
    assert result.state.choice == "A" and result.state.verifications[0]["status"] == "revise"


def test_review_verdicts_are_parsed_strictly():
    assert parse_review('ok {"status": "revise", "issues": []}') == {"status": "pass", "issues": []}
    assert parse_review('{"status": "pass", "issues": ["nit"]}') == {"status": "pass", "issues": []}
    with pytest.raises(ValueError):
        parse_review('{"status": "maybe", "issues": []}')


@pytest.mark.asyncio
async def test_the_lead_delegates_and_hands_its_findings_to_the_task(tmp_path, monkeypatch):
    def script(role, req, seen):
        if role == "node":
            return reply("CONCLUSION: mean RHR 60.0 bpm\nEVIDENCE: summary mean 60.0 bpm over 28 days")
        results = tool_results(req.messages)
        if not results:
            return call("analyze_metric", {"metric": "rhr"})
        if len(results) == 1:
            return delegate({"id": "heart", "agent": "cardio_agent", "question": "Measure resting heart rate.",
                             "findings": ["F1"]})
        return reply("Mean RHR is 60.0 bpm.\nAnswer: A")

    result, seen = await _run(monkeypatch, tmp_path, script, NO_REVIEW)
    state = result.state
    node_input = _last_user(next(req for role, req in seen if role == "node"))
    assert node_input.index("The user's request and supplied data") < node_input.index("YOUR TASK:")
    assert "=== OPTIONS" in node_input and "[F1]" in node_input and "FINDINGS YOU BUILD ON" in node_input
    assert state.mode == "PLAN" and state.plan.nodes == [{"id": "d1_heart", "agent": "cardio_agent",
                                                          "question": "Measure resting heart rate.",
                                                          "purpose": "it answers the request"}]
    assert state.nodes["d1_heart"].ok and "CONCLUSION: mean RHR 60.0 bpm" in state.findings["F2"]
    assert state.choice == "A"


@pytest.mark.asyncio
async def test_an_invalid_delegation_comes_back_as_a_tool_error_to_fix(tmp_path, monkeypatch):
    def script(role, req, seen):
        if role == "node":
            return reply("CONCLUSION: mean RHR 60.0 bpm")
        results = tool_results(req.messages)
        if not results:
            return delegate({"id": "x", "agent": "nutrition_agent", "question": "Measure diet."})
        if len(results) == 1:
            return delegate({"id": "heart", "agent": "cardio_agent", "question": "Measure resting heart rate."},
                            call_id="d2")
        return reply("Answer: A")

    result, seen = await _run(monkeypatch, tmp_path, script, NO_REVIEW)
    first = tool_results(seen[1][1].messages)[0]
    assert "nutrition_agent" in first and "is not one of" in first
    assert list(result.state.plan.nodes[0].values())[:2] == ["d1_heart", "cardio_agent"]


@pytest.mark.asyncio
async def test_force_plan_makes_the_lead_delegate_before_it_answers(tmp_path, monkeypatch):
    def script(role, req, seen):
        if role == "node":
            return reply("CONCLUSION: mean RHR 60.0 bpm")
        if len(seen) == 1:
            return reply("Answer: A")                                       # tries to answer at once
        if not tool_results(req.messages):
            return delegate({"id": "heart", "agent": "cardio_agent", "question": "Measure resting heart rate."})
        return reply("Answer: A")

    result, seen = await _run(monkeypatch, tmp_path, script, RunConfig(force_plan=True, verification_enabled=False))
    assert "requires you to delegate" in _last_user(seen[0][1])
    assert "call `delegate` before answering" in _last_user(seen[1][1])
    assert result.state.mode == "PLAN" and result.state.choice == "A"


@pytest.mark.asyncio
async def test_without_delegation_the_lead_works_alone(tmp_path, monkeypatch):
    result, seen = await _run(monkeypatch, tmp_path, lambda role, req, seen: reply("Answer: A"),
                              RunConfig(delegation_enabled=False, verification_enabled=False,
                                        lead_tools=LEAD_MEASURE_TOOLS))
    assert [t["name"] for t in seen[0][1].tools] == list(LEAD_MEASURE_TOOLS) and result.state.choice == "A"


@pytest.mark.asyncio
async def test_by_default_the_orchestrator_has_no_tools_and_only_delegates(tmp_path, monkeypatch):
    result, seen = await _run(monkeypatch, tmp_path, lambda role, req, seen: reply("Answer: A"),
                              RunConfig(verification_enabled=False))
    assert LEAD_TOOLS == () and [t["name"] for t in seen[0][1].tools] == ["delegate"]


@pytest.mark.asyncio
async def test_a_second_delegation_beyond_the_limit_is_refused(tmp_path, monkeypatch):
    def script(role, req, seen):
        if role == "node":
            return reply("CONCLUSION: mean RHR 60.0 bpm")
        results = tool_results(req.messages)
        if len(results) < 2:
            return delegate({"id": f"t{len(results)}", "agent": "cardio_agent", "question": "Measure rhr."},
                            call_id=f"d{len(results)}")
        return reply("Answer: A")

    result, seen = await _run(monkeypatch, tmp_path, script, RunConfig(max_delegations=1, verification_enabled=False))
    assert "delegation limit reached" in tool_results(seen[-1][1].messages)[1]
    assert len(result.state.plan.nodes) == 1


@pytest.mark.asyncio
async def test_lead_and_workers_share_one_tool_cache_but_not_each_others_metric_scope(tmp_path, monkeypatch):
    import dsh_py.wearable.tools as wt
    computed = []
    original = wt.an.query_metric

    def counted(*args, **kwargs):
        computed.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(wt.an, "query_metric", counted)
    query = {"metric": "rhr", "start_date": "2025-06-23", "end_date": "2025-07-20"}

    def script(role, req, seen):
        if role == "node":
            if not tool_results(req.messages):
                return call("query_metric", query)
            if len(tool_results(req.messages)) == 1:
                return call("query_metric", {**query, "metric": "steps"}, call_id="c2")   # outside cardio's scope
            return reply("CONCLUSION: mean RHR 60.0 bpm")
        results = tool_results(req.messages)
        if not results:
            return call("query_metric", {**query, "metric": "steps"})
        if len(results) == 1:
            return call("query_metric", query, call_id="c2")
        if len(results) == 2:
            return delegate({"id": "heart", "agent": "cardio_agent", "question": "Measure resting heart rate."})
        return reply("Answer: A")

    result, seen = await _run(monkeypatch, tmp_path, script, NO_REVIEW)
    assert computed == ["steps", "rhr"]                                     # the worker's rhr read came from cache
    node_results = tool_results(next(req for role, req in reversed(seen) if role == "node").messages)
    assert "outside this agent's permitted metrics" in node_results[1]      # cached steps never reach cardio_agent
    assert result.state.choice == "A"


@pytest.mark.asyncio
async def test_a_server_failure_ends_the_run_with_a_failure_not_a_crash(tmp_path, monkeypatch):
    from dsh_py.llm.base import LlmRequestError
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "TRANSIENT_RETRY_DELAY", 0)

    async def complete(self, req):
        raise LlmRequestError("HTTP 500: IteraCompute encountered an internal error")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await run_task(_input(), provider=fake_provider(), workspace=tmp_path)
    assert result.state.failure and "internal error" in result.state.failure and not result.state.ok


@pytest.mark.asyncio
async def test_survey_lead_has_only_survey_tools_and_specialists_keep_theirs(tmp_path, monkeypatch):
    from dsh_py.wearable.tools import SURVEY_TOOLS
    config = RunConfig(lead_tools=SURVEY_TOOLS, force_plan=True)

    def script(role, req, seen):
        if role == "lead":
            if not tool_results(req.messages):
                return call("survey_level", {"metrics": ["rhr"]})
            if len(tool_results(req.messages)) == 1:
                return delegate({"id": "rhr_level", "agent": "cardio_agent", "question": "Mean RHR over the window?"})
            return reply("Mean RHR is 60.0 bpm.\nAnswer: A")
        if role == "node":
            return reply("Mean RHR over the window is 60.0 bpm.")
        return reply(PASS)

    result, seen = await _run(monkeypatch, tmp_path, script, config)
    lead_tools = [t["name"] for t in seen[0][1].tools]
    node_tools = next([t["name"] for t in req.tools] for role, req in seen if role == "node")
    assert lead_tools == [*SURVEY_TOOLS, "delegate"]
    assert "trajectory_profile" in node_tools and not set(SURVEY_TOOLS) & set(node_tools)
    assert result.state.choice == "A" and result.state.mode == "PLAN"


def test_lead_prompt_names_only_abilities_the_lead_has():
    both, forced = hp.lead_prompt(), hp.lead_prompt(force=True)
    alone, planner = hp.lead_prompt(delegate=False), hp.lead_prompt(survey=False)
    assert "Decide whether to delegate" in both and "this run requires it" in forced
    assert "delegate" not in alone and "specialist agents" not in alone
    assert "Survey that evidence with your tools" not in planner and "no tools that read the daily values" in planner
    assert "$" not in both + forced + alone + planner
    with pytest.raises(ValueError):
        hp.lead_prompt(survey=False, delegate=False)


@pytest.mark.asyncio
async def test_plan_only_lead_has_just_delegate_and_must_use_it(tmp_path, monkeypatch):
    config = RunConfig(lead_tools=(), force_plan=True)

    def script(role, req, seen):
        if role == "lead":
            if not tool_results(req.messages):
                return delegate({"id": "rhr_level", "agent": "cardio_agent", "question": "Mean RHR over the window?"})
            return reply("Mean RHR is 60.0 bpm.\nAnswer: A")
        if role == "node":
            return reply("Mean RHR over the window is 60.0 bpm.")
        return reply(PASS)

    result, seen = await _run(monkeypatch, tmp_path, script, config)
    assert [t["name"] for t in seen[0][1].tools] == ["delegate"]
    assert "no tools that read the daily values" in json.dumps(seen[0][1].messages[0])
    assert result.state.choice == "A" and result.state.mode == "PLAN"
