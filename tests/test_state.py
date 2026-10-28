import asyncio

import pytest

from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.orchestration.planned import RunConfig
from dsh_py.state import Budget


@pytest.mark.asyncio
async def test_budget_aggregates_model_usage_tokens_across_calls():
    responses = iter([
        {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
         "reasoning_tokens": 5, "cache_read_tokens": 30, "cost": 0.01},
        {"input_tokens": 40, "output_tokens": 10, "total_tokens": 50,
         "reasoning_tokens": None, "cache_read_tokens": None, "cost": 0.02},
    ])

    async def llm(messages, tools, signal):
        return LlmResponse(message={"role": "assistant", "content": []}, usage=next(responses))

    budget = Budget(max_llm_calls=3, max_seconds=10)
    counted = budget.wrap(llm)
    await counted([], [], asyncio.Event())
    await counted([], [], asyncio.Event())

    assert budget.llm_calls == 2
    assert budget.input_tokens == 140
    assert budget.output_tokens == 30
    assert budget.total_tokens == 170
    assert budget.reasoning_tokens == 5
    assert budget.cache_read_tokens == 30
    assert budget.cost == pytest.approx(0.03)
    assert budget.usage == {
        "input_tokens": 140,
        "output_tokens": 30,
        "total_tokens": 170,
        "reasoning_tokens": 5,
        "cache_read_tokens": 30,
    }


def test_run_config_exposes_independent_ablation_switches():
    legacy = RunConfig()
    assert legacy.reasoning_enabled is False
    assert legacy.verification_enabled is False
    assert legacy.semantic_repair_enabled is False
    assert legacy.provider_fallback_enabled is True
    assert legacy.max_verification_rounds == 1

    full = RunConfig(
        reasoning_enabled=True,
        verification_enabled=True,
        semantic_repair_enabled=True,
        max_verification_rounds=2,
    )
    assert full.reasoning_enabled and full.verification_enabled and full.semantic_repair_enabled
    assert full.max_verification_rounds == 2


def test_run_config_rejects_negative_verification_rounds():
    with pytest.raises(ValueError, match="max_verification_rounds"):
        RunConfig(max_verification_rounds=-1)
