"""RunState: the single in-memory state of one run_task() call, for every level.

    RunState
    ├─ input:    task (question + data), clock, workspace, route decision (tier = level)
    ├─ plan:     the tasks that ran (id, agent, depends_on, question) + every plan attempt
    ├─ nodes:    {id: one agent run: agent, question, status, attempts, conclusion,
    │            missing, tools called, artifacts, problems, timing}
    ├─ answer, choice, withheld (an answer the output judge held back), dashboard
    ├─ judges:   output reviews (scores, problems), warnings (judge doubts on a released answer)
    ├─ failure
    └─ budget:   LLM calls, cost, deadline

It keeps what a run decided and concluded, not how: raw tool results, prompts and
every message stay in the session log. Only orchestration code writes to it (runner,
planned pipeline); an agent gets its input and returns its reply, which the coordinator
commits, so parallel branches never race. Direct policies record one ``direct`` node;
the hard policy records one node per planned task.
"""

from __future__ import annotations

import asyncio
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    @asynccontextmanager
    async def timeout(delay: float) -> AsyncIterator[None]:
        """asyncio.timeout for Python 3.10: cancel the current task after `delay`
        seconds and surface that cancellation as TimeoutError."""
        task, fired = asyncio.current_task(), []
        handle = asyncio.get_running_loop().call_later(max(delay, 0), lambda: (fired.append(1), task.cancel()))
        try:
            yield
        except asyncio.CancelledError:
            if fired:
                raise TimeoutError from None
            raise
        finally:
            handle.cancel()

from dsh_py.engine.agent.loop import LlmCallable

NodeStatus = Literal["pending", "running", "done", "failed"]


class BudgetExceeded(RuntimeError):
    """The run's LLM-call budget is spent."""


@dataclass
class RunInput:
    task: str                      # the user's question with their pasted data
    clock: str                     # current local date/time given to the models
    workspace: str
    decision: dict[str, Any]       # RouteDecision as a dict: tier, jev_tier, probabilities, ...
    model_input: str = ""          # what the models see (raw daily lines replaced by a description)
    data: Any = None               # parsed WearableBundle, or None when the input is not in that format
    output_format: str = ""         # extra output contract for the final answer (e.g. a benchmark's lines)

    def __post_init__(self) -> None:
        self.model_input = self.model_input or self.task

    @property
    def tier(self) -> str:
        return self.decision["tier"]


@dataclass
class PlanState:
    nodes: list[dict[str, Any]] = field(default_factory=list)    # the plan that ran
    history: list[dict[str, Any]] = field(default_factory=list)  # every attempt: plan or problems


@dataclass
class NodeState:
    """One agent run: a task of the hard plan, or a direct easy/medium agent."""
    id: str
    agent: str
    question: str                            # what it was asked
    status: NodeStatus = "pending"
    attempts: int = 0
    conclusion: str = ""                     # its CONCLUSION / EVIDENCE (or whole reply when it gave none)
    missing: list[str] = field(default_factory=list)    # what it said it could not deliver
    tools: list[str] = field(default_factory=list)      # tools it called, in order
    trace: list[dict[str, Any]] = field(default_factory=list)  # tool calls, results and replies (agents.trace_of)
    artifacts: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)   # why it failed
    dashboard: dict[str, Any] | None = None             # dashboard_agent nodes only
    evidence: dict[str, Any] | None = None              # evidence_agent nodes only
    started_at: float | None = None
    finished_at: float | None = None

    @property
    def ok(self) -> bool:
        return self.status == "done"

    @property
    def seconds(self) -> float | None:
        if self.started_at is None or self.finished_at is None:
            return None
        return round(self.finished_at - self.started_at, 3)


@dataclass
class Budget:
    """Single choke point for every LLM call of the run: counts calls, sums cost,
    holds the deadline."""
    max_llm_calls: int
    max_seconds: float
    llm_calls: int = 0
    cost: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    started: float = field(default_factory=time.monotonic)

    @property
    def deadline(self) -> float:
        return self.started + self.max_seconds

    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    @property
    def usage(self) -> dict[str, int]:
        """Run-level token totals in the provider-neutral usage vocabulary."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_read_tokens": self.cache_read_tokens,
        }

    def wrap(self, llm: LlmCallable) -> LlmCallable:
        async def counted(messages, tools, signal):
            if self.llm_calls >= self.max_llm_calls:
                raise BudgetExceeded(f"LLM call budget exhausted ({self.max_llm_calls} calls)")
            self.llm_calls += 1
            response = await llm(messages, tools, signal)
            usage = response.usage or {}
            self.cost += float(usage.get("cost") or 0)
            input_tokens = int(usage.get("input_tokens") or 0)
            output_tokens = int(usage.get("output_tokens") or 0)
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.total_tokens += int(usage.get("total_tokens") or input_tokens + output_tokens)
            self.reasoning_tokens += int(usage.get("reasoning_tokens") or 0)
            self.cache_read_tokens += int(usage.get("cache_read_tokens") or 0)
            return response
        for attribute in ("context_window", "max_output_tokens"):
            if hasattr(llm, attribute):
                setattr(counted, attribute, getattr(llm, attribute))
        return counted

    def add_cost(self, body: dict[str, Any]) -> None:
        """Cost reported by a non-LLM call (Jev)."""
        self.cost += float((body.get("usage") or {}).get("cost") or 0)


@dataclass
class RunState:
    input: RunInput
    budget: Budget
    plan: PlanState = field(default_factory=PlanState)
    nodes: dict[str, NodeState] = field(default_factory=dict)
    answer: str = ""
    mode: str = ""
    mode_reason: str = ""
    assumptions: str = "none"
    choice: str | None = None      # option letter A-J, for multiple-choice inputs
    withheld: str = ""             # the decision's answer when the output judge held it back
    dashboard: dict[str, Any] | None = None
    judges: list[dict[str, Any]] = field(default_factory=list)   # output reviews: scores, problems
    verifications: list[dict[str, Any]] = field(default_factory=list)  # fresh-context evidence reviews
    warnings: list[str] = field(default_factory=list)            # judge doubts on the released answer
    failure: str | None = None

    @property
    def ok(self) -> bool:
        return self.failure is None and bool(self.answer.strip())
