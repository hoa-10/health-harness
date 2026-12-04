"""Agent turn and step loop for dsh_py.

Derived from packages/core/agent-loop/src/agent.ts.
Drives a session through turn and step boundaries:
- Phase state machine: Idle, Maintenance, Running.
- Pre-step: Inbox claim, system prompt rendering, surface updates.
- Step: Model invocation, assistant message commit, tool call scheduling.
- Post-step / Turn loop: Iterates while tool calls or queued inputs remain.
"""

from __future__ import annotations
import asyncio
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Sequence, Union

from dsh_py.engine.agent.inbox import AgentInbox, InboxTarget
from dsh_py.engine.agent.tool_calls import (
    RETRYABLE_TOOL_ERROR_CODES,
    ToolCallBlock,
    execute_tool_calls,
)
from dsh_py.engine.session.events import (
    AbortedReason,
    BlockedReason,
    CompletedReason,
    ErrorReason,
    MaxTokensReason,
    TurnEndReason,
)
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.system_prompt import SystemPromptAssembly
from dsh_py.engine.tools.registry import ToolRegistry
from dsh_py.engine.tools.pipeline import DenyDecision, ToolErrorInfo


# --- Phase Definitions (Section 5.3) ---

@dataclass
class IdlePhase:
    kind: Literal["idle"] = "idle"
    last_turn: int = 0


@dataclass
class MaintenancePhase:
    kind: Literal["maintenance"] = "maintenance"
    abort: asyncio.Event = field(default_factory=asyncio.Event)
    last_turn: int = 0
    wake_requested: bool = False


@dataclass
class RunningPhase:
    kind: Literal["running"] = "running"
    abort: asyncio.Event = field(default_factory=asyncio.Event)
    turn: int = 0
    step: int = 0
    wake_requested: bool = False


Phase = Union[IdlePhase, MaintenancePhase, RunningPhase]


# --- LLM Protocol / Data Structures ---

@dataclass
class LlmResponse:
    """Model response returned by LLM adapter."""
    message: dict[str, Any]
    usage: dict[str, Any] | None = None
    finish_reason: str = "stop"


LlmCallable = Callable[
    [list[dict[str, Any]], list[dict[str, Any]], asyncio.Event],
    Awaitable[LlmResponse],
]


@dataclass
class PreparedStep:
    kind: Literal["enter", "reject"]
    messages: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class LoopBudget:
    """Hard convergence and context limits for one agent turn.

    ``max_steps`` counts model calls. Tool limits are enforced by a registry
    pre-execute gate, so a model cannot bypass them with a multi-call batch.
    ``None`` keeps a limit disabled for backwards compatibility.
    """

    max_steps: int | None = None
    max_tool_calls: int | None = None
    max_tool_errors: int | None = None
    max_no_progress_steps: int | None = None
    max_recovery_attempts: int = 1
    max_context_tokens: int | None = None
    compact_at_fraction: float = 0.70
    block_repeated_tool_calls: bool = True
    strict_final: bool = True

    def __post_init__(self) -> None:
        for name in ("max_steps", "max_tool_calls", "max_tool_errors", "max_no_progress_steps",
                     "max_context_tokens"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive or None")
        if self.max_recovery_attempts < 0:
            raise ValueError("max_recovery_attempts must be non-negative")
        if not 0 < self.compact_at_fraction < 1:
            raise ValueError("compact_at_fraction must be between 0 and 1")


@dataclass
class _LoopRuntime:
    tool_calls: int = 0
    tool_errors: int = 0
    no_progress_steps: int = 0
    recovery_attempts: int = 0
    terminal: bool = False
    terminal_code: str = ""
    seen_calls: set[str] = field(default_factory=set)
    fact_hashes: set[str] = field(default_factory=set)
    final_checks: int = 0


def extract_surface_messages(session: SessionLog) -> list[dict[str, Any]]:
    """Extract model-visible message objects from the session log."""
    surface_msgs: list[dict[str, Any]] = []
    for event in session.events:
        if event.surface_op is not None and hasattr(event, "message"):
            surface_msgs.append(event.message)
    return surface_msgs


STEP_LIMIT_NOTE = "Step limit reached: no more tool calls. Answer now from the results you already have."
LOOP_LIMIT_NOTE = "Agent-loop budget reached: do not call tools again. Return the best supported conclusion now."
MAX_TOKENS_RECOVERY_NOTE = (
    "Your previous reply was cut off. Do not repeat the analysis or call tools. Return only the concise final "
    "conclusion required by the task; for multiple choice, begin with `Answer: <letter>` and add at most one "
    "short evidence sentence."
)
CONTEXT_FACT_LEDGER = "CONTEXT_FACT_LEDGER (deterministically compacted tool observations):"


def estimate_tokens(value: Any) -> int:
    """Cheap deterministic upper-level estimate used only for context control."""
    text = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    return max(1, math.ceil(len(text) / 4))


def compact_tool_history(messages: list[dict[str, Any]], max_context_tokens: int) -> list[dict[str, Any]]:
    """Replace completed tool exchanges with a bounded, code-made fact ledger.

    This never asks an LLM to summarize numeric evidence. Assistant tool-call
    messages and their tool results are removed together, preserving a valid
    chat-completions sequence.
    """
    kept: list[dict[str, Any]] = []
    observations: list[str] = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role == "tool":
            if isinstance(content, str):
                text = content
            else:
                text = "\n".join(
                    str(block.get("text", "")) for block in (content or []) if isinstance(block, dict)
                )
            observations.append(text[:400] + (" …" if len(text) > 400 else ""))
            continue
        if role == "assistant" and isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "tool-call" for block in content
        ):
            plain = [block for block in content if isinstance(block, dict) and block.get("type") == "text"]
            if plain:
                kept.append({**message, "content": plain})
            continue
        kept.append(message)

    if observations:
        char_budget = max(256, max_context_tokens * 2)
        ledger = CONTEXT_FACT_LEDGER + "\n" + "\n".join(
            f"[{index}] {text}" for index, text in enumerate(observations, 1)
        )
        if len(ledger) > char_budget:
            ledger = ledger[:char_budget] + " …[clipped]"
        kept.append({"role": "user", "content": [{"type": "text", "text": ledger}]})
    return kept


KEEP_RECENT_RESULTS = 3          # tool results kept whole when older ones are digested
DIGEST_CHARS = 400
DIGEST_NOTE = "(digest of an earlier result; repeat the same call to see it in full) "
FINAL_CHECK_NOTE = "Your answer was not accepted yet:\n{problems}\nFix this and give your complete final answer again."
_TAG = re.compile(r"^(\[F\d+\])\s*")
_KEPT_LINE = re.compile(r"^\s*(TASK|CONCLUSION|NOT DELIVERED)\b")


def _scalars(value: Any, prefix: str = "") -> list[str]:
    """`key=value` for every scalar of a JSON value, depth first; long lists are counted, not listed."""
    if isinstance(value, dict):
        return [item for key, child in value.items() for item in _scalars(child, f"{prefix}{key}.")]
    if isinstance(value, list):
        if len(value) <= 6 and all(not isinstance(v, (dict, list)) for v in value):
            return [f"{prefix[:-1]}={value}"] if prefix else [str(value)]
        return [f"{prefix[:-1]}=[{len(value)} items]"] if prefix else [f"[{len(value)} items]"]
    if isinstance(value, str) and len(value) > 60:
        value = value[:60] + "…"
    return [f"{prefix[:-1]}={value}"] if prefix else [str(value)]


def digest_tool_result(text: str, limit: int = DIGEST_CHARS) -> str:
    """A short, code-made stand-in for a tool result that is no longer recent: a JSON result keeps its scalar
    fields (the numbers), a delegation result keeps each task's CONCLUSION line, anything else its head. A
    leading finding tag ([F3]) is kept, so the agent can still refer to it."""
    tag = ""
    if found := _TAG.match(text):
        tag, text = found.group(1) + " ", text[found.end():]
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, (dict, list)):
        body = "; ".join(_scalars(data))
    elif kept := [line.strip() for line in text.splitlines() if _KEPT_LINE.match(line)]:
        body = "\n".join(kept)
    else:
        body = text
    return tag + (body if len(body) <= limit else body[:limit] + " …")


def digest_old_results(messages: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """The first `count` tool results replaced in place by their digests. Every call keeps its result in its
    position, so the conversation stays a valid tool-call sequence and the agent still sees which result
    answered which call. Deterministic: the same `count` always gives the same messages (a stable prefix)."""
    out, seen = [], 0
    for message in messages:
        if message.get("role") == "tool" and seen < count:
            seen += 1
            content = message.get("content")
            text = content if isinstance(content, str) else "\n".join(
                str(block.get("text", "")) for block in (content or []) if isinstance(block, dict))
            message = {**message, "content": [{"type": "text", "text": DIGEST_NOTE + digest_tool_result(text)}]}
        out.append(message)
    return out


class ReactLoopAgent:
    """Agent loop driving turns and steps against an LLM and ToolRegistry.

    `check_final(answer) -> problems`: a code-level check of a reply that ends the turn. When it finds
    problems, they go back to the model as a next-step message and the turn goes on (at most
    `max_final_checks` times per turn); then the reply stands as it is.
    """

    def __init__(
        self,
        session: SessionLog,
        registry: ToolRegistry | None = None,
        llm: LlmCallable | None = None,
        system_prompt: SystemPromptAssembly | None = None,
        inbox: AgentInbox | None = None,
        max_parallel_tool_calls: int = 4,
        max_steps: int | None = None,
        loop_budget: LoopBudget | None = None,
        check_final: Callable[[str], list[str]] | None = None,
        max_final_checks: int = 1,
    ) -> None:
        self.session = session
        self.check_final = check_final
        self.max_final_checks = max_final_checks
        self._digested = 0   # tool results shown as digests from now on (only grows: the prefix stays stable)
        self.registry = registry or ToolRegistry()
        self.llm = llm
        self.system_prompt = system_prompt or SystemPromptAssembly()
        self.inbox = inbox or AgentInbox()
        self.max_parallel_tool_calls = max_parallel_tool_calls
        self.loop_budget = loop_budget or LoopBudget(
            max_steps=max_steps,
            max_context_tokens=getattr(llm, "context_window", None),
            block_repeated_tool_calls=False,
            strict_final=False,
        )
        self.max_steps = self.loop_budget.max_steps
        self.phase: Phase = IdlePhase(last_turn=0)
        self._system_prompt_logged = False
        self._runtime = _LoopRuntime()

        async def enforce_loop_budget(context, next_fn):
            denial = self._authorize_tool_call(context.name, context.arguments)
            return denial if denial is not None else await next_fn()

        self.registry.on_pre_execute(enforce_loop_budget)

    def _authorize_tool_call(self, name: str, arguments: Any) -> DenyDecision | None:
        runtime, budget = self._runtime, self.loop_budget
        signature = json.dumps([name, arguments], ensure_ascii=False, sort_keys=True, default=str)
        if runtime.terminal:
            return DenyDecision(
                reason="agent-loop budget already reached; return the conclusion now",
                info=ToolErrorInfo(name="LoopBudgetError", code=runtime.terminal_code or "LOOP_TERMINAL"),
            )
        if self.loop_budget.block_repeated_tool_calls and signature in runtime.seen_calls:
            runtime.terminal, runtime.terminal_code = True, "REPEATED_TOOL_CALL"
            return DenyDecision(
                reason="repeated tool call blocked; use the existing observation and return the conclusion",
                info=ToolErrorInfo(name="LoopBudgetError", code="REPEATED_TOOL_CALL"),
            )
        if signature in runtime.seen_calls:
            return None   # a repeat is answered again (the tools' cache makes it free); it does not spend budget
        if budget.max_tool_calls is not None and runtime.tool_calls >= budget.max_tool_calls:
            runtime.terminal, runtime.terminal_code = True, "TOOL_CALL_BUDGET_EXHAUSTED"
            return DenyDecision(
                reason=f"tool-call budget exhausted ({budget.max_tool_calls}); return the conclusion",
                info=ToolErrorInfo(name="LoopBudgetError", code="TOOL_CALL_BUDGET_EXHAUSTED"),
            )
        runtime.seen_calls.add(signature)
        runtime.tool_calls += 1
        return None

    def _record_tool_progress(self, start_index: int) -> None:
        runtime, budget = self._runtime, self.loop_budget
        new_fact = False
        has_retryable_error = False
        has_terminal_error = False
        for event in self.session.events[start_index:]:
            if event.type != "tool/result":
                continue
            if event.message.get("is_error"):
                runtime.tool_errors += 1
                code = (event.error or {}).get("code", "TOOL_ERROR")
                if code in RETRYABLE_TOOL_ERROR_CODES:
                    has_retryable_error = True
                else:
                    has_terminal_error = True
                continue
            content = json.dumps(event.message.get("content"), ensure_ascii=False, sort_keys=True, default=str)
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if digest not in runtime.fact_hashes:
                runtime.fact_hashes.add(digest)
                new_fact = True

        # A retryable failure is itself useful feedback. Reserve one bounded
        # repair round so the model can inspect it and choose another tool or
        # corrected arguments. Terminal errors never receive this exception.
        recovery_granted = (
            has_retryable_error
            and not has_terminal_error
            and runtime.recovery_attempts < budget.max_recovery_attempts
        )
        if recovery_granted:
            runtime.recovery_attempts += 1
            runtime.no_progress_steps = 0
            return

        runtime.no_progress_steps = 0 if new_fact else runtime.no_progress_steps + 1
        if budget.max_tool_errors is not None and runtime.tool_errors >= budget.max_tool_errors:
            runtime.terminal, runtime.terminal_code = True, "TOOL_ERROR_BUDGET_EXHAUSTED"
        if (budget.max_no_progress_steps is not None
                and runtime.no_progress_steps >= budget.max_no_progress_steps):
            runtime.terminal, runtime.terminal_code = True, runtime.terminal_code or "NO_PROGRESS"

    def _prepare_model_context(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        limit = self.loop_budget.max_context_tokens
        if limit is None:
            return messages, tools
        if estimate_tokens([digest_old_results(messages, self._digested), tools]) \
                >= limit * self.loop_budget.compact_at_fraction:
            results = sum(1 for message in messages if message.get("role") == "tool")
            self._digested = max(self._digested, results - KEEP_RECENT_RESULTS)
        messages = digest_old_results(messages, self._digested)
        if estimate_tokens([messages, tools]) < limit * self.loop_budget.compact_at_fraction:
            return messages, tools
        had_tool_history = any(message.get("role") == "tool" for message in messages)
        compacted = compact_tool_history(messages, limit)
        if estimate_tokens([compacted, tools]) > limit:
            if had_tool_history:
                # Tool schemas are removable only at a convergence boundary, after evidence was collected.
                tools = []
        if estimate_tokens([compacted, tools]) > limit:
            raise RuntimeError(f"context budget exhausted ({limit} estimated tokens)")
        return compacted, tools

    def _with_budget_note(self, messages: list[dict[str, Any]], step: int) -> list[dict[str, Any]]:
        """After tool results, tell the model what it has left, so it plans its remaining calls instead of being
        cut off. Model-facing only: the session keeps the results unchanged."""
        budget, runtime = self.loop_budget, self._runtime
        if not messages or messages[-1].get("role") != "tool" or (budget.max_steps is None
                                                                  and budget.max_tool_calls is None):
            return messages
        left = []
        if budget.max_tool_calls is not None:
            left.append(f"{max(budget.max_tool_calls - runtime.tool_calls, 0)} tool calls")
        if budget.max_steps is not None:   # this reply and the next ones before the forced final one
            left.append(f"{max(budget.max_steps - step, 0)} replies that may still call tools")
        last = messages[-1]
        content = last.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        note = {"type": "text", "text": f"[budget left: {', '.join(left)}]"}
        return [*messages[:-1], {**last, "content": [*blocks, note]}]

    @property
    def status(self) -> Literal["idle", "running"]:
        return "running" if isinstance(self.phase, RunningPhase) else "idle"

    def send(self, message: dict[str, Any], target: InboxTarget = "next-turn", wakeup: bool = True) -> None:
        """Enqueue input to the inbox and optionally wake the agent loop."""
        self.inbox.push(message, target=target)
        if wakeup:
            self.wake_driver()

    def followup(self, text_or_msg: str | dict[str, Any]) -> None:
        """Convenience helper to send a user follow-up prompt for the next turn."""
        if isinstance(text_or_msg, str):
            msg = {"role": "user", "content": [{"type": "text", "text": text_or_msg}]}
        else:
            msg = text_or_msg
        self.send(msg, target="next-turn", wakeup=True)

    def steer(self, text_or_msg: str | dict[str, Any]) -> None:
        """Convenience helper to steer input at the next step boundary."""
        if isinstance(text_or_msg, str):
            msg = {"role": "user", "content": [{"type": "text", "text": text_or_msg}]}
        else:
            msg = text_or_msg
        self.send(msg, target="next-step", wakeup=True)

    def cancel(self, reason: str = "cancelled") -> None:
        """Abort the current turn or maintenance phase."""
        if not isinstance(self.phase, IdlePhase):
            self.phase.abort.set()

    def wake_driver(self) -> None:
        """Start or latch execution of the driver loop."""
        if not isinstance(self.phase, IdlePhase):
            self.phase.wake_requested = True
            return

        self.phase = RunningPhase(
            abort=asyncio.Event(),
            turn=self.phase.last_turn,
            step=0,
            wake_requested=False,
        )

    async def kick(self) -> None:
        """Drive turns until no more pending work remains in the inbox."""
        if isinstance(self.phase, IdlePhase):
            self.wake_driver()

        try:
            while await self.turn():
                pass
        finally:
            last_turn = self.phase.turn if isinstance(self.phase, RunningPhase) else self.phase.last_turn
            wake_req = self.phase.wake_requested if not isinstance(self.phase, IdlePhase) else False
            self.phase = IdlePhase(last_turn=last_turn)
            if wake_req and self.inbox.has_pending:
                self.wake_driver()
                await self.kick()

    async def turn(self) -> bool:
        """Execute one complete turn. Returns True if subsequent turns should run."""
        if not isinstance(self.phase, RunningPhase):
            raise RuntimeError("turn() called outside of running phase")

        phase = self.phase
        signal = phase.abort
        if signal.is_set():
            return False

        turn = phase.turn + 1
        phase.turn = turn
        phase.step = 0
        self._runtime = _LoopRuntime()
        self.session.append("turn/start", {"turn": turn})

        turn_ends: TurnEndReason | None = None
        target: InboxTarget = "next-turn"

        try:
            while True:
                if signal.is_set():
                    turn_ends = AbortedReason(reason={"kind": "aborted", "reason": "signal set"})
                    break

                step = phase.step + 1
                prep = await self.pre_step(target, turn, step)
                if prep.kind == "reject":
                    turn_ends = BlockedReason()
                    break

                # If no messages and not initial step or turn already ended, break
                if turn_ends is not None and len(prep.messages) == 0:
                    break
                if phase.step == 0 and len(prep.messages) == 0:
                    turn_ends = CompletedReason()
                    break

                if signal.is_set():
                    turn_ends = AbortedReason(reason={"kind": "aborted", "reason": "signal set"})
                    break

                self.session.append("step/start", {"turn": turn, "step": step})
                phase.step = step
                try:
                    step_end = await self.step(prep, turn, step, signal)
                    if turn_ends is None or turn_ends.kind != "max-tokens":
                        turn_ends = step_end
                finally:
                    self.session.append("step/end", {"turn": turn, "step": step})

                if signal.is_set():
                    turn_ends = AbortedReason(reason={"kind": "aborted", "reason": "signal set"})
                    break

                # If turn has completed and no steering messages in next-step, finish turn
                if turn_ends is not None and not self.inbox.next_step:
                    break

                target = "next-step"

        except Exception as e:
            turn_ends = ErrorReason(error={"message": str(e), "code": type(e).__name__})
            raise
        finally:
            reason = turn_ends or CompletedReason()
            self.session.append("turn/end", {"turn": turn, "reason": reason.model_dump()})

        # Return True if inbox has pending messages for another turn
        return self.inbox.has_pending

    async def pre_step(self, target: InboxTarget, turn: int, step: int) -> PreparedStep:
        """Prepare context, system prompt, and inbox messages for a step."""
        claimed = self.inbox.claim(target)
        return PreparedStep(kind="enter", messages=claimed)

    async def step(
        self,
        prep: PreparedStep,
        turn: int,
        step: int,
        signal: asyncio.Event,
    ) -> TurnEndReason | None:
        """Execute a single step: call model, record assistant message, execute tools."""
        if not self.llm:
            raise RuntimeError("No LLM adapter configured for ReactLoopAgent")

        # First step of turn: render and append system prompt if needed
        if step == 1 and not self._system_prompt_logged:
            rendered_prompt = self.system_prompt.render()
            if rendered_prompt.strip():
                self.session.append(
                    "system/message",
                    {
                        "turn": turn,
                        "step": step,
                        "message": {
                            "role": "system",
                            "content": rendered_prompt,
                        },
                    },
                    surface_op="append",
                )
            self._system_prompt_logged = True

        # Append claimed user messages to surface
        for msg in prep.messages:
            self.session.append(
                "user/message",
                {"message": msg},
                surface_op="append",
            )

        last_step = self.max_steps is not None and step >= self.max_steps
        forced_final = last_step or self._runtime.terminal
        if forced_final:
            final_note = (
                MAX_TOKENS_RECOVERY_NOTE
                if self._runtime.terminal_code == "MAX_TOKENS_RECOVERY"
                else STEP_LIMIT_NOTE if last_step else LOOP_LIMIT_NOTE
            )
            self.session.append("user/message", {"message": {"role": "user", "content": [
                {"type": "text", "text": final_note}]}}, surface_op="append")
        messages = extract_surface_messages(self.session)
        tools = [] if forced_final else [s.__dict__ for s in self.registry.get_available_tools()]
        messages, tools = self._prepare_model_context(messages, tools)
        if tools:
            messages = self._with_budget_note(messages, step)

        response = await self.llm(messages, tools, signal)

        # Commit assistant message to session log
        self.session.append(
            "assistant/message",
            {
                "turn": turn,
                "step": step,
                "message": response.message,
                "usage": response.usage,
                "stream": [],
                "interrupted": response.finish_reason == "interrupted",
            },
            surface_op="append",
        )

        if response.finish_reason == "interrupted":
            # Partial text is kept above; turn() sees the set signal and ends 'aborted'.
            return None
        if response.finish_reason in ("max_tokens", "max-tokens"):
            can_recover = (
                self.max_steps is not None
                and step < self.max_steps
                and self._runtime.recovery_attempts < self.loop_budget.max_recovery_attempts
            )
            if can_recover:
                self._runtime.recovery_attempts += 1
                self._runtime.terminal = True
                self._runtime.terminal_code = "MAX_TOKENS_RECOVERY"
                self.inbox.push(
                    {"role": "user", "content": [{"type": "text", "text": MAX_TOKENS_RECOVERY_NOTE}]},
                    target="next-step",
                )
                return None
            return MaxTokensReason()

        # Extract tool calls if present
        raw_blocks = response.message.get("content", [])
        tool_call_blocks: list[ToolCallBlock] = []
        for b in raw_blocks:
            if isinstance(b, dict) and b.get("type") == "tool-call":
                tool_call_blocks.append(
                    ToolCallBlock(
                        id=str(b.get("id", "")),
                        name=str(b.get("name", "")),
                        arguments=str(b.get("arguments", "{}")),
                    )
                )

        if tool_call_blocks and forced_final and self.loop_budget.strict_final:
            raise RuntimeError("agent-loop budget reached but the model did not return a conclusion")
        if not tool_call_blocks or forced_final:   # a tool call on the compatibility final step is not run
            if self.check_final is not None and self._runtime.final_checks < self.max_final_checks:
                text = "\n".join(block.get("text", "") for block in raw_blocks
                                 if isinstance(block, dict) and block.get("type") == "text")
                if problems := self.check_final(text):
                    self._runtime.final_checks += 1
                    self.session.append("pipeline/step", {"stage": "final/check",
                                                          "data": {"turn": turn, "problems": problems}})
                    self.inbox.push({"role": "user", "content": [{"type": "text", "text": FINAL_CHECK_NOTE.format(
                        problems="\n".join(f"- {p}" for p in problems))}]}, target="next-step")
                    return None
            return CompletedReason()

        event_start = len(self.session)
        concluded = await execute_tool_calls(
            session=self.session,
            turn=turn,
            step=step,
            tool_calls=tool_call_blocks,
            signal=signal,
            accept_context=lambda ctx: self.inbox.push(ctx, target="next-step"),
            registry=self.registry,
            max_parallel_tool_calls=self.max_parallel_tool_calls,
        )
        self._record_tool_progress(event_start)

        return CompletedReason() if concluded else None
