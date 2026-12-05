
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Awaitable, Callable, TypeVar

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dsh_py.llm.base import LlmRequest  # noqa: E402
from dsh_py.llm.deepseek_adapter import DeepSeekAdapter  # noqa: E402
from dsh_py.orchestration.lead import LEAD_MEASURE_TOOLS  # noqa: E402
from dsh_py.orchestration.planned import RunConfig  # noqa: E402
from dsh_py.wearable.tools import SURVEY_TOOLS  # noqa: E402
from dsh_py.runner import provider_by_name, run_task  # noqa: E402
import dsh_py.llm.providers as providers_module  # noqa: E402

HERE = Path(__file__).parent
RESULTS = ROOT / "results" / "wearableqa"   # every run file (and its _report.txt, _traces/) lives here
WORK = RESULTS / "work"
# id, data (JSON), question (with options), answer, labels; see scripts/split_wearableqa.py
DATA = Path(os.environ.get("WEARABLEQA_PARQUET", str(ROOT / "data" / "wearableqa_split.parquet")))
RAW = ROOT / "data" / "wearableqa_test.parquet"   # the original one-prompt rows, for the direct-LLM baseline
# Qwen's guidance for thinking mode (T=0.6; greedy decoding makes the reasoning loop)
DEFAULT_TEMPERATURE = "0.6"
CONTEXT_TOKENS = int(os.environ.get("E2E_CONTEXT_TOKENS", "32768"))   # the server's context window
OUTPUT_TOKENS = 3072          # room left for the direct mode's chain of thought + answer
PAPER = {   # WearableQA paper, CoT accuracy (%) on the full set: reference points for the report
    "Llama-3.1-8B": 23.8, "Gemma-3-12B": 24.6, "Gemma-4-26B-A4B": 42.5, "GPT-4o": 34.7,
    "GPT-5.4": 51.2, "GPT-5.4 + Python tool": 71.3, "Gemini 3.1 Pro": 72.9}
DIRECT_SUFFIX = ("\n\nThink step by step about the data, but keep the reasoning brief (about 300 words at most; do "
                 "not go through the data day by day), then end your reply with a final line of the form "
                 "\"Answer: X\" where X is the letter of the single best option.")
# when the reasoning runs out of tokens before the answer line, the answer is asked for on its own
EXTRACT = "Based on your reasoning above, reply with only the final line: Answer: <letter>"


def load_env(path: Path = ROOT / ".env") -> None:
    """Load unset values from the project .env without depending on a legacy script."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


# ---------------------------------------------------------------- answer parsing (paper)
def parse_letter(text: str, options: str = "ABCDEFGHIJ") -> str | None:
    found = re.findall(r"answer\s*:\s*\**\s*\(?([A-J])\b", text, re.I)
    if found and found[-1].upper() in options:
        return found[-1].upper()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if lines and (m := re.fullmatch(r"\(?\**([A-J])\**\)?\.?", lines[-1])) and m.group(1) in options:
        return m.group(1)
    if (m := re.match(r"\s*\(?([A-J])[).:\s]", text)) and m.group(1) in options:
        return m.group(1)
    return None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ---------------------------------------------------------------- sample
def load_sample(per_category: int) -> list[dict]:
    import pyarrow.parquet as pq
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in pq.read_table(DATA).to_pylist():
        by_cat[r["category"]].append(r)
    for cat, rs in by_cat.items():
        random.Random(f"{cat}-0").shuffle(rs)
    cats = sorted(by_cat)
    return [by_cat[c][i]
            for i in range(per_category) for c in cats if i < len(by_cat[c])]


_RAW_PROMPTS: dict[str, str] = {}


def raw_prompt(row: dict) -> str:
    """The original single-prompt text of a row (data inside the prompt), for the direct-LLM baseline."""
    if "data" not in row:
        return row["question"]
    if not _RAW_PROMPTS:
        import pyarrow.parquet as pq
        _RAW_PROMPTS.update((r["id"], r["question"]) for r in pq.read_table(RAW, columns=["id", "question"]).to_pylist())
    return _RAW_PROMPTS[row["id"]]


# ---------------------------------------------------------------- the two modes
class InfraError(RuntimeError):
    """The model server is unreachable: do not record, retry on the next run."""


def is_provider_exhaustion(message: str | None) -> bool:
    """Return true when no upstream model can currently serve the request.

    A provider can keep returning HTTP 200 from ``/models`` while its quota
    is exhausted. Those failures are infrastructure outages, not benchmark
    answers, and therefore must never be scored wrong.
    """
    text = (message or "").lower()
    return any(marker in text for marker in (
        "http 402", "http 429", "http 503",
        "insufficient_credits", "insufficient balance",
        "exceeded your quota", "quota exhausted", "unavailable (reset after",
    ))


MAX_INFRA_IN_A_ROW = int(os.environ.get("E2E_MAX_INFRA_ERRORS", "10"))   # consecutive outages that end the run
INFRA_BACKOFF_SECONDS = float(os.environ.get("E2E_INFRA_BACKOFF", "30"))


def infra_action(message: str, in_a_row: int) -> str:
    """'stop' when no key can serve any more or outages keep coming; else 'skip' the question (it is not
    recorded, so the next run retries it) and carry on with the others."""
    if "keys are spent" in message or in_a_row >= MAX_INFRA_IN_A_ROW:
        return "stop"
    return "skip"


async def server_up(provider) -> bool:
    # a key whose quota is spent answers /models with 401: check with one that can still serve
    key = next((k for k in provider.api_keys if k not in providers_module._SPENT_KEYS), provider.api_key)
    try:
        # /models can be slow on a busy provider even while chat completions are healthy.
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(provider.base_url + "/models", headers={"Authorization": f"Bearer {key}"})
            return r.status_code == 200
    except httpx.HTTPError:
        return False


SURVEY = SURVEY_TOOLS
PROTOCOLS = {   # name -> (delegation, force_plan, verification, lead tools; None = the default lead tools)
    "full": (True, False, True, None),         # the lead delegates when it judges it needs to; final review
    "single": (False, False, True, LEAD_MEASURE_TOOLS),  # the lead alone, measuring itself (single-agent ablation)
    "force_plan": (True, True, True, None),    # the lead must delegate before answering (always-plan)
    "no_verify": (True, False, False, None),   # as full, without the final review
    # survey-tool lead: four survey tools only; specialists keep their own tools
    "plan_only": (True, True, True, ()),                          # no own tools: must delegate the measuring
    "survey": (False, False, True, SURVEY),                       # survey alone, then answer
    "survey_full": (True, False, True, SURVEY),                   # survey, delegates when it judges it needs to
    "survey_python": (False, False, True, (*SURVEY, "run_python")),
    "survey_plan": (True, True, True, SURVEY),                    # survey, then must delegate
    **{f"survey_no_{t.removeprefix('survey_')}": (False, False, True, tuple(x for x in SURVEY if x != t))
       for t in SURVEY},                                          # leave one survey tool out
}


def ablation_config(name: str, *, max_parallel: int = 1) -> RunConfig:
    """Build one frozen loop protocol; the specialists' tools stay identical."""
    try:
        delegation, force_plan, verification, lead_tools = PROTOCOLS[name]
    except KeyError as error:
        raise ValueError(f"unknown protocol {name!r}; choose one of {', '.join(PROTOCOLS)}") from error
    return RunConfig(max_parallel=max_parallel, output_policy=False, delegation_enabled=delegation,
                     force_plan=force_plan, verification_enabled=verification, lead_tools=lead_tools)


def backend_trace(session) -> tuple[list[dict], dict | None]:
    """Return all provider attempts and the backend that actually succeeded."""
    attempts = [
        {
            "role": event.role,
            "provider": event.provider,
            "model": event.model,
            "outcome": event.outcome,
            "reason": event.reason,
            "elapsed_ms": event.elapsed_ms,
        }
        for event in session.events
        if event.type == "llm/attempt"
    ]
    successes = [event for event in attempts if event["outcome"] == "success"]
    actual = ({"provider": successes[-1]["provider"], "model": successes[-1]["model"]}
              if successes else None)
    return attempts, actual


def write_trace(traces_dir: Path, row: dict, state, pipeline: list[dict]) -> Path:
    """One question's full record for later analysis: every agent's tool calls, results, replies and why it
    stopped, the pipeline steps, the choice and the truth. Kept beside the results, out of the results file."""
    traces_dir.mkdir(parents=True, exist_ok=True)
    path = traces_dir / f"{row['id']}.json"
    path.write_text(json.dumps({
        "id": row["id"], "choice": state.choice, "truth": row.get("answer"), "pipeline": pipeline,
        "mode": getattr(state, "mode", ""), "mode_reason": getattr(state, "mode_reason", ""),
        "assumptions": getattr(state, "assumptions", "none"),
        "plan": getattr(getattr(state, "plan", None), "nodes", []),
        "nodes": [{"id": n.id, "agent": n.agent, "question": n.question, "conclusion": n.conclusion,
                   "trace": n.trace} for n in state.nodes.values()],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


async def run_harness(row: dict, provider, offline: bool, workspace: Path = WORK,
                      inner_parallel: int = 1, protocol: str = "full", traces_dir: Path | None = None,
                      routing: str = "lead") -> dict:
    t = time.time()
    # The lead plans every request; saved router results are historical data only.
    config = ablation_config(protocol, max_parallel=inner_parallel)
    res = await run_task(row["question"], data=row.get("data"), provider=provider, workspace=str(workspace),
                         config=config)
    s = res.state
    if traces_dir is not None:
        write_trace(traces_dir, row, s, [{"stage": e.stage, **e.data} for e in res.session.events
                                         if e.type == "pipeline/step"])
    attempts, actual_backend = backend_trace(res.session)
    failure_details = [s.failure or ""]
    failure_details.extend(problem for node in s.nodes.values() for problem in node.problems)
    exhausted = next((detail for detail in failure_details if is_provider_exhaustion(detail)), None)
    if exhausted:
        raise InfraError(exhausted)
    if s.failure and (any(e in s.failure for e in TRANSPORT_ERRORS) or not await server_up(provider)):
        raise InfraError(s.failure)   # a server-side failure says nothing about the harness: rerun later
    d = s.input.decision
    return {"tier": None,
            "router": "lead",
            "routing": routing, "mode": s.mode, "mode_reason": s.mode_reason,
            "assumptions": s.assumptions, "n_tasks": len(s.plan.nodes),
            "choice": parse_letter(s.answer) if s.answer else None, "harness_choice": s.choice,
            # the writer's pick when the output judge withheld the answer (scored separately, never as correct)
            "withheld_choice": parse_letter(s.withheld) if s.withheld else None,
            "warnings": s.warnings or None,
            "seconds": round(time.time() - t, 1), "llm_calls": s.budget.llm_calls,
            "usage": s.budget.usage,
            "backend_attempts": attempts,
            "actual_backend": actual_backend,
            "protocol": {
                "name": protocol,
                "delegation": config.delegation_enabled,
                "force_plan": config.force_plan,
                "verification": config.verification_enabled,
                "lead_tools": None if config.lead_tools is None else list(config.lead_tools),
            },
            "verifications": s.verifications or None,
            "tools": [t for n in s.nodes.values() for t in n.tools],
            "plan": [(n["id"], n["agent"]) for n in s.plan.nodes] if s.plan.nodes else None,
            "nodes": [{"id": n.id, "agent": n.agent, "question": n.question[:300], "status": n.status,
                       "attempts": n.attempts, "conclusion": n.conclusion[:600], "tools": n.tools,
                       "problems": n.problems[:3], "missing": n.missing[:3]}
                      for n in s.nodes.values()] or None,
            "pipeline": [{"stage": e.stage, **{k: str(v)[:300] for k, v in e.data.items()}}
                         for e in res.session.events if e.type == "pipeline/step"][:40] or None,
            "failure": s.failure, "answer": s.answer[-3000:]}


async def fit_prompt(question: str, provider) -> tuple[str, int, int]:
    """Drop the oldest daily rows until the prompt fits the context. -> (prompt, days kept, days total).
    Token counts come from the server's /tokenize (llama.cpp); without it, ~1.3 characters per token."""
    lines = question.splitlines()
    day = [i for i, l in enumerate(lines) if re.match(r"\s+\d{4}-\d{2}-\d{2}: ", l)]
    budget = (getattr(provider, "context_window", None) or CONTEXT_TOKENS) - OUTPUT_TOKENS - 300   # per-slot window
    async with httpx.AsyncClient(timeout=60) as c:
        async def count(text: str) -> int:
            try:
                r = await c.post(provider.base_url.removesuffix("/v1") + "/tokenize", json={"content": text},
                                 headers={"Authorization": f"Bearer {provider.api_key}"})
                r.raise_for_status()
                return len(r.json()["tokens"])
            except (httpx.HTTPError, KeyError, ValueError):
                return int(len(text) / 1.3)   # ponytail: rough estimate when the server has no /tokenize
        drop, prompt = 0, question + DIRECT_SUFFIX
        others = "\n".join(l for i, l in enumerate(lines) if i not in set(day))
        for _ in range(4):   # proportional trims converge in 1-2 rounds
            n = await count(prompt)
            if n <= budget or not day:
                break
            per_day = max(1.0, (n - await count(others)) / len(day))
            drop = min(len(day), drop + math.ceil((n - budget) / per_day) + 3)
            gone = set(day[:drop])
            kept = [l for i, l in enumerate(lines) if i not in gone]
            note = f"  (the oldest {drop} days are omitted to fit the model's context)"
            kept.insert(kept.index(lines[day[drop]]) if drop < len(day) else len(kept), note)
            prompt = "\n".join(kept) + DIRECT_SUFFIX
    return prompt, len(day) - drop, len(day)


async def run_direct(row: dict, provider) -> dict:
    t = time.time()
    try:
        prompt, kept, total = await fit_prompt(raw_prompt(row), provider)
        adapter = DeepSeekAdapter(api_key=provider.api_key, base_url=provider.base_url, timeout=provider.timeout,
                                   extra_body=provider.extra_body)
        resp = await adapter.complete(LlmRequest(model=provider.models["medium"], temperature=0, max_tokens=OUTPUT_TOKENS,
                                                 messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                                                 tools=[], signal=asyncio.Event()))
    except Exception as e:  # noqa: BLE001
        if not await server_up(provider):
            raise InfraError(str(e)) from e
        return {"choice": None, "failure": f"{type(e).__name__}: {e}"[:500], "seconds": round(time.time() - t, 1)}
    def text_of(r) -> str:
        return "".join(b.get("text", "") for b in r.message.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
    text, extracted = text_of(resp), False
    if parse_letter(text) is None and text.strip():
        # The reasoning hit the token cap before its answer line: ask for the answer alone (the server reuses
        # its cache of the long prompt, so this costs seconds). Kept as `extracted` so it can be reported.
        try:
            resp2 = await adapter.complete(LlmRequest(
                model=provider.models["medium"], temperature=0, max_tokens=10, tools=[], signal=asyncio.Event(),
                messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]},
                          {"role": "assistant", "content": [{"type": "text", "text": text}]},
                          {"role": "user", "content": [{"type": "text", "text": EXTRACT}]}]))
            text, extracted = text + "\n" + text_of(resp2), True
        except Exception:  # noqa: BLE001 - keep the unanswered reply
            pass
    return {"choice": parse_letter(text), "extracted": extracted, "days_kept": kept, "days_total": total,
            "seconds": round(time.time() - t, 1), "failure": None, "answer": text[-3000:]}


# ---------------------------------------------------------------- report
def report(results: list[dict], modes: list[str], model: str) -> str:
    out = [f"model: {model}", ""]
    for mode in modes:
        rs = [r for r in results if r["mode"] == mode]
        if not rs:
            continue
        n, k = len(rs), sum(r["correct"] for r in rs)
        lo, hi = wilson(k, n)
        out += [f"=== {mode} ===", f"accuracy {k}/{n} = {k / n:.1%}  (95% CI {lo:.1%}-{hi:.1%})   chance 10%",
                f"unparsed {sum(r['choice'] is None for r in rs)}   failures {sum(bool(r.get('failure')) for r in rs)}"
                f"   mean {sum(r['seconds'] for r in rs) / n:.0f}s/question"]
        if mode == "harness":
            held = [r for r in rs if r.get("withheld_choice")]
            if held:
                out.append(f"withheld by the output judge: {len(held)}, of which the writer's pick was right "
                           f"{sum(r['withheld_choice'] == r['truth'] for r in held)}")
        for key in ("reasoning_group", "signal", "agent_mode", "tier", "category"):
            if key == "tier" and mode != "harness":
                continue
            if key == "agent_mode" and mode != "harness":
                continue
            groups: dict[str, list[dict]] = defaultdict(list)
            for r in rs:
                groups[str(r.get(key))].append(r)
            out.append(f"by {key}:")
            for g, items in sorted(groups.items()):
                gk = sum(x["correct"] for x in items)
                glo, ghi = wilson(gk, len(items))
                extra = ""
                if key in {"tier", "agent_mode"}:
                    mean_seconds = sum(x["seconds"] for x in items) / len(items)
                    mean_tokens = sum((x.get("usage") or {}).get("total_tokens", 0) for x in items) / len(items)
                    extra = f"  {mean_seconds:.0f}s/q  {mean_tokens:.0f} tokens/q"
                out.append(f"  {g:26}{gk:>4}/{len(items):<4}{gk / len(items):>6.0%}  [{glo:.0%}-{ghi:.0%}]{extra}")
        if mode == "direct":
            kept = sorted(r["days_kept"] for r in rs if r.get("days_kept") is not None)
            total = sorted(r["days_total"] for r in rs if r.get("days_total"))
            if kept:
                out.append(f"days of data kept to fit the context: median {kept[len(kept) // 2]} "
                           f"(of ~{total[len(total) // 2]})")
        out.append("")
    paired = defaultdict(dict)
    for r in results:
        paired[r["id"]][r["mode"]] = r["correct"]
    if len(modes) == 2:
        a, b = modes
        both = [v for v in paired.values() if a in v and b in v]
        if both:
            out.append(f"paired ({len(both)} questions run in both modes): {a} {sum(v[a] for v in both)}, "
                       f"{b} {sum(v[b] for v in both)}; only {a} right {sum(v[a] and not v[b] for v in both)}, "
                       f"only {b} right {sum(v[b] and not v[a] for v in both)}")
    out.append("paper reference (CoT, full set): " + ", ".join(f"{m} {v}%" for m, v in PAPER.items()))
    return "\n".join(out)


def save(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


TRANSPORT_ERRORS = ("ConnectError", "ConnectTimeout", "getaddrinfo", "RemoteProtocolError", "ReadError",
                    "stream ended", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "internal error", "idle timeout")


def pending_jobs(sample: list[dict], modes: list[str], done: dict[tuple[str, str], dict],
                 rerun_failed: bool = False, provider: str | None = None,
                 model: str | None = None, routing: str | None = None) -> list[tuple[dict, str]]:
    """Return unfinished jobs. A saved (question, mode) pair is the resume checkpoint, unless it says nothing
    about the model: it ran on another backend, or the connection dropped before an answer."""
    def invalid(rec: dict, eval_mode: str) -> bool:
        return ((provider is not None and rec.get("actual_provider", provider) != provider)
                or (routing is not None and eval_mode == "harness" and rec.get("routing", "legacy") != routing)
                or (model is not None and rec.get("actual_model", model) != model)
                or (rec.get("choice") is None and any(e in (rec.get("failure") or "") for e in TRANSPORT_ERRORS))
                or (rerun_failed and rec.get("choice") is None))
    return [
        (row, mode)
        for row in sample
        for mode in modes
        if (row["id"], mode) not in done or invalid(done[(row["id"], mode)], mode)
    ]


def format_progress(run_name: str, index: int, total: int, item_seconds: float,
                    total_seconds: float) -> str:
    """Stable prefix for terminal/log monitoring, including a simple rolling ETA."""
    remaining = max(0, total - index)
    eta = (total_seconds / index * remaining) if index else 0.0
    return (f"[{run_name}] [{index}/{total}] item={item_seconds:.1f}s "
            f"total={total_seconds:.1f}s ETA={eta:.1f}s")


def validate_parallelism(workers: int, inner_parallel: int) -> tuple[int, int]:
    """Keep a normal machine and a subscription proxy inside conservative bounds."""
    if not 1 <= workers <= 5:
        raise ValueError("workers must be between 1 and 5")
    if not 1 <= inner_parallel <= 2:
        raise ValueError("inner-parallel must be between 1 and 2")
    return workers, inner_parallel


def temperature_setting(value: str) -> float | None:
    """Parse the benchmark temperature; 'default' omits the API field."""
    return None if value.strip().lower() in {"default", "none", ""} else float(value)


def question_workspace(root: Path, question_id: str, mode: str) -> Path:
    """Isolate files produced by concurrent questions (node ids often repeat)."""
    raw = f"{question_id}-{mode}"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")[:100] or "question"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    return root / f"{safe}-{digest}"


T = TypeVar("T")
R = TypeVar("R")


async def run_with_workers(items: list[T], worker_count: int,
                           handler: Callable[[T], Awaitable[R]],
                           on_result: Callable[[int, T, R], Awaitable[None]]) -> None:
    """Bounded queue: at most ``worker_count`` questions execute concurrently."""
    queue: asyncio.Queue[T] = asyncio.Queue()
    for item in items:
        queue.put_nowait(item)

    async def worker(worker_id: int) -> None:
        while True:
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                result = await handler(item)
                await on_result(worker_id, item, result)
            finally:
                queue.task_done()

    tasks = [asyncio.create_task(worker(i + 1), name=f"benchmark-worker-{i + 1}")
             for i in range(min(worker_count, len(items)))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="run only the first N sampled questions (0 = all)")
    ap.add_argument("--modes", default="harness,direct")
    ap.add_argument("--results", default="results.jsonl", help="results file name inside results/wearableqa")
    ap.add_argument("--run-name", help="name printed on every progress line (default: results file stem)")
    ap.add_argument("--workers", type=int, default=4,
                    help="questions processed concurrently on a normal machine (1-5; default: 4)")
    ap.add_argument("--inner-parallel", type=int, default=1,
                    help="parallel subagent LLM calls inside each question (1-2; default: 1)")
    ap.add_argument("--ids", help="comma-separated question ids: run only these (e.g. to re-test failures)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--rerun-failed", action="store_true",
                    help="run again every (question, mode) whose saved result has no answer; the new result replaces it")
    ap.add_argument("--offline", action="store_true", help="no effect (kept for old commands; literature search was removed)")
    ap.set_defaults(routing="lead")
    ap.add_argument("--protocol", choices=tuple(PROTOCOLS), default="full",
                    help="loop ablation; use a separate --results file for each protocol")
    args = ap.parse_args()
    try:
        validate_parallelism(args.workers, args.inner_parallel)
    except ValueError as exc:
        ap.error(str(exc))
    load_env()
    sys.stdout.reconfigure(encoding="utf-8")
    results_path = RESULTS / args.results
    results_path.parent.mkdir(parents=True, exist_ok=True)   # a run directory, e.g. runs/<timestamp>/legacy.jsonl
    report_path = results_path.with_name(results_path.stem + "_report.txt")
    modes = args.modes.split(",")
    sample = load_sample(args.per_category)
    if args.ids:
        wanted = set(args.ids.split(","))
        sample = [r for r in load_sample(10_000) if r["id"] in wanted]
    if args.limit:
        sample = sample[:args.limit]   # the sample interleaves categories, so a prefix stays balanced
    done: dict[tuple[str, str], dict] = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:   # a line cut by a power-off
                continue
            done[(r["id"], r["mode"])] = r
    provider = replace(provider_by_name(os.environ.get("E2E_PROVIDER", "local")),
                       temperature=temperature_setting(os.environ.get("E2E_TEMPERATURE", DEFAULT_TEMPERATURE)))
    todo = pending_jobs(sample, modes, done, args.rerun_failed, provider.name,
                        os.environ.get("E2E_REQUIRE_MODEL"), routing=args.routing)
    run_name = args.run_name or Path(args.results).stem
    print(f"[{run_name}] {len(sample)} questions x {len(modes)} modes, "
          f"{len(sample) * len(modes) - len(todo)} done, "
          f"{len(todo)} to run -> {results_path.name}", flush=True)

    # harness: Qwen's recommended non-thinking temperature (greedy decoding made a 9B model loop);
    # direct keeps the paper's temperature 0 (set per call in run_direct)
    # E2E_TEMPERATURE: lower it for ablations on a strong model to cut run-to-run noise
    model = provider.models["medium"]
    run_started = time.time()
    if not args.report_only and todo:
        if not await server_up(provider):
            sys.exit(f"model server is not reachable at {provider.base_url} - start it first")
        WORK.mkdir(parents=True, exist_ok=True)
        infra_in_a_row = 0
        traces_dir = results_path.with_name(results_path.stem + "_traces")

        async def handle(job: tuple[dict, str]) -> tuple[dict, str, dict]:
            row, mode = job
            try:
                workspace = question_workspace(WORK, row["id"], mode)
                res = await (run_harness(row, provider, args.offline, workspace, args.inner_parallel, args.protocol,
                                         traces_dir, args.routing)
                             if mode == "harness"
                             else run_direct(row, provider))
            except InfraError as e:
                nonlocal infra_in_a_row
                infra_in_a_row += 1
                if infra_action(str(e), infra_in_a_row) == "stop":
                    raise InfraError(f"server went away ({e}); rerun to resume") from e
                print(f"[{run_name}] {row['id']}: infrastructure error, skipped for the next run "
                      f"({infra_in_a_row} in a row): {str(e)[:160]}", flush=True)
                await asyncio.sleep(INFRA_BACKOFF_SECONDS * infra_in_a_row)
                return None
            except Exception as e:  # noqa: BLE001 - a crash in the harness is a wrong answer, kept for analysis
                res = {"choice": None, "failure": f"crash: {type(e).__name__}: {e}"[:500], "seconds": 0}
            infra_in_a_row = 0
            selected_role = res.get("tier") if mode == "harness" else "medium"
            selected_model = provider.models.get(selected_role, model)
            actual = res.get("actual_backend") or {}
            rec = {"id": row["id"], "model": selected_model,
                   "actual_model": actual.get("model", selected_model),
                   "actual_provider": actual.get("provider", provider.name),
                   "model_route": provider.models if mode == "harness" else None,
                   "thinking": "off" if provider.extra_body.get("chat_template_kwargs") else "on",
                   "category": row["category"],
                   "reasoning_group": row["reasoning_group"], "signal": row["signal"], "grounding": row["grounding"],
                   "truth": row["answer"], **res, "mode": mode,
                   "agent_mode": res.get("mode") if mode == "harness" else None,
                   "correct": res.get("choice") == row["answer"]}
            return row, mode, rec

        completed = 0

        async def record(worker_id: int, job: tuple[dict, str], result: tuple[dict, str, dict] | None) -> None:
            nonlocal completed
            if result is None:   # skipped after an infrastructure error: not saved, so the next run retries it
                return
            row, mode, rec = result
            rec["worker"] = worker_id
            save(results_path, rec)
            done[(row["id"], mode)] = rec
            completed += 1
            progress = format_progress(run_name, completed, len(todo), rec["seconds"], time.time() - run_started)
            print(f"{progress} worker={worker_id} {mode:7} {row['category']:24} {rec.get('tier') or '':6} "
                  f"choice={rec['choice']} truth={row['answer']} {'OK' if rec['correct'] else 'wrong'} "
                  + (f" | {rec['failure'][:120]}" if rec.get("failure") else ""), flush=True)

        try:
            await run_with_workers(todo, args.workers, handle, record)
        except InfraError as exc:
            sys.exit(str(exc))

    ids = {r["id"] for r in sample}
    text = report([r for r in done.values() if r["id"] in ids and
                   (r.get("mode") != "harness" or r.get("routing", "legacy") == args.routing)], modes, model)
    report_path.write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    asyncio.run(main())
