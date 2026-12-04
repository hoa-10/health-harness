"""Codex SDK and Antigravity SDK on Vague-QA, on the same Qwen server as the harness.

    BENCHMARK_SDKS=codex_sdk,antigravity_sdk VAGUE_LIMIT=0 SDK_WORKERS=4 python baselines/sdk/run_sdk_vague.py
    (server from QWEN_BASE_URL / LOCAL_LLM_BASE_URL, model QWEN_MODEL / LOCAL_LLM_MODEL; pip install openai-codex
    google-antigravity mcp pyarrow)

Each SDK gets the input the harness gets (baselines/common/vague_rows.py: today's date, question, options, the
METRIC / DATE_RANGE / Answer lines) and four neutral read-only tools over the user's daily records up to today:
inspect_data and the harness's own date-range calculations query_metric, compare_ranges and trend_range
(dsh_py.wearable.analysis). Codex reaches them through an MCP server (this script with --mcp-server), Antigravity as
Python functions. Everything else (Codex config, isolation, timeouts) is baselines/sdk/run_sdk_agents.py's.
Results: results/vague_qa/<sdk>_vague.jsonl in run_vague_qa's format (tool calls logged), scored by score.py.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import os
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import baselines.sdk.run_sdk_agents as S  # noqa: E402
from dsh_py.wearable import METRICS, analysis as an, resolve_metric  # noqa: E402
from dsh_py.wearable.data import parse_wearable_input  # noqa: E402
from baselines.common.vague_rows import items, load_daily, question, record, task_text  # noqa: E402

OUT_DIR = ROOT / "results" / "vague_qa"
MAX_CALLS = int(os.environ.get("SDK_MAX_TOOL_CALLS", "6"))
TOOLS = ["inspect_data", "query_metric", "compare_ranges", "trend_range"]
S.SYSTEM_PROMPT = f"""You are a careful wearable-data analyst answering multiple-choice questions about one user's
daily records. Use the supplied read-only calculation tools; do not estimate arithmetic from memory.
Base the answer only on the records and tool results. Use at most {MAX_CALLS} tool calls and never repeat a call
with the same arguments. Then choose exactly one option and end your reply with the METRIC, DATE_RANGE and
Answer lines the question asks for. Never use the shell, web, files, or outside facts."""
_context_file: contextvars.ContextVar[str] = contextvars.ContextVar("context_file")   # per item, per task
_codex_config = S.build_codex_config


def codex_config(base_url: str) -> dict:
    """run_sdk_agents' Codex config with this script's MCP server and tools for the current item."""
    config = _codex_config(base_url)
    config["mcp_servers"]["wearable"].update(args=[str(Path(__file__).resolve()), "--mcp-server"],
                                             env={"WEARABLE_CONTEXT_FILE": _context_file.get()},
                                             enabled_tools=TOOLS)
    return config


S.build_codex_config = codex_config


class VagueToolbox:
    """inspect_data + the harness's date-range calculations over one user's records up to today."""

    def __init__(self, text: str):
        self.b = parse_wearable_input(text)
        self.calls: list[dict] = []
        self.seen: set[str] = set()

    def _run(self, name: str, args: dict, action) -> dict:
        key = json.dumps([name, args], sort_keys=True, default=str)
        if key in self.seen:
            return S._failure(ValueError("repeated tool call blocked; use the earlier result"))
        if len(self.calls) >= MAX_CALLS:
            return S._failure(ValueError(f"tool-call limit reached ({MAX_CALLS}); give the final answer now"))
        self.seen.add(key)
        self.calls.append({"name": name, "args": args, "agent": "sdk"})
        try:
            return S._success(f"{name} result.", action())
        except Exception as exc:  # tool errors stay visible to the agent
            return S._failure(exc)

    def callables(self) -> list:
        b, run = self.b, self._run

        def inspect_data() -> dict:
            """The metrics recorded for this user, with record counts and first and last dates."""
            return run("inspect_data", {}, lambda: {
                "last_record": str(b.end), "metrics": {m: {"display": METRICS[m].display, "unit": METRICS[m].unit,
                                                           "records": len(s), "first": str(min(s)), "last": str(max(s))}
                                                       for m, s in b.values.items() if s}})

        def query_metric(metric: str, start_date: str, end_date: str, operation: str = "summary",
                         comparator: str = "", threshold: float | None = None, group_by: str = "none") -> dict:
            """One metric over an inclusive date range (YYYY-MM-DD). operation: values (daily values, up to 92
            days), summary (n, mean, median, min and max days), mean, median, sum, min, max (with date), or count
            (days meeting comparator <, <=, >, >= and threshold). group_by: none, week or month."""
            args = {"metric": metric, "start_date": start_date, "end_date": end_date, "operation": operation,
                    "comparator": comparator, "threshold": threshold, "group_by": group_by}
            return run("query_metric", args, lambda: an.query_metric(
                b, resolve_metric(metric), date.fromisoformat(start_date), date.fromisoformat(end_date),
                operation, comparator, threshold, group_by))

        def compare_ranges(metric: str, start_date: str, end_date: str, base_start_date: str,
                           base_end_date: str) -> dict:
            """A metric's level in one inclusive date range against another: mean and median of each and the
            change."""
            args = {"metric": metric, "start_date": start_date, "end_date": end_date,
                    "base_start_date": base_start_date, "base_end_date": base_end_date}
            d = date.fromisoformat
            return run("compare_ranges", args, lambda: an.compare_ranges(
                b, resolve_metric(metric), (d(start_date), d(end_date)), (d(base_start_date), d(base_end_date))))

        def trend_range(metric: str, start_date: str, end_date: str) -> dict:
            """How a metric moved over an inclusive date range: change between its start and end, and the slope."""
            args = {"metric": metric, "start_date": start_date, "end_date": end_date}
            return run("trend_range", args, lambda: an.trend_range(
                b, resolve_metric(metric), date.fromisoformat(start_date), date.fromisoformat(end_date)))

        return [inspect_data, query_metric, compare_ranges, trend_range]


def input_text(item: dict, daily: dict) -> str:
    """The records as the harness's input text (parsed by the tools), never put into the prompt."""
    return task_text(item, daily[item["user_id"]])


async def one(sdk: str, item: dict, daily: dict, timeout: float) -> dict:
    text = input_text(item, daily)
    box = VagueToolbox(text)
    prompt = question(item)
    t0 = time.time()
    reply, failure = "", None
    for attempt in range(S.MAX_ITEM_ATTEMPTS):
        try:
            if sdk == "codex_sdk":
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
                    json.dump({"question": text}, f)
                _context_file.set(f.name)
                try:
                    reply, _ = await S.run_codex(prompt, timeout)
                finally:
                    os.unlink(f.name)
                box.calls = json.loads(Path(f.name + ".calls").read_text()) if Path(f.name + ".calls").exists() else []
                Path(f.name + ".calls").unlink(missing_ok=True)
            else:
                reply, _ = await asyncio.wait_for(S.run_antigravity(prompt, box), timeout=timeout)
            failure = None
            break
        except Exception as exc:  # a timeout or SDK error is recorded; transient server errors are retried
            failure = f"{type(exc).__name__}: {str(exc)[:300]}"
            if not S.is_retryable_error(exc) or (sdk == "codex_sdk" and S.is_timeout_error(exc)):
                break
            await asyncio.sleep(S.RETRY_BACKOFF_SECONDS * (attempt + 1))
    choice = S.parse_answer(reply, item["options"]) if reply else None
    rec = record(item, choice or None, reply, failure, time.time() - t0, mode=sdk)
    rec["tool_calls"] = box.calls
    return rec


async def benchmark() -> None:
    S.load_env()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    base, key, model = S.settings()
    S.configure_no_proxy(base)
    os.environ["QWEN_MODEL"] = S.endpoint_preflight(base, key, model)
    sdks = [s.strip() for s in os.environ.get("BENCHMARK_SDKS", "codex_sdk,antigravity_sdk").split(",") if s.strip()]
    S.sdk_preflight(tuple(sdks))
    timeout = float(os.environ.get("BENCHMARK_TIMEOUT_SECONDS", "300"))
    gate = asyncio.Semaphore(int(os.environ.get("SDK_WORKERS", "4")))
    rows, daily = items(int(os.environ.get("VAGUE_LIMIT", "0"))), load_daily()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sdk in sdks:
        out = OUT_DIR / os.environ.get(f"{sdk.upper()}_OUT", f"{sdk.removesuffix('_sdk')}_qwen27b_vague.jsonl")
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
        todo = [r for r in rows if r["id"] not in done]
        print(f"{sdk} on Vague-QA | {os.environ['QWEN_MODEL']} at {base} | {len(todo)} to run ({len(done)} done) -> {out}")
        n = 0

        async def run(item: dict) -> None:
            nonlocal n
            async with gate:
                rec = await one(sdk, item, daily, timeout)
            n += 1
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            print(f"[{n}/{len(todo)}] {rec['id']} {rec['type']:7} choice={rec['choice']} truth={rec['truth']} "
                  f"{'OK' if rec['correct'] else 'X'} {rec['seconds']:.0f}s tools={[c['name'] for c in rec['tool_calls']]}"
                  + (f" | {rec['failure'][:160]}" if rec["failure"] else ""))

        await asyncio.gather(*(run(r) for r in todo))
        if out.exists():
            from eval.vague_qa.score import main as score_main
            sys.argv = [sys.argv[0], str(out)]
            score_main()


def run_mcp_server() -> None:
    """Codex's stdio MCP server for one item; it logs each call next to the context file for the result record."""
    try:
        from mcp.server.fastmcp import FastMCP as Server
    except ModuleNotFoundError:
        from mcp.server.mcpserver import MCPServer as Server
    path = os.environ["WEARABLE_CONTEXT_FILE"]
    box = VagueToolbox(json.loads(Path(path).read_text(encoding="utf-8"))["question"])
    log = Path(path + ".calls")
    server = Server("vague-benchmark-tools")
    for fn in box.callables():
        @functools.wraps(fn)
        def logged(*a, _fn=fn, **k):
            out = _fn(*a, **k)
            log.write_text(json.dumps(box.calls, default=str))
            return out
        server.tool()(logged)
    server.run(transport="stdio")


if __name__ == "__main__":
    if sys.argv[1:] == ["--mcp-server"]:
        run_mcp_server()
    else:
        asyncio.run(benchmark())
