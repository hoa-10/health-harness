"""Compare Codex SDK and Google Antigravity SDK on all 4,084 WearableQA items.

Normal use has no command-line arguments::

    python scripts/run_sdk_agents.py

Install the two SDKs and the small MCP bridge first::

    python -m pip install openai-codex google-antigravity mcp pyarrow

Configuration is read from ``.env`` and the process environment.  Useful keys:
``QWEN_BASE_URL`` (or the existing ``LOCAL_LLM_BASE_URL``),
``QWEN_API_KEY``, ``QWEN_MODEL``,
``BENCHMARK_SDKS``, ``BENCHMARK_LIMIT`` and ``BENCHMARK_TIMEOUT_SECONDS`` (per attempt, default 180).
Set ``SDK_AGENT_BACKEND=iteracompute`` for hosted Qwen and provide comma-separated
``SDK_AGENT_API_KEYS`` in the ignored .env. Results go to separate
sdk_agents_itera_* files. Both SDKs use a short-lived loopback relay that adds
authentication and rotates only keys explicitly rejected or exhausted upstream.
Each transient item failure is retried twice, with a growing pause. Before every attempt the runner waits until llama-server's
``/slots`` shows no request still running, so one timed-out item cannot make the next ones queue and time out.
The default run uses both SDKs, every row, one request at a time, and resumes
successful rows already present in the JSONL output.
Progress is printed with timestamps and appended to ``work_runs/sdk_agents.log``.

Codex custom providers use the OpenAI Responses protocol.  The llama.cpp
server therefore needs a recent build that implements ``POST /v1/responses``.
Antigravity uses the server's OpenAI-compatible chat/tool interface.

The private ``--mcp-server`` mode is launched by Codex itself.  It exposes the
same deterministic, read-only wearable calculations used by Antigravity.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsh_py.wearable import METRICS, compact_input, parse_wearable_input  # noqa: E402
from dsh_py.wearable import analysis as wearable_analysis  # noqa: E402


QUESTIONS_FILE = ROOT / "data" / "wearableqa_test.parquet"
OUTPUT_DIR = ROOT / "work_runs"
BENCHMARK_PROTOCOL = "neutral_tools_v2"
RUNNER_VERSION = "sdk-key-failover-v4"
OUTPUT_FILE = OUTPUT_DIR / "sdk_agents_neutral_comparison.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "sdk_agents_neutral_summary.json"
REMOTE_OUTPUT_FILE = OUTPUT_DIR / "sdk_agents_itera_comparison.jsonl"
REMOTE_SUMMARY_FILE = OUTPUT_DIR / "sdk_agents_itera_summary.json"
LOG_FILE = OUTPUT_DIR / "sdk_agents.log"
CONTEXT_FILE = OUTPUT_DIR / ".sdk_agent_context.json"
SDKS = ("codex_sdk", "antigravity_sdk")
LIMIT: int | None = None
ITEM_TIMEOUT_SECONDS = 180            # BENCHMARK_TIMEOUT_SECONDS overrides; a normal item takes ~25s, a longer one is stuck
IDLE_WAIT_SECONDS = 900               # wait this long for llama-server to finish an abandoned request
ENDPOINT_TIMEOUT_SECONDS = 15
MCP_STARTUP_TIMEOUT_SECONDS = 30
MCP_TOOL_TIMEOUT_SECONDS = 30
CODEX_INTERRUPT_TIMEOUT_SECONDS = 10
CODEX_CONTEXT_WINDOW = 32768                # SDK_CONTEXT_WINDOW overrides: the server's per-slot n_ctx
CODEX_REMOTE_CONTEXT_WINDOW = 131072
# Compact well before llama.cpp's hard window. This leaves room for the next
# model response and prevents a long Qwen ReAct turn from making the following
# request exceed n_ctx.
CODEX_AUTO_COMPACT_TOKEN_LIMIT = 20000
MAX_TOOL_CALLS = 2
MAX_ITEM_ATTEMPTS = 3                # initial attempt plus two transient retries (backoff grows)
RETRY_BACKOFF_SECONDS = 2.0
TOOL_OUTPUT_TOKEN_LIMIT = 2000

SYSTEM_PROMPT = f"""You are a careful wearable-data analyst answering multiple-choice questions.
Use the supplied read-only calculation tools for every question; do not estimate arithmetic from memory.
The tools return neutral measurements, not medical conclusions or answer-choice matches. Interpret the
numbers yourself and compare them with the listed options.
Base the answer only on the supplied profile, measurements, cohort information, and tool results.
Use at most {MAX_TOOL_CALLS} tool calls total. Never repeat a tool call with the same arguments.
After receiving sufficient evidence, immediately choose exactly one option.
Do not narrate your analysis before a tool call and do not produce hidden scratch work in the response.
Keep the final response to one line: ANSWER: <letter>.
Never use the shell, web, files, or unsupported outside facts."""


# Semantic fields from the benchmark-fitted analysis library are deliberately
# removed.  The SDKs receive measurements and test statistics, then perform the
# interpretation and option selection themselves.
_INTERPRETIVE_FIELDS = {
    "actual_shape",
    "description",
    "effect_size",
    "favourability",
    "label",
    "position",
    "strength",
    "tertile",
}


def _neutralize(value: Any) -> Any:
    """Recursively remove pre-interpreted categories from a calculation result."""
    if isinstance(value, dict):
        return {
            key: _neutralize(child)
            for key, child in value.items()
            if key not in _INTERPRETIVE_FIELDS
            and not key.startswith("expected_pattern")
            and not key.startswith("recommended_option")
        }
    if isinstance(value, list):
        return [_neutralize(child) for child in value]
    return value


def load_env(path: Path = ROOT / ".env") -> None:
    """Load simple KEY=VALUE lines without replacing variables set by the caller."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


WRITE_RETRY_SECONDS = 1.0


def _retry_write(write: Any, attempts: int = 5) -> None:
    """A file briefly locked by another process (WinError 32, antivirus, an editor) must not end the run."""
    for attempt in range(attempts):
        try:
            write()
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(WRITE_RETRY_SECONDS * (attempt + 1))


def log_progress(message: str) -> None:
    """Show runner progress and append the same timestamped line to a local log."""
    line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    def write() -> None:
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    try:
        _retry_write(write)
    except PermissionError:
        pass   # the console line was printed; a log that stays locked is not worth stopping for


def _success(summary: str, data: Any) -> dict[str, Any]:
    return {"status": "success", "summary": summary, "data": data, "next_actions": [], "artifacts": []}


def _failure(exc: Exception) -> dict[str, Any]:
    return {
        "status": "error",
        "summary": f"{type(exc).__name__}: {exc}",
        "data": None,
        "next_actions": ["Correct the tool arguments; do not guess the result."],
        "artifacts": [],
    }


class WearableToolbox:
    """Three neutral, read-only calculation tools over one benchmark item."""

    def __init__(self, bundle: Any):
        if bundle is None:
            raise ValueError("the benchmark item has no WearableQA sections")
        self.bundle = bundle
        self._tool_calls = 0
        self._seen_tool_calls: set[str] = set()

    @classmethod
    def from_question(cls, question: str) -> "WearableToolbox":
        return cls(parse_wearable_input(question))

    def inspect_data(self) -> dict[str, Any]:
        """Inspect dates, available signals, record counts, profile, blood data and cohort coverage."""
        try:
            b = self.bundle
            metrics = {
                metric: {
                    "display": METRICS[metric].display,
                    "unit": METRICS[metric].unit,
                    "records": len(series),
                    "first_date": str(min(series)),
                    "last_date": str(max(series)),
                    "window_records": len(b.window_values(metric)),
                }
                for metric, series in b.values.items()
                if series
            }
            return _success("Available data and coverage for this question.", {
                "record_end": str(b.end) if b.end else None,
                "window": [str(b.window_start), str(b.end)] if b.end else None,
                "metrics": metrics,
                "profile": b.profile,
                "blood_markers": sorted(b.blood),
                "cohort_metrics": sorted(b.cohort),
            })
        except Exception as exc:  # tool errors must remain observable to the agent
            return _failure(exc)

    def analyze_metric(self, metric: str, analysis: str) -> dict[str, Any]:
        """Analyze one signal. analysis: summary, history, baseline, cohort, excursions, trend, anomaly, or recovery."""
        try:
            from dsh_py.wearable import resolve_metric

            m = resolve_metric(metric)
            actions = {
                "summary": lambda: wearable_analysis.summarize(self.bundle, m),
                "history": lambda: wearable_analysis.get_history(self.bundle, m),
                "baseline": lambda: wearable_analysis.baseline_compare(self.bundle, m),
                "cohort": lambda: wearable_analysis.cohort_position(self.bundle, m),
                "excursions": lambda: wearable_analysis.excursion_count(self.bundle, m),
                "trend": lambda: wearable_analysis.trend_shape(self.bundle, m),
                "anomaly": lambda: wearable_analysis.anomaly_episode(self.bundle, m),
                "recovery": lambda: wearable_analysis.recovery_time(self.bundle, m),
            }
            if analysis not in actions:
                raise ValueError(f"unknown analysis {analysis!r}; choose one of {', '.join(actions)}")
            return _success(f"Computed {analysis} for {m}.", _neutralize(actions[analysis]()))
        except Exception as exc:
            return _failure(exc)

    def analyze_relationship(
        self,
        analysis: str,
        metric_a: str = "",
        metric_b: str = "",
        metrics: list[str] | None = None,
    ) -> dict[str, Any]:
        """Analyze signals together. analysis: correlation, rank_pairs, or rank_triplets."""
        try:
            from dsh_py.wearable import resolve_metric

            chosen = [resolve_metric(m) for m in metrics] if metrics else [m for m in METRICS if self.bundle.values.get(m)]
            if analysis == "correlation":
                data = wearable_analysis.lagged_correlation(
                    self.bundle, resolve_metric(metric_a), resolve_metric(metric_b)
                )
            elif analysis == "rank_pairs":
                data = wearable_analysis.rank_pairs(self.bundle, chosen, top=5)
            elif analysis == "rank_triplets":
                data = wearable_analysis.rank_triplets(self.bundle, chosen, top=5)
            else:
                raise ValueError("unknown analysis; choose correlation, rank_pairs, or rank_triplets")
            return _success(f"Computed {analysis} relationship analysis.", _neutralize(data))
        except Exception as exc:
            return _failure(exc)

    def callables(self) -> list[Any]:
        """Return stable named functions whose signatures both SDKs can expose as tools."""
        toolbox = self

        def guarded(name: str, arguments: dict[str, Any], action: Any) -> dict[str, Any]:
            signature = json.dumps([name, arguments], ensure_ascii=False, sort_keys=True, default=str)
            if signature in toolbox._seen_tool_calls:
                return _failure(ValueError(
                    "repeated tool call blocked; use the existing result and return ANSWER: <letter>"
                ))
            if toolbox._tool_calls >= MAX_TOOL_CALLS:
                return _failure(ValueError(
                    f"tool-call limit reached ({MAX_TOOL_CALLS}); return ANSWER: <letter> now"
                ))
            toolbox._seen_tool_calls.add(signature)
            toolbox._tool_calls += 1
            return action()

        def inspect_data() -> dict[str, Any]:
            """Inspect dates, signals, record counts, profile, blood data and cohort coverage."""
            return guarded("inspect_data", {}, toolbox.inspect_data)

        def analyze_metric(metric: str, analysis: str) -> dict[str, Any]:
            """Analyze one signal; analysis is summary/history/baseline/cohort/excursions/trend/anomaly/recovery."""
            return guarded(
                "analyze_metric", {"metric": metric, "analysis": analysis},
                lambda: toolbox.analyze_metric(metric, analysis),
            )

        def analyze_relationship(
            analysis: str,
            metric_a: str = "",
            metric_b: str = "",
            metrics: list[str] | None = None,
        ) -> dict[str, Any]:
            """Analyze multiple signals: correlation/rank_pairs/rank_triplets."""
            return guarded(
                "analyze_relationship",
                {"analysis": analysis, "metric_a": metric_a, "metric_b": metric_b, "metrics": metrics},
                lambda: toolbox.analyze_relationship(analysis, metric_a, metric_b, metrics),
            )

        return [inspect_data, analyze_metric, analyze_relationship]


def public_item(row: dict[str, Any]) -> dict[str, Any]:
    """Create the only view allowed into a model prompt (deliberately excludes answer)."""
    return {"id": str(row["id"]), "question": str(row["question"])}


def compact_question(question: str) -> str:
    bundle = parse_wearable_input(question)
    return compact_input(question, bundle) if bundle is not None else question


def build_prompt(item: dict[str, Any], compacted: str) -> str:
    return (
        f"Benchmark item {item['id']}\n\n{compacted}\n\n"
        f"Call at least one but at most {MAX_TOOL_CALLS} tool calls. "
        "Never repeat a tool call with the same arguments. "
        "Then immediately return only: ANSWER: <letter>"
    )


def parse_answer(text: str, options: dict[str, str]) -> str:
    allowed = set(options)
    explicit = re.findall(
        r"(?im)^\s*\**ANSWER\**\s*:\s*\**\(?([A-J])\)?\**\s*[.!]?\s*$",
        text,
    )
    explicit_set = set(explicit)
    if len(explicit_set) == 1 and explicit_set <= allowed:
        return next(iter(explicit_set))

    # A concise bare letter is accepted only when it is the entire final
    # non-empty line.  Never scan reasoning text for isolated A-J letters:
    # words, option discussions, and JSON commonly contain them incidentally.
    last_line = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
    bare = re.fullmatch(r"\**\(?([A-J])\)?\**\s*[.!]?", last_line, re.I)
    if not explicit and bare:
        answer = bare.group(1).upper()
        if answer in allowed:
            return answer

    found = sorted(letter for letter in explicit_set if letter in allowed)
    raise ValueError(f"expected exactly one final answer from {sorted(allowed)}, got {found}")


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return {k: _plain(v) for k, v in asdict(value).items()}
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return str(value)


def _options(question: str) -> dict[str, str]:
    bundle = parse_wearable_input(question)
    if bundle is None or not bundle.options:
        raise ValueError("question has no parsed answer options")
    return bundle.options


def make_result(
    row: dict[str, Any], sdk: str, response: str, elapsed_seconds: float, usage: Any = None
) -> dict[str, Any]:
    prediction = parse_answer(response, _options(str(row["question"])))
    gold = str(row["answer"]).strip().upper()
    return {
        "question_id": str(row["id"]),
        "sdk": sdk,
        "protocol": BENCHMARK_PROTOCOL,
        "model": os.getenv("QWEN_MODEL", "Qwen3.8-27B-UD-Q4_K_XL"),
        "category": row.get("category"),
        "reasoning_group": row.get("reasoning_group"),
        "status": "success",
        "predicted_answer": prediction,
        "gold_answer": gold,
        "correct": prediction == gold,
        "response": response.strip(),
        "usage": _plain(usage),
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def completed_keys(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("status") == "success" and row.get("protocol") == BENCHMARK_PROTOCOL:
            done.add((str(row.get("question_id")), str(row.get("sdk"))))
    return done


_RETRYABLE_ERROR_MARKERS = (
    "timeout",
    "timed out",
    "deadline exceeded",
    "connection reset",
    "connection refused",
    "connection aborted",
    "broken pipe",
    "server disconnected",
    "temporarily unavailable",
    "service unavailable",
    "http 429",
    "status 429",
    "rate limit",
    "http 502",
    "http 503",
    "http 504",
    "bad gateway",            # "unexpected status 502 Bad Gateway" from the hosted endpoint
    "gateway timeout",
    "exceed_context_size_error",
    "exceeds the available context size",
)


def is_retryable_error(exc: BaseException) -> bool:
    """Classify transient SDK/model failures, including errors wrapped by JSON-RPC.

    Codex commonly turns an upstream timeout into ``InternalRpcError`` or
    ``RuntimeError``. Relying only on ``isinstance(TimeoutError)`` therefore
    misclassified a timeout as a permanent error and triggered the old global
    consecutive-error breaker.
    """
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    detail = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in detail for marker in _RETRYABLE_ERROR_MARKERS)


def is_key_exhausted(exc: BaseException) -> bool:
    """Rotate only for explicit per-key quota exhaustion, never a plain 429."""
    detail = str(exc).lower()
    # any limit stated per month, whatever its wording, will not lift during a run
    if re.search(r"\bmonth(ly)?\b", detail) and re.search("limit|quota|token", detail):
        return True
    return any(marker in detail for marker in (
        "monthly token quota", "quota exhausted", "insufficient_quota",
        "quota exceeded", "exceeded monthly quota", "token balance exhausted",
    ))


def is_key_unusable(exc: BaseException) -> bool:
    detail = str(exc).lower()
    return is_key_exhausted(exc) or "invalid_api_key" in detail or "authentication failed" in detail


def is_temporary_rate_limit(exc: BaseException) -> bool:
    detail = str(exc).lower()
    return ("429" in detail or "rate limit" in detail) and not is_key_exhausted(exc)


def is_timeout_error(exc: BaseException) -> bool:
    detail = f"{type(exc).__name__}: {exc}".lower()
    return "timeout" in detail or "timed out" in detail or "deadline exceeded" in detail


def safe_error(exc: BaseException, keys: list[str]) -> str:
    detail = f"{type(exc).__name__}: {exc}"
    for key in keys:
        if key:
            detail = detail.replace(key, "[REDACTED]")
    return re.sub(r"(?i)Bearer\s+sk-[A-Za-z0-9_-]+", "Bearer [REDACTED]", detail)


@dataclass
class ApiKeyPool:
    keys: list[str]
    index: int = 0

    @classmethod
    def from_environment(cls) -> "ApiKeyPool":
        raw = os.getenv("SDK_AGENT_API_KEYS", "")
        candidates = [key.strip() for key in raw.split(",") if key.strip()]
        if not candidates:
            fallback = (os.getenv("ITERA_API_KEY") or os.getenv("ITERACOMPUTE_API_KEY")
                        or os.getenv("itera_api_key") or os.getenv("QWEN_API_KEY")
                        or os.getenv("LLM_API_KEY") or "sk-1")
            candidates = [fallback]
        return cls(list(dict.fromkeys(candidates)))

    def current(self) -> tuple[int, str]:
        return self.index, self.keys[self.index]

    def advance_exhausted(self) -> tuple[int, str] | None:
        if self.index + 1 >= len(self.keys):
            return None
        self.index += 1
        return self.current()


class AuthenticatedRelay:
    """Loopback-only relay: Antigravity's local config does not send API auth.

    It injects the current key for Chat Completions and rotates only when the
    upstream explicitly says the key is unusable. No key is written to disk or
    included in its local URL. The random path isolates this short-lived relay
    from unrelated local clients.
    """

    def __init__(self, upstream: str, pool: ApiKeyPool):
        self.upstream = upstream.rstrip("/")
        self.pool = pool
        self._lock = threading.Lock()
        self._token = secrets.token_urlsafe(24)
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> "AuthenticatedRelay":
        relay = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass  # never log request paths, headers, or credentials

            def do_POST(self) -> None:
                self._forward()

            def do_GET(self) -> None:
                self._forward()

            def _forward(self) -> None:
                prefix = f"/{relay._token}/v1/"
                if not self.path.startswith(prefix):
                    self.send_error(404)
                    return
                endpoint = self.path[len(prefix):]
                if endpoint not in ("chat/completions", "responses", "models"):
                    self.send_error(404)
                    return
                size = int(self.headers.get("Content-Length", "0"))
                if size > 2_000_000:
                    self.send_error(413)
                    return
                body = self.rfile.read(size) if size else None
                if endpoint == "chat/completions" and body:
                    try:
                        payload = json.loads(body)
                        if isinstance(payload, dict):
                            # IteraCompute accepts this parameter; without it Qwen
                            # may spend most of the 8K output budget on thoughts.
                            payload["reasoning_effort"] = "none"
                            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self.send_error(400, "invalid JSON request")
                        return
                rate_waited = False
                for _ in range(len(relay.pool.keys) + 1):
                    with relay._lock:
                        key_index, key = relay.pool.current()
                    headers = {"Authorization": f"Bearer {key}"}
                    if body is not None:
                        headers["Content-Type"] = self.headers.get("Content-Type", "application/json")
                    request = urllib.request.Request(
                        f"{relay.upstream}/{endpoint}", data=body, headers=headers,
                        method=self.command,
                    )
                    started = time.perf_counter()
                    log_progress(f"  relay {endpoint}: request ({len(body or b'')} bytes)")
                    try:
                        response = urllib.request.urlopen(request, timeout=180)
                    except urllib.error.HTTPError as exc:
                        log_progress(f"  relay {endpoint}: HTTP {exc.code} after {time.perf_counter() - started:.1f}s")
                        payload = exc.read()
                        detail = payload.decode("utf-8", errors="replace")
                        if is_key_unusable(RuntimeError(detail)):
                            with relay._lock:
                                if relay.pool.index == key_index:
                                    next_key = relay.pool.advance_exhausted()
                                else:
                                    next_key = relay.pool.current()
                            if next_key is not None:
                                log_progress(f"  API key {key_index + 1} unusable; switching to key {next_key[0] + 1}/{len(relay.pool.keys)}")
                                continue
                        if exc.code == 429 and not rate_waited and not is_key_unusable(RuntimeError(detail)):
                            try:
                                delay = float(exc.headers.get("Retry-After", "10"))
                            except (TypeError, ValueError):
                                delay = 10
                            delay = max(1.0, min(delay, 60.0))
                            log_progress(f"  temporary API rate limit; waiting {delay:g}s before retry")
                            time.sleep(delay)
                            rate_waited = True
                            continue
                        self.send_response(exc.code)
                        self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    except Exception:
                        self.send_error(502, "upstream connection failed")
                        return
                    with response:
                        log_progress(f"  relay {endpoint}: HTTP {response.status} after {time.perf_counter() - started:.1f}s")
                        self.send_response(response.status)
                        self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while chunk := response.read(65536):
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        self.close_connection = True
                    return
                self.send_error(502, "all upstream attempts failed")

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/{self._token}/v1"
        return self

    def __exit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)


def validate_backend_sdks(sdks: tuple[str, ...]) -> None:
    if not sdks:
        raise ValueError("BENCHMARK_SDKS must select at least one SDK")


def settings() -> tuple[str, str, str]:
    if os.getenv("SDK_AGENT_BACKEND", "local").lower() == "iteracompute":
        return (
            "https://api.iteracompute.com/v1",
            ApiKeyPool.from_environment().current()[1],
            "qwen/qwen3.8-27b",
        )
    # Loopback is correct when the benchmark and llama-server run on the same HPC node.
    base_url = (
        os.getenv("QWEN_BASE_URL")
        or os.getenv("LOCAL_LLM_BASE_URL")
        or os.getenv("LLM_BASE_URL")
        or "http://127.0.0.1:8080/v1"
    ).strip().rstrip("/")
    api_key = os.getenv("QWEN_API_KEY") or os.getenv("LLM_API_KEY") or "sk-1"
    # Deliberately ignore LLM_MODEL: that variable was previously set to gpt-4.
    model = (
        os.getenv("QWEN_MODEL")
        or os.getenv("LOCAL_LLM_MODEL")
        or "Qwen3.8-27B-UD-Q4_K_XL"
    )
    return base_url, api_key, model


def configure_no_proxy(base_url: str) -> None:
    """Keep loopback/node-local llama.cpp traffic away from HPC HTTP proxies."""
    host = urlparse(base_url).hostname
    if not host:
        raise ValueError(f"invalid Qwen base URL: {base_url!r}")
    existing = os.getenv("NO_PROXY") or os.getenv("no_proxy") or ""
    hosts = [part.strip() for part in existing.split(",") if part.strip()]
    for entry in (host, "127.0.0.1", "localhost"):
        if entry not in hosts:
            hosts.append(entry)
    value = ",".join(hosts)
    os.environ["NO_PROXY"] = value
    os.environ["no_proxy"] = value


def endpoint_preflight(base_url: str, api_key: str, requested_model: str) -> str:
    request = urllib.request.Request(
        f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}
    )
    try:
        # ProxyHandler({}) is intentional: this endpoint is the user's llama.cpp
        # process, never an Internet service or the cluster's HTTP proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=ENDPOINT_TIMEOUT_SECONDS) as response:
            if response.status >= 400:
                raise RuntimeError(f"model endpoint returned HTTP {response.status}")
            payload = json.load(response)
    except Exception as exc:
        raise RuntimeError(f"cannot reach Qwen llama.cpp endpoint {base_url}: {exc}") from exc
    entries = payload.get("data") or payload.get("models") or []
    model_ids = [str(item.get("id") or item.get("model") or item.get("name") or "") for item in entries]
    needle = "qwen3.8-27b"
    matches = [model_id for model_id in model_ids if needle in model_id.lower()]
    if not matches:
        raise RuntimeError(
            f"the endpoint is reachable but does not advertise Qwen3.8-27B; models={model_ids}"
        )
    requested_matches = [model_id for model_id in matches if requested_model.lower() in model_id.lower()]
    return requested_matches[0] if requested_matches else matches[0]


ENDPOINT_WAIT_SECONDS = 3600     # SDK_ENDPOINT_WAIT_SECONDS overrides: how long to wait for a lost server
ENDPOINT_POLL_SECONDS = 30


def _endpoint_up(base_url: str, api_key: str) -> bool:
    request = urllib.request.Request(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=ENDPOINT_TIMEOUT_SECONDS) as response:
            return response.status < 400
    except Exception:
        return False


async def wait_for_endpoint(base_url: str, api_key: str, limit: float | None = None) -> bool:
    """A dropped tunnel or a restarting server must not turn every following item into an error: wait until
    the endpoint answers again (or the limit passes) before sending the next item."""
    if limit is None:
        limit = float(os.getenv("SDK_ENDPOINT_WAIT_SECONDS", "").strip() or ENDPOINT_WAIT_SECONDS)
    if _endpoint_up(base_url, api_key):
        return True
    log_progress(f"  model endpoint {base_url} is unreachable; waiting up to {limit:g}s for it to come back ...")
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        await asyncio.sleep(ENDPOINT_POLL_SECONDS)
        if _endpoint_up(base_url, api_key):
            log_progress("  model endpoint is back; continuing")
            return True
    return False


def _server_busy(base_url: str, api_key: str) -> bool | None:
    """True while llama-server is still generating for some request, None if it does not report slots."""
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    request = urllib.request.Request(f"{root}/slots", headers={"Authorization": f"Bearer {api_key}"})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=ENDPOINT_TIMEOUT_SECONDS) as response:
            slots = json.load(response)
    except Exception:
        return None   # /slots disabled (--no-slots) or unsupported: cannot tell
    if not isinstance(slots, list):
        return None
    return any(s.get("is_processing") or s.get("state") not in (None, 0) for s in slots if isinstance(s, dict))


async def wait_until_idle(base_url: str, api_key: str, limit: float = IDLE_WAIT_SECONDS) -> None:
    """With -np 1 an abandoned (timed-out) request keeps the only slot busy, and every following item
    would queue behind it and time out too. Wait for the server to finish before sending the next item."""
    deadline = time.monotonic() + limit
    waited = False
    while (busy := _server_busy(base_url, api_key)) and time.monotonic() < deadline:
        if not waited:
            log_progress("  llama-server still busy with an earlier request; waiting for it to finish ...")
            waited = True
        await asyncio.sleep(1)
    if busy:
        log_progress(f"  llama-server still busy after {limit:g}s; continuing anyway")


def sdk_preflight(sdks: tuple[str, ...]) -> None:
    """Fail once at startup instead of writing thousands of dependency errors."""
    missing: list[str] = []
    if "codex_sdk" in sdks:
        try:
            import openai_codex  # noqa: F401
            import mcp  # noqa: F401
        except ImportError:
            missing.append("openai-codex and mcp")
    if "antigravity_sdk" in sdks:
        try:
            import google.antigravity  # noqa: F401
        except ImportError:
            missing.append("google-antigravity")
    if missing:
        raise RuntimeError("missing SDK packages: " + ", ".join(missing))


_current_context_file: Path | None = None


def _write_context(item: dict[str, Any]) -> Path:
    """Write the item for the MCP server into a file of its own.

    On Windows a file still open by the previous item's MCP server cannot be replaced (WinError 32), so each
    item gets a fresh file; the previous one is removed when it is no longer open, and left otherwise.
    """
    global _current_context_file
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = CONTEXT_FILE.with_name(f"{CONTEXT_FILE.stem}.{uuid.uuid4().hex[:12]}{CONTEXT_FILE.suffix}")
    path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
    previous, _current_context_file = _current_context_file, path
    if previous is not None:
        try:
            previous.unlink()
        except OSError:
            pass
    return path


async def _run_codex_turn(
    thread: Any,
    prompt: str,
    sandbox: Any,
    *,
    timeout_seconds: float = ITEM_TIMEOUT_SECONDS,
) -> Any:
    """Run one Codex turn and explicitly interrupt its runtime on timeout.

    Cancelling only the local await can leave the app-server turn and its MCP/
    model request active.  A turn handle gives us the lifecycle operation needed
    to release that work before the next benchmark item starts.
    """
    handle = await thread.turn(prompt, sandbox=sandbox)
    try:
        return await asyncio.wait_for(handle.run(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:  # Python 3.10: not the builtin TimeoutError
        interrupt_error: Exception | None = None
        try:
            await asyncio.wait_for(
                handle.interrupt(), timeout=CODEX_INTERRUPT_TIMEOUT_SECONDS
            )
        except Exception as cleanup_exc:  # preserve the primary timeout
            interrupt_error = cleanup_exc
        detail = f"Codex turn exceeded {timeout_seconds:g}s and was interrupted"
        if interrupt_error is not None:
            detail += f"; interrupt cleanup failed: {type(interrupt_error).__name__}: {interrupt_error}"
        raise TimeoutError(detail) from exc


def build_codex_config(base_url: str) -> dict[str, Any]:
    """Build the fixed local-Qwen Codex configuration used for every item.

    Codex otherwise applies its built-in model metadata, whose context window
    can be much larger than this llama.cpp server's 32K n_ctx. Explicit model
    limits let the app-server compact a long ReAct transcript before the next
    request is sent to llama.cpp.
    """
    remote = os.getenv("SDK_AGENT_BACKEND", "local").lower() == "iteracompute"
    local_window = int(os.getenv("SDK_CONTEXT_WINDOW", "").strip() or CODEX_CONTEXT_WINDOW)
    return {
        "model_context_window": CODEX_REMOTE_CONTEXT_WINDOW if remote else local_window,
        # compact well before the hard window, leaving room for the next response
        "model_auto_compact_token_limit": 100000 if remote else min(CODEX_AUTO_COMPACT_TOKEN_LIMIT,
                                                                    int(local_window * 0.6)),
        "model_providers": {
            "local_qwen_benchmark": {
                "name": "Local Qwen via llama.cpp",
                "base_url": base_url,
                "env_key": "CODEX_LOCAL_API_KEY",
                "wire_api": "responses",
                "request_max_retries": 1,
                "stream_max_retries": 1,
            }
        },
        "mcp_servers": {
            "wearable": {
                "command": sys.executable,
                "args": [str(Path(__file__).resolve()), "--mcp-server"],
                "env": {"WEARABLE_CONTEXT_FILE": str(_current_context_file or CONTEXT_FILE)},
                "required": True,
                "enabled_tools": ["inspect_data", "analyze_metric", "analyze_relationship"],
                # Approvals are denied (no human in the loop) and MCP tools ask for approval by default, so
                # without this every call to these read-only calculations was rejected and Codex answered blind.
                "default_tools_approval_mode": "approve",
                "startup_timeout_sec": MCP_STARTUP_TIMEOUT_SECONDS,
                "tool_timeout_sec": MCP_TOOL_TIMEOUT_SECONDS,
            }
        },
        "features": {"shell_tool": False, "multi_agent": False},
        "web_search": "disabled",
        "project_doc_max_bytes": 0,
        "skills": {"include_instructions": False, "bundled": {"enabled": False}},
        "history": {"persistence": "none"},
        "model_reasoning_effort": "none" if remote else "minimal",
        "model_verbosity": "low",
        "tool_output_token_limit": TOOL_OUTPUT_TOKEN_LIMIT,
    }


async def run_codex(
    prompt: str, timeout_seconds: float = ITEM_TIMEOUT_SECONDS,
    base_url_override: str | None = None,
) -> tuple[str, Any]:
    try:
        from openai_codex import ApprovalMode, AsyncCodex, CodexConfig, Sandbox
    except ImportError as exc:
        raise RuntimeError("Codex SDK is missing: python -m pip install openai-codex mcp") from exc

    base_url, api_key, model = settings()
    config = build_codex_config(base_url_override or base_url)
    # The Python SDK exposes deny_all/auto_review (not the CLI spelling
    # "never").  These benchmark tools are read-only, so deny all approval
    # requests and let only the explicitly configured MCP tools run.
    approval = ApprovalMode.deny_all
    # A neutral empty cwd prevents Codex from loading repo-specific instructions,
    # tool catalogs, and project files into every WearableQA request.
    with tempfile.TemporaryDirectory(prefix="wearable_codex_") as isolated_root:
        isolated_cwd = Path(isolated_root) / "cwd"
        isolated_home = Path(isolated_root) / "codex_home"
        isolated_cwd.mkdir()
        isolated_home.mkdir()
        sdk_config = CodexConfig(
            cwd=str(isolated_cwd),
            env={
                "CODEX_HOME": str(isolated_home),
                "CODEX_LOCAL_API_KEY": "relay" if base_url_override else api_key,
            },
        )
        async with AsyncCodex(sdk_config) as codex:
            thread = await codex.thread_start(
                approval_mode=approval,
                base_instructions=SYSTEM_PROMPT,
                config=config,
                cwd=str(isolated_cwd),
                ephemeral=True,
                model=model,
                model_provider="local_qwen_benchmark",
                sandbox=Sandbox.read_only,
            )
            result = await _run_codex_turn(thread, prompt, Sandbox.read_only, timeout_seconds=timeout_seconds)
    if getattr(result, "error", None):
        raise RuntimeError(str(result.error))
    text = getattr(result, "final_response", None)
    if not text:
        raise RuntimeError("Codex completed without a final response")
    return text, getattr(result, "usage", None)


async def run_antigravity(
    prompt: str, toolbox: WearableToolbox, api_key: str | None = None,
    base_url_override: str | None = None,
) -> tuple[str, Any]:
    try:
        from google.antigravity import Agent, CapabilitiesConfig, LocalOpenAIAgentConfig
    except ImportError as exc:
        raise RuntimeError("Antigravity SDK is missing: python -m pip install google-antigravity") from exc

    base_url, configured_key, model = settings()
    api_key = api_key or configured_key
    # LocalOpenAIAgentConfig follows OpenAI-compatible environment conventions.
    os.environ["OPENAI_API_KEY"] = "relay" if base_url_override else api_key
    config = LocalOpenAIAgentConfig(
        model=model,
        base_url=base_url_override or base_url,
        system_instructions=SYSTEM_PROMPT,
        tools=toolbox.callables(),
        capabilities=CapabilitiesConfig(enabled_tools=[]),
    ).lightweight()
    async with Agent(config) as agent:
        response = await agent.chat(prompt)
        text = await response.text()
        usage = getattr(response, "usage_metadata", None) or getattr(response, "usage", None)
    if not text:
        raise RuntimeError("Antigravity completed without a final response")
    return text, usage


def load_rows() -> list[dict[str, Any]]:
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(f"benchmark file does not exist: {QUESTIONS_FILE}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is missing: python -m pip install pyarrow") from exc
    rows = pq.read_table(QUESTIONS_FILE).to_pylist()
    return rows[:LIMIT] if LIMIT is not None else rows


def _append(record: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def write() -> None:
        with OUTPUT_FILE.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            handle.flush()
    _retry_write(write)


def write_summary() -> None:
    records = []
    if OUTPUT_FILE.exists():
        for line in OUTPUT_FILE.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    summary: dict[str, Any] = {
        "protocol": BENCHMARK_PROTOCOL,
        "results_file": str(OUTPUT_FILE),
        "sdks": {},
    }
    for sdk in SDKS:
        latest: dict[str, dict[str, Any]] = {}
        for record in records:
            if record.get("sdk") == sdk:
                latest[str(record.get("question_id"))] = record
        successes = [r for r in latest.values() if r.get("status") == "success"]
        categories: dict[str, dict[str, int | float | None]] = {}
        for category in sorted({str(r.get("category")) for r in successes}):
            subset = [r for r in successes if str(r.get("category")) == category]
            correct = sum(bool(r.get("correct")) for r in subset)
            categories[category] = {
                "count": len(subset),
                "correct": correct,
                "accuracy": round(correct / len(subset), 6) if subset else None,
            }
        summary["sdks"][sdk] = {
            "attempted": len(latest),
            "successful": len(successes),
            "errors": sum(r.get("status") == "error" for r in latest.values()),
            "correct": sum(bool(r.get("correct")) for r in successes),
            "accuracy": round(sum(bool(r.get("correct")) for r in successes) / len(successes), 6)
            if successes else None,
            "by_category": categories,
        }
    SUMMARY_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


async def benchmark() -> None:
    global SDKS, LIMIT, OUTPUT_FILE, SUMMARY_FILE
    load_env()
    remote = os.getenv("SDK_AGENT_BACKEND", "local").lower() == "iteracompute"
    default_sdks = ",".join(("codex_sdk", "antigravity_sdk"))
    requested = tuple(x.strip() for x in os.getenv("BENCHMARK_SDKS", default_sdks).split(",") if x.strip())
    unknown = set(requested) - set(SDKS)
    if unknown:
        raise ValueError(f"unknown BENCHMARK_SDKS values: {sorted(unknown)}")
    validate_backend_sdks(requested)
    SDKS = requested
    if remote:
        OUTPUT_FILE, SUMMARY_FILE = REMOTE_OUTPUT_FILE, REMOTE_SUMMARY_FILE
    raw_limit = os.getenv("BENCHMARK_LIMIT", "").strip()
    LIMIT = int(raw_limit) if raw_limit else None
    timeout = float(os.getenv("BENCHMARK_TIMEOUT_SECONDS", "").strip() or ITEM_TIMEOUT_SECONDS)
    key_pool = ApiKeyPool.from_environment()
    base_url, api_key, model = settings()
    if not remote:
        configure_no_proxy(base_url)
    # The hosted /models catalog is not required to run inference and may time
    # out independently; the first real request validates the model and key.
    if not remote:
        model = endpoint_preflight(base_url, api_key, model)
    os.environ["QWEN_MODEL"] = model
    sdk_preflight(SDKS)
    rows = load_rows()
    done = completed_keys(OUTPUT_FILE)
    total = len(rows) * len(SDKS)
    position = 0
    log_progress(f"Log: {LOG_FILE}")
    log_progress(f"Dataset: {QUESTIONS_FILE} ({len(rows)} questions)")
    log_progress(f"Runner: {RUNNER_VERSION}")
    log_progress(f"Model: {model} at {base_url}")
    log_progress(f"SDKs: {', '.join(SDKS)} | output: {OUTPUT_FILE} | timeout {timeout:g}s per item")
    relay = AuthenticatedRelay(base_url, key_pool) if remote else None
    if relay is not None:
        relay.__enter__()
    if not remote and _server_busy(base_url, api_key) is None:
        log_progress("  note: llama-server does not report /slots, so a timed-out request cannot be waited out")
    stop_for_quota = False
    for row in rows:
        try:
            item = public_item(row)
            toolbox = WearableToolbox.from_question(item["question"])
            compacted = compact_question(item["question"])
            prompt = build_prompt(item, compacted)
            _write_context(item)
        except Exception as exc:  # noqa: BLE001 - one malformed item must not end the whole benchmark
            position += len(SDKS)
            log_progress(f"  {row.get('id')}: could not prepare the item, skipped "
                         f"({type(exc).__name__}: {str(exc)[:160]})")
            continue
        for sdk in SDKS:
            position += 1
            key = (item["id"], sdk)
            if key in done:
                log_progress(f"[{position}/{total}] {item['id']} {sdk}: skipped")
                continue
            started = time.perf_counter()
            record: dict[str, Any] | None = None
            label = "error"
            attempt = 0
            transient_retries = 0
            while True:
                attempt += 1
                # Never submit behind a request abandoned by the previous
                # timeout, including when retrying the same benchmark item.
                if not remote:
                    if not await wait_for_endpoint(base_url, api_key):
                        log_progress("Model endpoint did not come back; stopping with completed results preserved. "
                                     "Restart the server or tunnel and run again to resume.")
                        write_summary()
                        return
                    await wait_until_idle(base_url, api_key)
                try:
                    if sdk == "codex_sdk":
                        # run_codex owns its turn timeout so it can interrupt the
                        # underlying Codex/app-server request before returning.
                        if remote:
                            response, usage = await run_codex(prompt, timeout, relay.base_url)
                        else:
                            response, usage = await run_codex(prompt, timeout)
                    else:
                        response, usage = await asyncio.wait_for(
                            run_antigravity(
                                prompt, toolbox, key_pool.current()[1],
                                relay.base_url if relay is not None else None,
                            ), timeout=timeout
                        )
                    record = make_result(row, sdk, response, time.perf_counter() - started, usage)
                    record["attempts"] = attempt
                    label = "correct" if record["correct"] else "wrong"
                    break
                except Exception as exc:
                    retryable = is_retryable_error(exc)
                    if remote and is_key_unusable(exc):
                        next_key = key_pool.advance_exhausted()
                        if next_key is not None:
                            log_progress(f"  per-key quota exhausted; switching to key {next_key[0] + 1}/{len(key_pool.keys)}")
                            continue
                        stop_for_quota = True
                    if (retryable and transient_retries + 1 < MAX_ITEM_ATTEMPTS
                            and not stop_for_quota and not (sdk == "codex_sdk" and is_timeout_error(exc))):
                        transient_retries += 1
                        log_progress(
                            f"  {item['id']} {sdk}: transient {type(exc).__name__}; "
                            f"retrying attempt {transient_retries + 1}/{MAX_ITEM_ATTEMPTS}",
                        )
                        if RETRY_BACKOFF_SECONDS > 0:
                            await asyncio.sleep(RETRY_BACKOFF_SECONDS * transient_retries)
                        continue

                    hint = ""
                    if sdk == "codex_sdk" and "responses" in str(exc).lower():
                        hint = " Upgrade llama.cpp: Codex custom providers require POST /v1/responses."
                    record = {
                        "question_id": item["id"],
                        "sdk": sdk,
                        "protocol": BENCHMARK_PROTOCOL,
                        "model": model,
                        "category": row.get("category"),
                        "status": "error",
                        "error": safe_error(exc, key_pool.keys) + hint,
                        "error_type": type(exc).__name__,
                        "retryable": retryable,
                        "attempts": attempt,
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                    }
                    label = "timeout/error, exhausted" if retryable else "error, continuing"
                    break

            assert record is not None
            _append(record)
            write_summary()
            log_progress(f"[{position}/{total}] {item['id']} {sdk}: {label}"
                         + (f" ({record['error'][:160]})" if record.get("status") == "error" else f" {record['elapsed_seconds']:.0f}s"))
            if stop_for_quota:
                log_progress("All configured keys report exhausted quota; stopping with completed results preserved.")
                if relay is not None:
                    relay.__exit__(None, None, None)
                return

    if relay is not None:
        relay.__exit__(None, None, None)

    log_progress(f"Finished. Results: {OUTPUT_FILE}")
    log_progress(f"Summary: {SUMMARY_FILE}")


def run_mcp_server() -> None:
    """Private stdio MCP entrypoint used by Codex; it never loads the gold answer."""
    try:
        try:
            # MCP Python SDK 1.x.
            from mcp.server.fastmcp import FastMCP as Server
        except ModuleNotFoundError:
            # MCP Python SDK 2.x renamed FastMCP; tool() and run() remain
            # compatible for this small stdio server.
            from mcp.server.mcpserver import MCPServer as Server
    except ImportError as exc:
        raise RuntimeError("MCP package is missing: python -m pip install mcp") from exc
    context_path = Path(os.environ.get("WEARABLE_CONTEXT_FILE", str(CONTEXT_FILE)))
    item = json.loads(context_path.read_text(encoding="utf-8"))
    toolbox = WearableToolbox.from_question(str(item["question"]))
    server = Server("wearable-benchmark-tools")
    functions = toolbox.callables()
    for function in functions:
        server.tool()(function)
    server.run(transport="stdio")


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--mcp-server":
        run_mcp_server()
        return
    if len(sys.argv) != 1:
        raise SystemExit("This runner has no CLI arguments; configure it with .env variables.")
    try:
        asyncio.run(benchmark())
    except Exception as exc:
        log_progress(f"Fatal: {safe_error(exc, ApiKeyPool.from_environment().keys)}")
        raise


if __name__ == "__main__":
    main()
