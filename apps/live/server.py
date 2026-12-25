"""HealthHarness live: two ESP32 boards send raw signals -> one row per minute is stored -> the user chats about it.

    python apps/live/server.py                       # http://127.0.0.1:8765, rows in a local SQLite file

POST /ingest (header X-Device-Key), 50 Hz batches of any length, t0_ms = Unix time of the first sample:
    {"board": "ppg", "t0_ms": 1766500000000, "pulse": [1379, ...]}
    {"board": "imu", "t0_ms": 1766500000000, "acc": [[x, y, z], ...],            # g
     "activity": ["sitting", "walking", ...], "fall": [0, 0, ...]}               # model outputs, spread evenly
POST /api/ask {"question": ...} and GET /api/latest: the chat page, open to anyone with the link.   GET /health: uptime ping.

Raw samples stay in memory only until their minute is computed; a restart loses at most the last few minutes.
Environment (or the repo's .env): DEVICE_KEY, LIVE_PROFILE (JSON: age, weight_kg, height_cm, sex),
LIVE_PROVIDER (deepseek | google | ...) with that provider's key, SUPABASE_URL + SUPABASE_KEY (else SQLite),
PUSHOVER_TOKEN + PUSHOVER_USER (alarm on a phone when a fall is detected; without them it is only logged),
UTC_OFFSET (hours, default 7), MAX_LATE_MIN (oldest accepted sample, default 10). See README.md.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
import warnings
from collections import Counter
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "data_processing")]
for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines() \
        if __name__ == "__main__" and (ROOT / ".env").exists() else []:
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip().upper(), v.strip().strip('"').strip("'"))

from dsh_py.live.data import COLUMNS, TIME_FORMAT, UNKNOWN, activity_seconds  # noqa: E402
from dsh_py.llm.providers import provider_by_name  # noqa: E402
from dsh_py.orchestration.planned import RunConfig  # noqa: E402
from dsh_py.runner import run_task  # noqa: E402

FS, N = 50, 3000                        # samples per second / per minute
TZ = timezone(timedelta(hours=float(os.environ.get("UTC_OFFSET", "7"))))
MAX_LATE_MIN = int(os.environ.get("MAX_LATE_MIN", "10"))
SETTLE_S = 20                           # wait this long after a minute ends for its last batches
CHAT_DAYS = 7
MAX_BODY = 2_000_000


def local(ts: float) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime(TIME_FORMAT)


# --- storage: (user, local time) -> row JSON ----------------------------------

class SqliteStore:
    def __init__(self, path: str) -> None:
        self.path = path
        with self._db() as db:
            db.execute("create table if not exists live_minutes (user_id text, time text, data text, "
                       "primary key (user_id, time))")

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def save(self, user: str, row: dict) -> None:
        with self._db() as db:
            db.execute("insert or replace into live_minutes values (?, ?, ?)", (user, row["time"], json.dumps(row)))

    def since(self, user: str, start: str) -> list[dict]:
        with self._db() as db:
            return [json.loads(x) for x, in db.execute(
                "select data from live_minutes where user_id = ? and time >= ? order by time", (user, start))]


class SupabaseStore:
    """The same table through Supabase's REST API (schema: supabase.sql). The key is the server-side secret key."""

    def __init__(self, url: str, key: str) -> None:
        self.http = httpx.Client(base_url=url.rstrip("/") + "/rest/v1", timeout=20,
                                 headers={"apikey": key, "Authorization": f"Bearer {key}"})

    def save(self, user: str, row: dict) -> None:
        self.http.post("/live_minutes", json={"user_id": user, "time": row["time"], "data": row},
                       headers={"Prefer": "resolution=merge-duplicates"}).raise_for_status()

    def since(self, user: str, start: str) -> list[dict]:
        out: list[dict] = []
        while True:                     # the API returns at most 1000 rows per request
            r = self.http.get("/live_minutes", params={"select": "data", "user_id": f"eq.{user}", "order": "time",
                                                       "time": f"gte.{start}", "limit": 1000, "offset": len(out)})
            r.raise_for_status()
            page = [x["data"] for x in r.json()]
            out += page
            if len(page) < 1000:
                return out


# --- raw samples -> minute rows -----------------------------------------------

def fill_short(x: np.ndarray, longest: int = 10) -> np.ndarray:
    """Interpolate gaps of up to `longest` samples (clock drift between batches); longer ones stay missing."""
    x = x.copy()
    bad = np.isnan(x)
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if 0 < a and b < len(x) and b - a <= longest:
            x[a:b] = np.interp(np.arange(a, b), [a - 1, b], [x[a - 1], x[b]])
    return x


def fall_alarm(t: float, http=httpx) -> bool:
    """Ring the carer's phone (Pushover emergency priority: repeats every 30 s until someone confirms, 30 min at most)."""
    token, user = os.environ.get("PUSHOVER_TOKEN"), os.environ.get("PUSHOVER_USER")
    at = datetime.fromtimestamp(t, TZ).strftime("%H:%M:%S")
    if not (token and user):
        print(f"[fall] {at}, nobody alerted: PUSHOVER_TOKEN and PUSHOVER_USER are not set", flush=True)
        return False
    for wait in (2, 5, 15, 0):
        try:
            http.post("https://api.pushover.net/1/messages.json", timeout=15, data={
                "token": token, "user": user, "priority": 2, "retry": 30, "expire": 1800, "sound": "siren",
                "title": "🔴 Có thể vừa bị ngã", "message": f"Thiết bị phát hiện ngã lúc {at}. Hãy gọi hoặc đến kiểm tra ngay."
            }).raise_for_status()
            print(f"[fall] {at}, alarm sent", flush=True)
            return True
        except httpx.HTTPError as e:
            print(f"[fall] alarm failed: {type(e).__name__}", flush=True)       # the error text may hold the token
            time.sleep(wait)
    return False


class Recorder:
    """Raw samples of the last minutes on a 50 Hz clock grid; every settled minute with new data becomes a row."""

    def __init__(self, store, user: str, profile: dict, alarm=fall_alarm) -> None:
        self.store, self.user, self.profile, self.alarm = store, user, profile, alarm
        self.last_fall = 0.0
        self.minutes: dict[int, dict[str, np.ndarray]] = {}     # Unix minute -> its samples
        self.dirty: set[int] = set()
        self.lock = threading.Lock()

    def add(self, batch: dict, now: float | None = None) -> int:
        now = time.time() if now is None else now
        t0 = float(batch["t0_ms"]) / 1000
        board = batch.get("board")
        if board not in ("ppg", "imu"):
            raise ValueError("board must be ppg or imu")
        x = np.asarray(batch["pulse"] if board == "ppg" else batch["acc"], float)
        if x.ndim != (1 if board == "ppg" else 2) or not len(x) or (board == "imu" and x.shape[1] != 3):
            raise ValueError("pulse must be a list of numbers, acc a list of [x, y, z]")
        if not (now - MAX_LATE_MIN * 60 <= t0 and t0 + len(x) / FS <= now + 60):
            raise ValueError(f"t0_ms is outside the last {MAX_LATE_MIN} minutes: check the board's clock (NTP)")
        idx = round(t0 * FS) + np.arange(len(x))
        spread = np.arange(len(x)) / len(x)                     # each label covers an equal part of the batch
        labels = {k: np.asarray(batch[k])[(spread * len(batch[k])).astype(int)]
                  for k in ("activity", "fall") if board == "imu" and batch.get(k)}
        with self.lock:
            for m in np.unique(idx // N):
                here = idx // N == m
                at = idx[here] % N
                buf = self.minutes.setdefault(int(m), {
                    "ppg": np.full(N, np.nan), "acc": np.full((N, 3), np.nan),
                    "activity": np.full(N, UNKNOWN, object), "fall": np.full(N, np.nan)})
                buf["ppg" if board == "ppg" else "acc"][at] = x[here]
                for k, values in labels.items():
                    buf[k][at] = values[here].astype(str if k == "activity" else float)
                self.dirty.add(int(m))
            fell = t0 + int(np.argmax(labels["fall"] > 0)) / FS if "fall" in labels and (labels["fall"] > 0).any() else 0
            ring = fell > self.last_fall + 30             # not again for a batch the board sends twice
            if ring:
                self.last_fall = fell
        if ring:
            threading.Thread(target=self.alarm, args=(fell,), daemon=True).start()
        return len(x)

    def compute(self, m: int) -> dict:
        import session as S          # NeuroKit2 is slow to import: not before the web server listens
        with self.lock:
            first = m
            while first - 1 in self.minutes and m - first < S.HRV_MIN - 1:
                first -= 1
            parts = [{k: v.copy() for k, v in self.minutes[i].items()} for i in range(first, m + 1)]
        ppg = fill_short(np.concatenate([p["ppg"] for p in parts]))
        acc = np.column_stack([fill_short(c) for c in np.concatenate([p["acc"] for p in parts]).T])
        fall = np.concatenate([p["fall"] for p in parts])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            row = S.minute_rows(ppg, FS, acc, FS, S.profile_block(**self.profile),
                                activity=np.concatenate([p["activity"] for p in parts]),
                                fall=np.nan_to_num(fall) if not np.isnan(fall[-N:]).all() else None)[-1]
        row["time"] = local(m * 60)
        return {k: (None if isinstance(v, (float, np.floating)) and math.isnan(v)
                    else round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}

    def step(self, now: float | None = None) -> int:
        """Compute and store every settled minute with new data."""
        now = time.time() if now is None else now
        with self.lock:
            ready = sorted(m for m in self.dirty if (m + 1) * 60 + SETTLE_S <= now)
            for m in [m for m in self.minutes if (m + 1) * 60 < now - (MAX_LATE_MIN + 7) * 60 and m not in self.dirty]:
                del self.minutes[m]
        for m in ready:
            with self.lock:
                self.dirty.discard(m)          # a batch arriving while it is computed marks it again
            try:
                self.store.save(self.user, self.compute(m))
            except httpx.HTTPError as e:       # storage unreachable: keep the samples and try again
                print(f"[store] {type(e).__name__}: {e}", flush=True)
                with self.lock:
                    self.dirty.add(m)
                break
        return len(ready)

    def run(self) -> None:
        while True:
            try:
                self.step()
            except Exception:  # noqa: BLE001 - one bad minute must not stop the recorder
                traceback.print_exc()
            time.sleep(5)


# --- chat ---------------------------------------------------------------------

OUTPUT_FORMAT = """The user reads your reply on a phone and has no medical or technical background: numbers alone mean nothing to them. Write everything, the caption included, in {language}, in free Markdown, as a knowledgeable friend would.

When the user reports symptoms that can be an emergency (such as chest pain, trouble breathing, fainting), first tell them to get medical help now{emergency}; only then, briefly, what the data shows, and never as a reason to wait.

Otherwise this order reads best; a simple question needs only the first line:
- one plain sentence that answers the question, in **bold**, opened by a sign: \U0001F7E2 fine, \U0001F7E1 worth watching, \U0001F534 needs checking (e.g. a detected fall), \u26AA the data cannot tell;
- two or three bullets of one short sentence each: what it means first, then at most one rounded figure in brackets, with something familiar to compare it to. Leave the rest out: the app shows the measurements separately;
- one small thing they can do, opened by \U0001F4A1, when there is a useful one.
Say everything in everyday words: no abbreviations, column ids or tool names (say how relaxed the body is, how hard the heart works, how much they moved).

The records may cover only minutes or hours. Work with what is there: compare moments and activities within it, use your own knowledge of the body to say what the values suggest, and let your wording show how sure you are. Do not diagnose.

End with these lines, which the app turns into a chart under your text:
CHART: <the column id that best shows your answer, or two if both are needed, e.g. hr_mean; or none when a picture adds nothing>
VIEW: <time: how it changed | compare: its average in each activity | share: how long each activity lasted, for questions about duration>
CAPTION: <one short plain sentence: what to notice in the chart>
TIME_RANGE: <YYYY-MM-DD HH:MM> to <YYYY-MM-DD HH:MM>"""
_ENGLISH = re.compile(r"(?i)\b(the|is|my|what|how|did|was|were|are|does|have)\b")
_CHART = re.compile(r"(?im)^\W*CHART\W*:\W*(.*?)\W*$")
_RANGE = re.compile(r"(?im)^\W*TIME_RANGE\W*:\W*(\d{4}-\d\d-\d\d \d\d:\d\d)\W*(?:to|-|–)\W*(\d{4}-\d\d-\d\d \d\d:\d\d).*$")
_VIEW = re.compile(r"(?im)^\W*VIEW\W*:\W*(\w*).*$")
_CAPTION = re.compile(r"(?im)^\W*CAPTION\W*:[ *_`]*(.+?)[ *_`]*$")
CONFIG = RunConfig(lead_tools=(), force_plan=True, max_llm_calls=40, max_seconds=300)   # as in the paper: plan, delegate


def chart_data(rows: list[dict], columns: list[str], start: str, end: str) -> dict | None:
    """The chart's points, read from the stored rows (never from the model): at most ~240, equal time steps, None
    where nothing was measured."""
    rows = [r for r in rows if start <= r["time"] <= end]
    columns = [c for c in columns if any(r.get(c) is not None for r in rows)]
    if len(rows) < 2 or not columns:
        return None
    t0, t1 = (datetime.strptime(r["time"], TIME_FORMAT) for r in (rows[0], rows[-1]))
    step = max(1, math.ceil(((t1 - t0).total_seconds() / 60 + 1) / 240))
    groups: dict[int, list[dict]] = {}
    for r in rows:
        groups.setdefault(int((datetime.strptime(r["time"], TIME_FORMAT) - t0).total_seconds() // 60) // step, []).append(r)
    points = []
    for i in range(max(groups) + 1):
        g = groups.get(i, [])
        seconds: Counter = Counter()
        for r in g:
            for name, sec in activity_seconds(r.get("activity")):
                seconds[name] += sec
        point = {"time": (t0 + timedelta(minutes=i * step)).strftime(TIME_FORMAT),
                 "activity": seconds.most_common(1)[0][0] if seconds else None,
                 "fall": any(r.get("fall") == "yes" for r in g)}
        for c in columns:
            v = [r[c] for r in g if r.get(c) is not None]
            point[c] = round(sum(v) / len(v), 2) if v else None
        points.append(point)
    stats = []
    for c in columns:
        v = [r[c] for r in rows if r.get(c) is not None]
        stats.append({"id": c, "unit": COLUMNS[c][0], "mean": round(sum(v) / len(v), 1), "min": round(min(v), 1),
                      "max": round(max(v), 1), "minutes": len(v)})
    activities = []
    seconds = Counter()
    for r in rows:
        for name, sec in activity_seconds(r.get("activity")):
            seconds[name] += sec
    for name, sec in seconds.most_common():
        whole = [r for r in rows if [n for n, _ in activity_seconds(r.get("activity"))] == [name]]
        v = {c: [r[c] for r in whole if r.get(c) is not None] for c in columns}
        activities.append({"activity": name, "minutes": round(sec / 60, 1),
                           "mean": {c: round(sum(x) / len(x), 1) if x else None for c, x in v.items()}})
    return {"columns": stats, "points": points, "activities": activities, "minutes_per_point": step, "recorded_minutes": len(rows)}


def split_answer(text: str) -> tuple[str, list[str], tuple[str, str] | None, dict]:
    """The model's reply -> (text to show, chart columns, period, how to draw it)."""
    named, period = _CHART.findall(text), _RANGE.findall(text)
    columns = [c for c in re.findall(r"[a-z_]+", named[-1].lower()) if c in COLUMNS][:2] if named else []
    view, caption = _VIEW.findall(text), _CAPTION.findall(text)
    text = re.sub(r"(?im)^\W*(CHART|VIEW|CAPTION|TIME_RANGE)\W*:.*$", "", text)       # also when filled in wrongly
    return text.strip(), columns, period[-1] if period else None, {
        "view": view[-1].lower() if view and view[-1].lower() in ("compare", "share") else "time", "caption": caption[-1] if caption else ""}


def how(state) -> dict:
    agents = [{"agent": n.agent, "task": (n.question or "")[:400],
               "calls": [{"tool": s["call"], "args": s.get("args", "")} for s in n.trace if "call" in s]}
              for n in state.nodes.values()]
    return {"agents": agents, "llm_calls": state.budget.llm_calls}


def ask(question: str, store, user: str, profile: dict, provider, now: datetime | None = None) -> dict:
    now = now or datetime.now(TZ).replace(tzinfo=None)
    rows = store.since(user, (now - timedelta(days=CHAT_DAYS)).strftime(TIME_FORMAT))
    if not rows:
        return {"markdown": f"Chưa có dữ liệu nào trong {CHAT_DAYS} ngày gần đây. Hãy kiểm tra thiết bị đã bật và có WiFi."}
    english = question.isascii() and _ENGLISH.search(question)        # the app is Vietnamese, also typed without accents
    output_format = OUTPUT_FORMAT.format(language="English" if english else "Vietnamese",
                                         emergency="" if english else " (115 in Vietnam)")
    with tempfile.TemporaryDirectory() as work:
        res = asyncio.run(run_task(question, provider=provider, workspace=work, sandbox="read-only", now=now,
                                   config=CONFIG, output_format=output_format,
                                   data={"kind": "live", "profile": profile, "minutes": rows}))
    if not res.answer:
        raise RuntimeError(res.error or "no answer")
    text, columns, period, look = split_answer(res.answer)
    chart = chart_data(rows, columns, *period) if columns and period else None
    return {"markdown": text, "how": how(res.state),
            "chart": {**chart, **look} if chart else None}


# --- web server ---------------------------------------------------------------

def make_handler(store, recorder: Recorder, user: str, profile: dict, provider, device_key: str):
    asking = threading.Semaphore(2)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body, kind: str = "application/json") -> None:
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(data))),
                                ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def allowed(self, header: str, secret: str) -> bool:
            if hmac.compare_digest(unquote(self.headers.get(header, "")).encode(), secret.encode()):
                return True
            time.sleep(1)       # slows guessing
            self.reply(401, {"error": "wrong key"})
            return False

        def body(self) -> dict:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BODY:
                raise ValueError(f"body must be 1 to {MAX_BODY} bytes")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("body must be a JSON object")
            return data

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"ok": True})
            if self.path == "/api/latest":
                start = (datetime.now(TZ) - timedelta(days=1)).strftime(TIME_FORMAT)
                return self.reply(200, {"row": (store.since(user, start) or [None])[-1]})
            if self.path == "/":
                return self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            return self.reply(404, {"error": "not found"})

        def do_POST(self):
            try:
                if self.path == "/ingest":
                    if self.allowed("X-Device-Key", device_key):
                        self.reply(200, {"samples": recorder.add(self.body())})
                elif self.path == "/api/ask":
                    question = str(self.body()["question"]).strip()[:1000]
                    if not question:
                        raise ValueError("empty question")
                    with asking:
                        self.reply(200, ask(question, store, user, profile, provider))
                else:
                    self.reply(404, {"error": "not found"})
            except (ValueError, KeyError, TypeError, IndexError) as e:
                self.reply(400, {"error": f"{type(e).__name__}: {e}"})
            except Exception:  # noqa: BLE001 - details go to the log, not to the internet
                traceback.print_exc()
                self.reply(500, {"error": "Hệ thống chưa trả lời được, hãy thử lại sau ít phút."})

        def log_message(self, *a):
            pass

    return Handler


def main() -> None:
    env = os.environ.get
    public = "PORT" in os.environ                    # set by the cloud host
    if public and not (env("DEVICE_KEY") and env("LIVE_PROFILE")):
        sys.exit("DEVICE_KEY and LIVE_PROFILE must be set on a public server")
    profile = json.loads(env("LIVE_PROFILE") or '{"age": 22, "weight_kg": 65, "height_cm": 170, "sex": "male"}')
    store = SupabaseStore(env("SUPABASE_URL"), env("SUPABASE_KEY", "")) if env("SUPABASE_URL") \
        else SqliteStore(env("LIVE_DB", str(HERE / "live.db")))
    if public and isinstance(store, SqliteStore):
        print("warning: SUPABASE_URL is not set; rows are lost when this server restarts", flush=True)
    provider = provider_by_name(env("LIVE_PROVIDER", "deepseek"))
    recorder = Recorder(store, "me", profile)        # ponytail: one user; map device keys to users for more
    threading.Thread(target=recorder.run, daemon=True).start()
    host, port = ("0.0.0.0", int(env("PORT"))) if public else ("127.0.0.1", int(env("LIVE_PORT", "8765")))
    print(f"HealthHarness live on http://{host}:{port} ({type(store).__name__}, {provider.name})", flush=True)
    ThreadingHTTPServer((host, port), make_handler(store, recorder, "me", profile, provider,
                                                   env("DEVICE_KEY", "dev"))).serve_forever()


if __name__ == "__main__":
    main()
