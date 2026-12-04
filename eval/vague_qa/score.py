"""Score a Vague-QA run (scripts/run_vague_qa.py) against the gold queries.

    uv run --no-project --python 3.13 --with pydantic python eval/vague_qa/score.py results/vague_qa/results.jsonl

The agent's final answer ends with METRIC:, DATE_RANGE: and Answer: lines (run_vague_qa.OUTPUT_FORMAT).
Per question, overall and per question type:
  1. answer       - the chosen letter is the gold one (no answer counts as wrong);
  2. metric       - the declared METRIC is the gold metric;
  3. time IoU     - best overlap (intersection / union of days) between the declared DATE_RANGE and any
                    accepted reading of the gold range; for a comparison the declared second range is matched to
                    the gold base and the score is the mean of the two;
  4. all correct  - answer right, metric right and the declared range(s) exactly an accepted reading (IoU = 1):
                    the agent understood the question and retrieved the right data.
From the tool log (what the agent actually ran):
  - op            - the computation the question needs was run on the gold metric with explicit dates: count with
                    the gold comparator and threshold, max / min (or summary / values) for "which day", an average
                    for level, comparison and trend questions (compare_ranges / trend_range count), the day itself
                    for a single-day question;
  - consistent    - a tool call on the declared metric covered exactly each declared range (what it said is what
                    it computed);
  - queried F1    - metrics passed to any tool vs the gold metric.
The gold fields are read from the item file, never from the run.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dsh_py.wearable import resolve_metric  # noqa: E402

ITEMS = ROOT / "data" / "vague_qa" / "all_users.jsonl"
METRIC_KEYS = ("metric", "metric_a", "metric_b", "target")
AVERAGES = {"mean", "median", "summary"}
DATED = ("query_metric", "compare_ranges", "trend_range")


def _metric(name) -> str | None:
    try:
        return resolve_metric(str(name))
    except ValueError:
        return None


def _d(x) -> date | None:
    try:
        return date.fromisoformat(str(x)[:10])
    except ValueError:
        return None


def queried_metrics(calls: list[dict]) -> set[str]:
    out = set()
    for c in calls:
        a = c.get("args") or {}
        names = [a[k] for k in METRIC_KEYS if k in a] + list(a.get("metrics") or []) + list(a.get("proxies") or [])
        out |= {m for m in map(_metric, names) if m}
    return out


def dated_calls(calls: list[dict], metric: str) -> list[dict]:
    """Calls of the date-range tools on `metric`, each with its range(s) as dates."""
    out = []
    for c in calls:
        a = c.get("args") or {}
        if c.get("name") not in DATED or _metric(a.get("metric", "")) != metric:
            continue
        s, e = _d(a.get("start_date")), _d(a.get("end_date"))
        if not (s and e):
            continue
        ranges = [(s, e)]
        if c["name"] == "compare_ranges" and (bs := _d(a.get("base_start_date"))) and (be := _d(a.get("base_end_date"))):
            ranges.append((bs, be))
        out.append({**a, "_tool": c["name"], "_ranges": ranges})
    return out


def iou(a: tuple[date, date], b: tuple[date, date]) -> float:
    inter = (min(a[1], b[1]) - max(a[0], b[0])).days + 1
    if inter <= 0:
        return 0.0
    return inter / ((max(a[1], b[1]) - min(a[0], b[0])).days + 1)


def best_iou(agent: list[tuple[date, date]], gold: list[list[str]]) -> float:
    golds = [(date.fromisoformat(s), date.fromisoformat(e)) for s, e in gold]
    return max((iou(a, g) for a in agent for g in golds), default=0.0)


def declared_ranges(run: dict) -> list[tuple[date, date]]:
    out = []
    for pair in run.get("declared_ranges") or []:
        s, e = (_d(x) for x in pair)
        if s and e and s <= e:
            out.append((s, e))
    return out


def time_iou(gold_query: dict, ranges: list[tuple[date, date]]) -> float:
    if not ranges:
        return 0.0
    if gold_query.get("base"):   # first declared range = the period asked about, second = the base
        return (best_iou(ranges[:1], gold_query["ranges"]) + best_iou(ranges[1:2], gold_query["base"])) / 2
    return best_iou(ranges[:1], gold_query["ranges"])


def op_match(item: dict, calls: list[dict]) -> bool:
    g = item["gold_query"]
    op = g["op"]
    if op == "count":
        cmp, thr = g["where"].split()
        return any(c.get("operation") == "count" and str(c.get("comparator", "")).startswith(cmp)
                   and c.get("threshold") is not None and abs(float(c["threshold"]) - float(thr)) < 1e-9 for c in calls)
    if op in ("argmax", "argmin"):
        want = "max" if op == "argmax" else "min"
        return any(c["_tool"] == "query_metric" and c.get("operation") in (want, "summary", "values") for c in calls)
    if op == "value":
        day = date.fromisoformat(g["ranges"][0][0])
        return any(s <= day <= e and (e - s).days < 92 for c in calls for s, e in c["_ranges"])
    return any(c["_tool"] in ("compare_ranges", "trend_range") or c.get("operation", "summary") in AVERAGES
               for c in calls)   # level, comparison, trend


def score(item: dict, run: dict) -> dict:
    g = item["gold_query"]
    calls = run.get("tool_calls") or []
    declared_metric = _metric(run.get("declared_metric") or "")
    ranges = declared_ranges(run)
    t = time_iou(g, ranges)
    correct = run.get("choice") == item["answer"]
    metric_ok = declared_metric == g["metric"]
    got = queried_metrics(calls)
    p = (1.0 if g["metric"] in got else 0.0) / len(got) if got else 0.0
    r = 1.0 if g["metric"] in got else 0.0
    gold_dated = dated_calls(calls, g["metric"])
    own_dated = dated_calls(calls, declared_metric) if declared_metric else []
    used = {rg for c in own_dated for rg in c["_ranges"]}
    return {"correct": correct, "answered": run.get("choice") is not None,
            "declared": bool(declared_metric and ranges),
            "metric": metric_ok, "time_iou": t, "time_exact": t >= 0.999,
            "all_correct": correct and metric_ok and t >= 0.999,
            "op_match": op_match(item, gold_dated) if gold_dated else False,
            "consistent": bool(ranges) and all(rg in used for rg in ranges),
            "queried_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "n_tools": len(calls)}


COLS = (("answer", "correct", "%"), ("metric", "metric", "%"), ("timeIoU", "time_iou", "f"),
        ("IoU=1", "time_exact", "%"), ("ALL", "all_correct", "%"), ("op", "op_match", "%"),
        ("consist", "consistent", "%"), ("declared", "declared", "%"), ("qF1", "queried_f1", "f"),
        ("tools", "n_tools", "n"))


def table(rows: list[dict], label: str) -> str:
    n = len(rows)
    if not n:
        return f"{label:10} -"
    cells = []
    for _, key, kind in COLS:
        v = sum(float(r[key]) for r in rows) / n
        cells.append(f"{v:>9.1%}" if kind == "%" else f"{v:>9.2f}" if kind == "f" else f"{v:>9.1f}")
    return f"{label:10}{n:>5}" + "".join(cells)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "eval" / "vague_qa" / "results.jsonl")
    gold = {i["id"]: i for i in map(json.loads, filter(str.strip, ITEMS.read_text(encoding="utf-8").splitlines()))}
    runs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            runs[r["id"]] = r   # the newest line for a question wins
    scored = [{**score(gold[i], r), "type": gold[i]["type"]} for i, r in runs.items()]
    out = [f"=== {path.name}: {len(scored)} of {len(gold)} questions",
           f"{'':10}{'n':>5}" + "".join(f"{c[0]:>9}" for c in COLS), table(scored, "all")]
    out += [table([s for s in scored if s["type"] == t], t) for t in ("value", "when", "count", "compare", "trend")]
    by = defaultdict(int)
    for s in scored:
        by[(s["metric"] and s["time_exact"], s["correct"])] += 1
    out += ["", "Understanding x answer (understood = declared metric right and range exactly an accepted reading):",
            f"   understood, right answer      {by[(True, True)]:>4}",
            f"   understood, wrong answer      {by[(True, False)]:>4}   (computation / option matching)",
            f"   misunderstood, right answer   {by[(False, True)]:>4}   (lucky, or the options gave it away)",
            f"   misunderstood, wrong answer   {by[(False, False)]:>4}   (wrong metric or period)"]
    tools = Counter(c["name"] for r in runs.values() for c in r.get("tool_calls") or [])
    out.append("Tools used: " + ", ".join(f"{k} {v}" for k, v in tools.most_common()))
    fails = Counter((r.get("failure") or "")[:80] for r in runs.values() if r.get("choice") is None)
    if fails:
        out.append("No answer: " + "; ".join(f"{n} x {f or 'no Answer line'}" for f, n in fails.most_common(5)))
    text = "\n".join(out)
    path.with_name(path.stem + "_score.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
