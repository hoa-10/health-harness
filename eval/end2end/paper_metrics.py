"""Score end-to-end results the way the WearableQA paper reports models, plus the harness's own metrics.

    uv run --no-project --python 3.13 --with pyarrow python eval/end2end/paper_metrics.py \
        results_qwen27b_v3.jsonl [results_qwen27b_v2.jsonl ...] [--mode harness]

Paper metrics (per results file):
  - accuracy with a 95% Wilson interval (chance = 10%), overall, by reasoning group (data / health),
    by signal complexity (single / cross) and per question type;
  - unparsable answers counted as wrong;
  - positional bias: the share of the most-chosen letter (the paper reports it for direct answers).
Because the sample is stratified (equal questions per type) while the paper scores all 4,084 questions,
a type-weighted estimate re-weights each type's accuracy by its share of the full set (95% interval by
bootstrap within types); that is the number to set beside the paper's table.
Harness metrics: accuracy and time per tier, LLM calls, unanswered runs and their causes.
Writes <results>_paper_report.txt next to each results file.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
DATA = ROOT / "data" / "wearableqa_test.parquet"

# WearableQA paper, chain-of-thought accuracy (%): Data, Health, Single, Cross, Avg
PAPER = {
    "Gemini 3.1 Pro": (75.4, 67.8, 72.4, 73.2, 72.9),
    "Claude Opus 4.6": (57.1, 66.3, 64.9, 56.8, 60.2),
    "Claude Sonnet 4": (47.1, 65.2, 59.8, 48.5, 53.2),
    "GPT-5.4": (45.0, 63.5, 59.1, 45.7, 51.2),
    "Gemini 2.5 Pro": (47.5, 56.8, 58.1, 45.3, 50.6),
    "Gemma-4-26B-A4B": (33.8, 59.8, 41.0, 43.5, 42.5),
    "GPT-4o": (25.3, 53.5, 32.3, 36.4, 34.7),
    "Mistral-Small-3.1": (20.0, 47.9, 27.9, 30.3, 29.3),
    "Llama-3.3-70B": (23.5, 40.7, 28.8, 29.5, 29.2),
    "Gemma-3-27B": (19.0, 40.7, 27.1, 25.6, 26.2),
    "Gemma-3-12B": (17.0, 39.9, 20.6, 27.4, 24.6),
    "Llama-3.1-8B": (17.4, 36.8, 21.2, 25.7, 23.8),
}
PAPER_TOOL = "GPT-5.4 + Python tool: 71.3% overall (no breakdown published)"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def acc(rows: list[dict]) -> str:
    k, n = sum(r["correct"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return f"{k:>3}/{n:<3} {k / max(n, 1):6.1%}  [{lo:.1%}-{hi:.1%}]"


def weighted(rows: list[dict], weights: dict[str, float], key=lambda r: True, boot: int = 2000) -> str:
    """Accuracy re-weighted by each question type's share of the full dataset (within the rows
    selected by `key`), with a bootstrap 95% interval (resampling within types)."""
    by_type: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        if key(r):
            by_type[r["category"]].append(int(r["correct"]))
    types = [t for t in by_type if weights.get(t)]
    if not types:
        return "n/a"
    total = sum(weights[t] for t in types)

    def est(sample: dict[str, list[int]]) -> float:
        return sum(weights[t] / total * (sum(sample[t]) / len(sample[t])) for t in types)

    point = est(by_type)
    rng = random.Random(0)
    draws = sorted(est({t: rng.choices(by_type[t], k=len(by_type[t])) for t in types}) for _ in range(boot))
    return f"{point:6.1%}  [{draws[int(0.025 * boot)]:.1%}-{draws[int(0.975 * boot)]:.1%}]"


def report(path: Path, mode: str, weights: dict[str, float], group_of: dict[str, tuple[str, str]]) -> str:
    rows: dict[tuple[str, str], dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[(r["id"], r["mode"])] = r   # the newest line for a question wins
    rs = [r for (_, m), r in rows.items() if m == mode]
    if not rs:
        return f"{path.name}: no '{mode}' rows"
    model = Counter(r.get("model", "?") for r in rs).most_common(1)[0][0]
    router = dict(Counter(str(r.get("router")) for r in rs))
    out = [f"=== {path.name}  ({mode}, model {model}, router {router})", ""]

    out.append("1. Accuracy as in the paper (95% Wilson interval; chance 10%)")
    out.append(f"   overall (stratified sample)  {acc(rs)}")
    out.append(f"   overall, type-weighted to the full dataset  {weighted(rs, weights)}")
    for label, key in (("reasoning group", "reasoning_group"), ("signal", "signal")):
        out.append(f"   by {label}:")
        for g in sorted({r[key] for r in rs}):
            sel = [r for r in rs if r[key] == g]
            out.append(f"     {g:8} {acc(sel)}   type-weighted {weighted(rs, weights, lambda r, g=g, key=key: r[key] == g)}")
    out.append("   per question type:")
    for c in sorted({r["category"] for r in rs}, key=lambda c: -sum(r["correct"] for r in rs if r["category"] == c)
                    / sum(1 for r in rs if r["category"] == c)):
        sel = [r for r in rs if r["category"] == c]
        out.append(f"     {c:26} {acc(sel)}   ({'/'.join(group_of.get(c, ('?', '?')))})")

    chosen = Counter(r.get("choice") for r in rs)
    unparsed = chosen.pop(None, 0)
    top, top_n = chosen.most_common(1)[0] if chosen else ("-", 0)
    gold = Counter(r["truth"] for r in rs)
    out += ["", "2. Answer behaviour",
            f"   unparsable / no answer: {unparsed}/{len(rs)} ({unparsed / len(rs):.1%}), counted wrong",
            f"   positional bias: most chosen letter {top} = {top_n / max(sum(chosen.values()), 1):.1%} of answers "
            f"(uniform would be 10%; gold's most common letter is {gold.most_common(1)[0][1] / len(rs):.1%})",
            f"   letters chosen: {dict(sorted(chosen.items()))}"]

    if mode == "harness":
        out += ["", "3. Harness (not in the paper)"]
        for t in ("easy", "medium", "hard"):
            sel = [r for r in rs if r.get("tier") == t]
            if sel:
                secs = sorted(r["seconds"] for r in sel)
                calls = [r.get("llm_calls") or 0 for r in sel]
                out.append(f"   {t:7} {acc(sel)}  median {secs[len(secs) // 2]:.0f}s/question, "
                           f"mean {sum(calls) / len(calls):.1f} LLM calls")
        fails = Counter((r.get("failure") or "")[:70] for r in rs if r.get("choice") is None)
        if fails:
            out.append("   unanswered: " + "; ".join(f"{n} x {f or 'no answer line'}" for f, n in fails.most_common(5)))
        out.append("   tier by reasoning group: "
                   + ", ".join(f"{g}->{t}: {n}" for (g, t), n in sorted(Counter((r['reasoning_group'], r.get('tier'))
                                                                                 for r in rs).items())))

    weighted_cells = [weighted(rs, weights, lambda r, g=g: r["reasoning_group"] == g).split()[0] for g in ("data", "health")] \
        + [weighted(rs, weights, lambda r, s=s: r["signal"] == s).split()[0] for s in ("single", "cross")] \
        + [weighted(rs, weights).split()[0]]
    out += ["", "4. Beside the paper's table (CoT accuracy %; ours type-weighted to the full dataset)",
            f"   {'model':22}{'Data':>8}{'Health':>8}{'Single':>8}{'Cross':>8}{'Avg':>8}",
            f"   {'>> ' + model[:19]:22}" + "".join(f"{c:>8}" for c in weighted_cells)]
    out += [f"   {m:22}" + "".join(f"{v:>7.1f}%" for v in vals) for m, vals in PAPER.items()]
    out += [f"   {PAPER_TOOL}", "",
            "Not reproducible here: the paper's direct-answer vs CoT gap, input-format ablations and the "
            "definitional/empirical and history-dependent subsets (their item lists are not in the released data)."]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="results file names inside eval/end2end (or paths)")
    ap.add_argument("--mode", default="harness")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import pyarrow.parquet as pq
    full = pq.read_table(DATA, columns=["category", "reasoning_group", "signal"]).to_pylist()
    counts = Counter(r["category"] for r in full)
    weights = {c: n / len(full) for c, n in counts.items()}
    group_of = {r["category"]: (r["reasoning_group"], r["signal"]) for r in full}
    for name in args.results:
        path = Path(name) if Path(name).exists() else HERE / name
        text = report(path, args.mode, weights, group_of)
        path.with_name(path.stem + "_paper_report.txt").write_text(text + "\n", encoding="utf-8")
        print(text, "\n")


if __name__ == "__main__":
    main()
