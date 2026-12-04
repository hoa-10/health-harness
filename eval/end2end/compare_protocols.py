"""Paired comparison of loop protocols (eval_e2e.py --protocol ...) on the same questions.

    python eval/end2end/compare_protocols.py step4_strong_legacy.jsonl step4_strong_reasoning_only.jsonl \
        step4_strong_verify_only.jsonl step4_strong_full.jsonl [--noise step1_baseline_current.jsonl]

The first file is the reference. For every other file, only the questions present in both are compared:
  - accuracy, unanswered runs, and runs that hit a budget / timeout (non-convergence);
  - fixes (wrong in the reference, right here), regressions (right -> wrong), net, and an exact two-sided
    sign test on the discordant pairs (McNemar) - a change is only evidence when it beats the noise;
  - cost per question: LLM calls, tool calls, total tokens, seconds;
  - verification behaviour: rounds, status counts, questions repaired, accuracy on repaired questions.
--noise names a second run of the reference protocol: the flips between two identical runs are the noise
floor that any protocol difference must exceed (runs are sampled at temperature > 0).
Writes <first file stem>_comparison.txt.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results" / "wearableqa"
STOPPED = ("budget", "timeout", "time budget", "exhausted")


def load(name: str) -> dict[str, dict]:
    path = Path(name) if Path(name).exists() else RESULTS / name
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("mode", "harness") == "harness":
            rows[r["id"]] = r   # the newest line for a question wins
    return rows


def sign_test(fixes: int, regressions: int) -> float:
    """Exact two-sided binomial p-value for fixes vs regressions (McNemar on discordant pairs)."""
    n, k = fixes + regressions, min(fixes, regressions)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def flips(ref: dict[str, dict], other: dict[str, dict]) -> tuple[int, int, int]:
    common = ref.keys() & other.keys()
    fixes = sum(not ref[q].get("correct") and bool(other[q].get("correct")) for q in common)
    regressions = sum(bool(ref[q].get("correct")) and not other[q].get("correct") for q in common)
    return len(common), fixes, regressions


def stats(rows: list[dict]) -> dict:
    n = len(rows) or 1
    mean = lambda f: sum(f(r) for r in rows) / n
    stopped = sum(any(s in (r.get("failure") or "").lower() for s in STOPPED) for r in rows)
    verifications = [v for r in rows for v in (r.get("verifications") or [])]
    repaired = [r for r in rows if sum(1 for v in (r.get("verifications") or []) if v.get("status") == "revise")
                and len(r.get("verifications") or []) > 1]
    return {
        "n": len(rows),
        "accuracy": mean(lambda r: bool(r.get("correct"))),
        "unanswered": sum(r.get("choice") is None for r in rows),
        "stopped": stopped,
        "llm_calls": mean(lambda r: r.get("llm_calls") or 0),
        "tools": mean(lambda r: len(r.get("tools") or [])),
        "tokens": mean(lambda r: (r.get("usage") or {}).get("total_tokens") or 0),
        "seconds": mean(lambda r: r.get("seconds") or 0),
        "verification_rounds": len(verifications) / n,
        "verification_status": dict(Counter(v.get("status") for v in verifications)),
        "repaired": len(repaired),
        "repaired_correct": sum(bool(r.get("correct")) for r in repaired),
    }


def report(files: list[str], noise: str | None) -> str:
    runs = [(Path(f).stem, load(f)) for f in files]
    ref_name, ref = runs[0]
    out = [f"Reference: {ref_name} ({len(ref)} questions)", ""]
    head = (f"{'protocol':34}{'n':>4}{'acc':>8}{'unans':>7}{'stop':>6}{'calls':>7}{'tools':>7}"
            f"{'tokens':>9}{'sec':>7}{'fix':>5}{'regr':>6}{'net':>5}{'p':>7}")
    out.append(head)
    for name, rows in runs:
        common = ref.keys() & rows.keys()
        s = stats([rows[q] for q in common])
        _, fixes, regressions = flips(ref, rows)
        out.append(f"{name:34}{s['n']:>4}{s['accuracy']:>8.1%}{s['unanswered']:>7}{s['stopped']:>6}"
                   f"{s['llm_calls']:>7.1f}{s['tools']:>7.1f}{s['tokens']:>9.0f}{s['seconds']:>7.1f}"
                   + (f"{'-':>5}{'-':>6}{'-':>5}{'-':>7}" if name == ref_name else
                      f"{fixes:>5}{regressions:>6}{fixes - regressions:>+5}{sign_test(fixes, regressions):>7.2f}"))
    if noise:
        n, fixes, regressions = flips(ref, load(noise))
        out += ["", f"Noise floor: a repeat run of the reference ({Path(noise).stem}) flips {fixes + regressions} of {n} "
                    f"questions ({fixes} wrong->right, {regressions} right->wrong) with no change at all."]
    verifying = [(name, stats(list(rows.values()))) for name, rows in runs if any(r.get("verifications") for r in rows.values())]
    if verifying:
        out += ["", "Verification:"]
        for name, s in verifying:
            out.append(f"   {name:31} {s['verification_rounds']:.2f} rounds/question, statuses {s['verification_status']}, "
                       f"repaired {s['repaired']} questions ({s['repaired_correct']} right after repair)")
    out += ["", "fix / regr = questions wrong / right in the reference that this protocol gets right / wrong; "
                "p = exact sign test on fix vs regr (small samples rarely reach p < 0.05)."]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="result files; the first is the reference")
    ap.add_argument("--noise", help="a repeat run of the reference protocol, to measure run-to-run flips")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    text = report(args.files, args.noise)
    first = Path(args.files[0])
    target = (first if first.exists() else RESULTS / first).with_name(first.stem + "_comparison.txt")
    target.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
