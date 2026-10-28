"""Print each question of a user next to the raw data it is about, for a by-eye review.

It computes nothing: it shows the question, the options, the marked answer, and the user's daily values over
the range asked about (day by day up to 31 days, else month by month as mean / median / days recorded), plus
the comparison range. The reviewer recounts / recomputes by eye and asks: do the options give the answer
away, are the units right, would the answer survive a median, dropping today, or dropping an odd day?

    uv run --no-project --python 3.13 --with pandas python scripts/review_vague_qa.py 1
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WD = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]


def show(c: pd.DataFrame, metric: str, a: str, b: str, label: str) -> None:
    w = c.loc[a:b, metric]
    if len(pd.date_range(a, b)) <= 31:
        print(f"    {label} {metric} {a}..{b}: " + ", ".join(f"{d:%d/%m}={'—' if pd.isna(v) else f'{v:g}'}" for d, v in w.items()))
    else:
        mm = w.resample("MS").agg(["mean", "median", "count"])
        print(f"    {label} {metric} by month (mean/median, days): "
              + ", ".join(f"{d:%m/%y} {r['mean']:.1f}/{r['median']:.1f} n{int(r['count'])}" for d, r in mm.iterrows()))


def main(uid: int) -> None:
    c = pd.read_csv(ROOT / "data" / "wearable_users" / "daily_csv" / f"user_{uid:03d}.csv", parse_dates=["date"]).set_index("date")
    for it in map(json.loads, open(ROOT / "data" / "vague_qa" / f"user_{uid:03d}.jsonl", encoding="utf-8")):
        g = it["gold_query"]
        print(f"\n=== {it['id']} [{it['type']}] today {it['today']} ({WD[pd.Timestamp(it['today']).weekday()]}): {it['question']}")
        print("    " + " | ".join(f"{k}:{v}" for k, v in it["options"].items()))
        print(f"    ANSWER {it['answer']} = {it['options'][it['answer']]}   (query: {g['op']}{' ' + g['where'] if 'where' in g else ''})")
        a, b = g["ranges"][0]
        show(c, g["metric"], a, b, "range")
        if len(g["ranges"]) > 1:
            print(f"    other readings of the time phrase: {g['ranges'][1:]}")
        for ba, bb in g.get("base", [])[:1]:
            bw = c.loc[ba:bb, g["metric"]].dropna()
            print(f"    base {ba}..{bb}: mean {bw.mean():.2f} median {bw.median():.2f} days {len(bw)}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
