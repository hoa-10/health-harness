"""Checks data/sensorqa_mc.jsonl against the ExtraSensory labels, independently of build_mc.py's option code.

    .venv/Scripts/python eval/sensorqa/verify_mc.py [--show N]

1. Every question: the correct option holds on the data, every other option is false on it (per kind, below).
2. Bias: correct letters per kind, the correct option's length rank, and the score of answer-blind strategies
   (always A, the longest option, the middle value, the label named first in the question) next to chance.
3. --show N prints N random questions with their data values for reading by hand.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_labels as C  # noqa: E402
from build_mc import DISPLAY, OUT  # noqa: E402  (display names only, to read the options back)
from sensorqa_data import LABELS, SENSORQA_DIR, chart, episodes, mentioned_labels, minutes, window  # noqa: E402

LABEL_OF = {v.lower(): k for k, v in DISPLAY.items()}


_cache: dict[str, list] = {}


def record(row: dict) -> dict:
    if row["split"] not in _cache:
        _cache[row["split"]] = json.loads(
            (SENSORQA_DIR / f"overall_sensorqa_dataset_{row['split']}_em.json").read_text(encoding="utf-8"))
    return _cache[row["split"]][row["source_index"]]


def problems(row: dict) -> list[str]:
    """What is wrong with one question ([] = the correct option alone holds on the data)."""
    rec, kind = record(row), row["kind"]
    opts, gold = row["options"], row["options"][row["answer"]]
    wrong = [o for k, o in opts.items() if k != row["answer"]]
    issues = []
    if len(set(opts.values())) != len(opts):
        issues.append("duplicate options")
    c = chart(rec)
    whole = window(rec)
    df, _, _ = C.question_window(rec["question"], c, whole)
    if kind == "yes_no" and len(opts) == 8:   # "did I X?" with how long: exactly the bin holding the minutes
        label = mentioned_labels(rec["question"], c["topic"])[0]
        m = minutes(df, label)
        bins = {"No": (0, 1), "Yes, under 15 minutes": (1, 15), "Yes, 15 minutes to 1 hour": (15, 60),
                "Yes, 1 to 2 hours": (60, 120), "Yes, 2 to 4 hours": (120, 240), "Yes, 4 to 8 hours": (240, 480),
                "Yes, 8 to 16 hours": (480, 960), "Yes, over 16 hours": (960, 10 ** 9)}
        holding = [o for o in opts.values() if bins[o][0] <= m < bins[o][1]]
        if holding != [gold]:
            issues.append(f"{m} min falls in {holding}, not {gold}")
        if (m > 0) != (rec["answer"][0].strip().lower() == "yes"):
            issues.append("SensorQA's yes/no disagrees with the minutes")
        return issues
    if kind == "yes_no" or set(opts.values()) == {"Yes", "No"}:
        k, ok = C.check(rec)
        if not ok or gold.lower() != rec["answer"][0].strip().lower():
            issues.append("yes/no answer not confirmed by the labels")
        return issues

    if kind == "compare":   # "<label>, by about <difference>": the right label, and the difference nearest the data
        parse = lambda o: (LABEL_OF[o.split(", by about ")[0].lower()], C.to_minutes(o.split(", by about ")[1]))  # noqa: E731
        g, gd = parse(gold)
        other = next(l for l, _ in map(parse, wrong) if l != g)
        diff = minutes(df, g) - minutes(df, other)
        if diff <= 0:
            issues.append(f"{g} {minutes(df, g)} min not more than {other} {minutes(df, other)} min")
        ratio = lambda v: max(v, diff) / max(min(v, diff), 0.5)  # noqa: E731
        if ratio(gd) > 1.1 and abs(gd - diff) > 8:
            issues.append(f"correct difference {gd} min vs data {diff}")
        for o in wrong:
            l, d = parse(o)
            if l == g and (ratio(d) < 1.2 or ratio(d) <= ratio(gd)):
                issues.append(f"distractor {o} too close to the data difference {diff} min")
        return issues

    if kind in ("duration", "longest"):
        label = mentioned_labels(rec["question"], c["topic"])[0]
        if kind == "longest":
            truth = max((e - s).total_seconds() / 60 + 1 for s, e in episodes(df, label))
        else:
            truth = minutes(df, label)
        g = C.to_minutes(gold)
        ratio = lambda v: max(v, truth) / max(min(v, truth), 0.5)  # noqa: E731
        if ratio(g) > 1.1 and abs(g - truth) > 8:
            issues.append(f"correct {g} min vs data {truth}")
        for o in wrong:
            if ratio(C.to_minutes(o)) < 1.2 or ratio(C.to_minutes(o)) <= ratio(g):
                issues.append(f"distractor {o} too close to data {truth} min")
        return issues

    if kind == "first_last_time":
        label = mentioned_labels(rec["question"], c["topic"])[0]
        runs = episodes(df, label)
        early = re.search(r"\b(earliest|first|start|begin|began)\b", rec["question"], re.I)
        truths = [runs[0][0]] if early else [runs[-1][0], runs[-1][1]]
        truths = [t.hour * 60 + t.minute for t in truths]
        if not any(abs(C.to_clock(gold) - t) <= 30 for t in truths):
            issues.append(f"correct {gold} not within 30 min of {truths}")
        for o in wrong:
            if any(abs(C.to_clock(o) - t) < 55 for t in truths):
                issues.append(f"distractor {o} within an hour of a correct time")
        return issues

    if kind == "doing_at":
        at = C.to_clock(rec["question"])
        day = C.narrow(whole, C.CLOCK.sub("", rec["question"]), c["scope"])
        t = C.minute_of_day(day["time"])
        if minutes(day[(t - at).abs() <= 5], LABEL_OF[gold.lower()]) == 0:
            issues.append(f"{gold} not reported at the asked time")
        for o in wrong:
            if minutes(day[(t - at).abs() <= 30], LABEL_OF[o.lower()]) > 0:
                issues.append(f"distractor {o} reported within 30 min of the asked time")
        return issues

    # the question is about the chart's labels (or those it names): the correct one must lead them and the options
    named = mentioned_labels(rec["question"], c["topic"])
    pool = set(named if len(named) >= 2 else C.TOPIC_LABELS.get(c["topic"], ()))

    if kind == "first_last":
        first = re.search(r"\bfirst\b", rec["question"], re.I) is not None
        edge = {l: (df.loc[df[l] == 1, "time"].min() if first else df.loc[df[l] == 1, "time"].max())
                for l in LABELS if minutes(df, l)}
        g = edge.get(LABEL_OF[gold.lower()])
        rivals = [edge[l] for l in pool | {LABEL_OF[o.lower()] for o in opts.values()} if l in edge]
        best = min(rivals) if first else max(rivals)
        if g is None or abs((g - best).total_seconds()) > 60:
            issues.append(f"{gold} is not the {'first' if first else 'last'} label")
        for o in wrong:
            e = edge.get(LABEL_OF[o.lower()])
            if e is not None and abs((e - g).total_seconds()) < 1800:
                issues.append(f"distractor {o} within 30 min of the correct one")
        return issues

    if kind == "top_label":
        names = lambda o: [LABEL_OF[p.strip().lower()] for p in re.split(r" and ", o, flags=re.I)]  # noqa: E731
        mins = {l: minutes(df, l) for l in LABELS}
        gold_set = names(gold)
        if len(gold_set) == 1:
            if mins[gold_set[0]] < max(mins[l] for l in pool | {names(o)[0] for o in opts.values()}):
                issues.append(f"{gold} is not the top label of the chart and the options")
            for o in wrong:
                if mins[names(o)[0]] > 0.8 * mins[gold_set[0]]:
                    issues.append(f"distractor {o} has more than 80% of the correct minutes")
        else:
            top = sorted(C.TOPIC_LABELS.get(c["topic"], ()), key=mins.get, reverse=True)[:2]
            if set(gold_set) != set(top):
                issues.append(f"{gold} is not the top two {top}")
            for o in wrong:
                if set(names(o)) == set(top):
                    issues.append(f"distractor {o} is the top two")
        return issues
    return [f"unknown kind {kind}"]


def main() -> None:
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = {r["id"]: p for r in rows if (p := problems(r))}
    print(f"{len(rows)} questions; {len(bad)} with a problem")
    for qid, p in list(bad.items())[:20]:
        print("  ", qid, p)

    print("\ncorrect letter by kind:")
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        print(f"  {kind:16s} n={len(rs):4d}  {dict(sorted(Counter(r['answer'] for r in rs).items()))}")
    print("  all", dict(sorted(Counter(r["answer"] for r in rows).items())))

    # answer-blind strategies
    chance = sum(1 / len(r["options"]) for r in rows) / len(rows)
    def score(pick) -> float:
        return sum(pick(r) == r["answer"] for r in rows) / len(rows)
    longest = lambda r: max(r["options"], key=lambda k: (len(r["options"][k]), k))  # noqa: E731
    def first_named(r):
        q = r["raw_question"].lower()
        pos = {k: q.find(o.lower().split()[-1]) for k, o in r["options"].items()}
        pos = {k: p for k, p in pos.items() if p >= 0}
        return min(pos, key=pos.get) if pos else "A"
    print(f"\nanswer-blind: chance {chance:.1%} | always A {score(lambda r: 'A'):.1%} | "
          f"longest option {score(longest):.1%} | always B {score(lambda r: 'B'):.1%} | "
          f"always C {score(lambda r: 'C' if 'C' in r['options'] else 'B'):.1%} | "
          f"label named first in the question {score(first_named):.1%}")
    gl = Counter()
    for r in rows:
        lens = sorted(r["options"].values(), key=len)
        gl["longest" if len(r["options"][r["answer"]]) == len(lens[-1]) else
           "shortest" if len(r["options"][r["answer"]]) == len(lens[0]) else "middle"] += 1
    print("correct option's length:", dict(gl))

    if "--show" in sys.argv:
        n = int(sys.argv[sys.argv.index("--show") + 1])
        for r in random.Random(1).sample(rows, n):
            print(f"\n[{r['id']} {r['kind']}] {r['raw_question']}  (SensorQA: {r['sensorqa_answer']})")
            for k, o in r["options"].items():
                print(f"   {'*' if k == r['answer'] else ' '} {k}. {o}")
            print("   data:", json.dumps(r["evidence"], default=str)[:300])


if __name__ == "__main__":
    main()
