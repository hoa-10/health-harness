"""Do the SensorQA answers follow from the ExtraSensory labels? Recompute the checkable questions from the labels.

    .venv/Scripts/python eval/sensorqa/check_labels.py [val|train] [--list]

A question is checked when it names the chart topic's label(s) and matches one of these patterns; everything is
computed on the question's window (sensorqa_data.window), narrowed to a named day of the week on a weekly chart and
to a named part of the day (morning 5-12, afternoon 12-17, evening 17-21, night 21-5):
  compare   "more time X or Y"                      -> the label with more minutes
  yes_no    "did I X ...?" (Yes/No answer)          -> X reported at least once
  day_set   "which/what days (did I / did I not) X" -> the days of the week with (without) X, weekly charts
  day_most  "which day ... most/least X"            -> the day of the week with the most/least X minutes
  duration  "how long / how much time ... X"        -> X minutes: within 25% (or 10 min); "over/more than",
                                                       "less than/under" answers as inequalities
  count     "how many times ... X" / "how many days" -> X episodes (runs joined across gaps <= 5 min) / days with X
  doing_at  "what was I doing at HH:MM"             -> the answer's label is reported within 5 min of that time
An answer given as several pieces (["3 hours", " 59 minutes"]) is read both as alternatives and joined.
Not checked (kind 'unchecked'): vague ("a lot", "often", "usually"), comparative across sessions ("longest",
"first", "in one session", "interrupted"), negations other than the day_set one, and anything else.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sensorqa_data import DAYS, SENSORQA_DIR, TOPIC_LABELS, chart, episodes, mentioned_labels, minutes, window  # noqa: E402

NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split())}
PARTS = {"morning": (5, 12), "afternoon": (12, 17), "evening": (17, 21), "night": (21, 29)}
UNCHECKED = re.compile(r"\b(a lot|(?<!how )often|usually|typically|normally|most likely|average|longest|shortest|first|"
                       r"last time|last thing|start|end|begin|while|same time|consecutive|in one session|session|"
                       r"interrupt|instances?|percent|ratio|rounded|between|before|after|until|since|"
                       r"from \d|weekend|weekday|other than|away from|besides|except|anything|any other|"
                       r"compare|compared|than at|earliest|latest|highest|lowest|number of times|fewer|"
                       r"san diego|weekends?|yesterday|at least|beginning|never|middle of the night|"
                       r"the \d+(st|nd|rd|th)|last (walk|meal|time))\b", re.I)
# never checked: vague, habitual, exclusion or context the labels do not hold
HARD = re.compile(r"\b(a lot|(?<!how )often|usually|typically|normally|most likely|average|percent|ratio|rounded|"
                  r"other than|away from|besides|except|anything|any other|only|san diego|yesterday|"
                  r"the \d+(st|nd|rd|th)|interrupt|while|same time|same amount|equal|consecutive|weekends?|weekday|"
                  r"compare|compared|than at|middle of the night|in a row|without|nothing|"
                  r"wake|woke|go to sleep|went to sleep|bed)\b", re.I)
CLOCK = re.compile(r"(\d{1,2})(?::(\d\d))?\s*(am|pm|a\.m\.?|p\.m\.?)|(\d{1,2}):(\d\d)", re.I)
NEGATION = re.compile(r"\b(not|n't|never|no)\b|didn't|don't", re.I)


def to_minutes(text: str) -> float | None:
    text = text.lower().replace("half an hour", "30 minutes").replace("an hour", "1 hour")
    h = re.search(r"(\d+(?:\.\d+)?)\s*(hour|hr|h\b)", text)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(min|m\b)", text)
    if not h and not m:
        return None
    return (float(h.group(1)) * 60 if h else 0) + (float(m.group(1)) if m else 0)


def to_count(text: str) -> int | None:
    m = re.search(r"\d+", text)
    if m:
        return int(m.group())
    w = re.match(r"\s*([a-z]+)", text.lower())
    words = {**NUMBER_WORDS, "once": 1, "twice": 2, "thrice": 3, "never": 0, "none": 0}
    return words.get(w.group(1)) if w else None


def to_clock(text: str) -> int | None:
    """Minute of the day named by an answer or question ("7:12AM", "16:25PM", "9:30 p.m.", "19:00", "noon")."""
    if re.search(r"\bnoon\b", text, re.I):
        return 12 * 60
    if re.search(r"\bmidnight\b", text, re.I):
        return 0
    m = re.search(r"(\d{1,2})(?::(\d\d))?\s*(a\.?\s?m\.?|p\.?\s?m\.?)|(\d{1,2}):(\d\d)", text, re.I)
    if not m:
        return None
    if m.group(3):
        h = int(m.group(1))
        if h <= 12:
            h = h % 12 + (12 if m.group(3).lower().startswith("p") else 0)
        return h * 60 + int(m.group(2) or 0)
    return int(m.group(4)) * 60 + int(m.group(5))


def minute_of_day(t: pd.Series) -> pd.Series:
    return t.dt.hour * 60 + t.dt.minute


def with_numbers(text: str) -> str:
    """Number words as digits ("more than two hours" -> "more than 2 hours")."""
    return re.sub(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", lambda m: str(NUMBER_WORDS[m.group(1).lower()]),
                  text, flags=re.I)


def to_day(text: str) -> str | None:
    """A day of the week named or implied (a date) by an answer piece."""
    for d in DAYS:
        if re.search(rf"\b{d[:3]}", text, re.I):
            return d
    for fmt in ("%Y-%m-%d", "%m-%d-%Y"):
        try:
            return pd.to_datetime(text.strip(), format=fmt).day_name()
        except ValueError:
            pass
    return None


def readings(answers: list[str]) -> list[str]:
    """Each piece on its own, and all pieces joined (an answer split at its commas)."""
    pieces = [a.strip() for a in answers if a.strip()]
    return pieces + ([" ".join(pieces)] if len(pieces) > 1 else [])


def narrow(df: pd.DataFrame, q: str, scope: str) -> pd.DataFrame:
    """Restrict to a date or a day of the week named on a weekly chart and to a named part of the day."""
    date = re.search(r"\b(\d{1,2})-(\d{1,2})-(\d{4})\b|\b(\d{4})-(\d{2})-(\d{2})\b", q)
    if scope == "weekly" and date:
        y, mo, d = (date.group(3), date.group(1), date.group(2)) if date.group(3) else date.group(4, 5, 6)
        df = df[df["date"] == f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"]
    elif scope == "weekly":
        named = [d for d in DAYS if re.search(rf"\b{d}s?\b|\b{d[:3]}\b", q, re.I)]
        if len(named) == 1:
            df = df[df["weekday"] == named[0]]
    for part, (lo, hi) in PARTS.items():
        if re.search(rf"\b{part}\b", q, re.I):
            h = df["time"].dt.hour
            df = df[((h >= lo) & (h < hi)) | ((h + 24 >= lo) & (h + 24 < hi))]
    return df


def question_window(q: str, c: dict, whole: pd.DataFrame):
    """The minutes a question asks about: narrow() plus a "before/after <time>" or "between <time> and <time>"
    cut. Returns (minutes, cut match, span match)."""
    at_clock = r"(noon|midnight|\d{1,2}(?::\d\d)?\s*(?:a\.?m\.?|p\.?m\.?)|\d{1,2}:\d\d)"
    cut = re.search(rf"\b(before|after)\s+{at_clock}", q, re.I)
    span = re.search(rf"\bbetween\s+{at_clock}\s+and\s+{at_clock}", q, re.I)
    df = narrow(whole, CLOCK.sub("", q) if cut or span else q, c["scope"])
    t = minute_of_day(df["time"])
    if span:
        df = df[(t >= to_clock(span.group(1))) & (t < to_clock(span.group(2)))]
    elif cut:
        at = to_clock(cut.group(2))
        df = df[t < at] if cut.group(1).lower() == "before" else df[t > at]
    return df, cut, span


def check_more(q: str, answers: list[str], c: dict, whole: pd.DataFrame, labels: list[str]):
    """The second set of rules (ordering, top label, two-label comparisons, thresholds, longest stretch,
    before/after); None when none applies. Weekly charts are used only when the question names one day."""
    topic, said_labels = c["topic"], mentioned_labels(" ".join(answers), c["topic"])
    one_day = c["scope"] == "daily" or len([d for d in DAYS if re.search(rf"\b{d}s?\b", q, re.I)]) == 1
    df, cut, span = question_window(q, c, whole)
    if (cut or span) and len(labels) == 1 and one_day and re.search(r"how (long|much time)", q, re.I):
        gold = [g for g in (to_minutes(r) for r in readings(answers)) if g]
        got = minutes(df, labels[0])
        return ("duration", any(abs(got - g) <= max(0.25 * g, 10) for g in gold)) if gold else None
    if df.empty or re.search(r"\btimes?\b(?! (did|do|was|were|i))", q, re.I) and not re.search(r"what time", q, re.I):
        return None   # counts of occurrences are the count rule's

    # first/last thing done: the topic label reported earliest / latest
    m = re.search(r"\b(first|last)\b (thing|activity)|what did i do (first|last)|\b(first|last)\b,", q, re.I)
    if m and one_day and len(said_labels) == 1:
        which = (m.group(1) or m.group(3) or m.group(4)).lower()
        pool = labels if len(labels) >= 2 else [l for l in TOPIC_LABELS.get(topic, ()) if minutes(df, l) > 0]
        times = {l: df.loc[df[l] == 1, "time"] for l in pool if minutes(df, l) > 0}
        if not times:
            return None
        edge = {l: (t.min() if which == "first" else t.max()) for l, t in times.items()}
        best = min(edge.values()) if which == "first" else max(edge.values())
        return "first_last", said_labels[0] in {l for l, v in edge.items() if abs((v - best).total_seconds()) <= 60}

    # when a label first / last happened: its first reported minute; the start or the end of its last run.
    # Within 30 minutes: the answers are read off an hourly chart axis. Ending times ("stop", "leave") are not
    # checked: a day has several runs.
    if len(labels) == 1 and one_day and re.search(r"what time|\bwhen\b|\btime\b", q, re.I):
        early = re.search(r"\b(earliest|first|start|begin|began)\b", q, re.I)
        late = re.search(r"\b(latest|last)\b", q, re.I)
        ends = re.search(r"\b(end|ended|stop|finish|get out|leave|left|arrive)\b", q, re.I)
        gold = [g for g in (to_clock(a) for a in answers) if g is not None]
        runs = episodes(df, labels[0])
        if bool(early) != bool(late) and not ends and gold and runs:
            got = [runs[0][0]] if early else [runs[-1][0], runs[-1][1]]
            got = [x.hour * 60 + x.minute for x in got]
            return "first_last_time", any(abs(x - g) <= 30 for x in got for g in gold)
        return None

    # the label taking the most time, when the question names none (or several to choose from). Not "least"
    # (a label of a few minutes barely shows on a chart) nor "frequent" / "intervals" (a count, not time).
    if re.search(r"\bmost\b", q, re.I) and not re.search(
            r"\bdays?\b|\bdate\b|\bwhen\b|\btime of\b|frequent|interval|times done|\btimes\b", q, re.I) \
            and len(labels) != 1 and said_labels:
        pool = labels if len(labels) >= 2 else list(TOPIC_LABELS.get(topic, ()))
        mins = {l: minutes(df, l) for l in pool}
        k = 2 if re.search(r"\b(2|two) (activities|things)\b", q, re.I) else 1
        if not any(mins.values()) or len(said_labels) != k:
            return None   # several labels in a one-label answer: ambiguous
        top = sorted(mins, key=mins.get, reverse=True)[:k]
        return "top_label", set(said_labels) == set(top)

    # more of two named labels, however phrased
    if len(labels) == 2 and re.search(r"\bmore\b", q, re.I) and not re.search(r"more or less|than \d", q, re.I) \
            and len(said_labels) == 1 and said_labels[0] in labels:
        a, b = (minutes(df, l) for l in labels)
        return "compare", said_labels[0] == (labels[0] if a >= b else labels[1])

    # above / below a duration threshold
    if len(labels) == 1 and re.search(r"more or less than|more than|less than|over|under|longer than", q, re.I) \
            and not re.search(r"\b(stretch|session|in one|times?)\b|\bdays?\b", q, re.I):
        threshold = to_minutes(with_numbers(q))
        if threshold:
            a = answers[0].strip().lower()
            asked_more = bool(re.search(r"more than|over|longer than", q, re.I)) and "more or less" not in q.lower()
            if a in ("yes", "no") and "more or less" not in q.lower():
                claim_more = (a == "yes") == asked_more
            elif re.search(r"\b(more|over|longer)\b", a):
                claim_more = True
            elif re.search(r"\b(less|under|shorter)\b", a):
                claim_more = False
            else:
                return None
            got = minutes(df, labels[0])
            if abs(got - threshold) <= max(0.1 * threshold, 5):
                return None   # too close to the threshold to tell from a chart
            return "threshold", (got > threshold) == claim_more

    # the longest stretch of one label
    if len(labels) == 1 and re.search(r"\blongest\b", q, re.I) and re.search(r"how long|what (is|was) the longest", q, re.I):
        runs = episodes(df, labels[0])
        gold = [g for g in (to_minutes(r) for r in readings(answers)) if g]
        if runs and gold:
            got = max((b - a).total_seconds() / 60 + 1 for a, b in runs)
            return "longest", any(abs(got - g) <= max(0.25 * g, 10) for g in gold)
        return None

    yes_no = answers[0].strip().lower() in ("yes", "no")
    # yes/no with a before/after cut, or "ever" (any time)
    if (cut or span or re.search(r"\bever\b", q, re.I)) and len(labels) == 1 and yes_no \
            and not re.search(r"\b(most|least|more|less)\b", q, re.I):
        return "yes_no", (minutes(df, labels[0]) > 0) == (answers[0].strip().lower() == "yes")
    # "do I X more than I Y?": two labels, yes/no
    if len(labels) == 2 and yes_no and re.search(r"\bmore than\b", q, re.I) and not re.search(r"than \d", q, re.I):
        a, b = (minutes(df, l) for l in labels)
        return "compare", (a > b) == (answers[0].strip().lower() == "yes")
    return None


def check(rec: dict) -> tuple[str, bool | None]:
    """(kind, labels agree with the answer) or (kind, None) when not checkable."""
    q, answers = rec["question"], [a for a in rec["answer"] if a.strip()]
    c = chart(rec)
    whole = window(rec)
    if whole.empty:
        return "no_data", None
    labels = mentioned_labels(q, c["topic"])
    clock = CLOCK.search(q)
    m = re.search(r"\b(doing|did i do|was i)\b.*\bat\b", q, re.I)
    if clock and m and re.match(r"what", q, re.I):
        if clock.group(3):   # 12-hour clock ("10:05am", "22:00 pm" read as 22:00)
            h = int(clock.group(1)) % 12 + (12 if clock.group(3).lower().startswith("p") else 0)
            mins = int(clock.group(2) or 0)
        else:
            h, mins = int(clock.group(4)), int(clock.group(5))
        df = narrow(whole, CLOCK.sub("", q), c["scope"])
        t = df["time"].dt.hour * 60 + df["time"].dt.minute
        near = df[(t - (h * 60 + mins)).abs() <= 5]
        said = mentioned_labels(" ".join(answers), c["topic"])
        if near.empty or not said:
            return "doing_at?", None
        return "doing_at", any(minutes(near, s) > 0 for s in said)
    if HARD.search(q) or (c["scope"] == "daily" and re.search(r"\b(week|weekly|days)\b", q, re.I)):
        return "unchecked", None
    extra = check_more(q, answers, c, whole, labels)
    if extra:
        return extra
    if UNCHECKED.search(q) or clock:
        return "unchecked", None
    df = narrow(whole, q, c["scope"])
    if df.empty:
        return "no_data", None
    cmp = re.search(r"more time (.+?) or (.+?)(?:[?.]|$| on | in | during )", q, re.I)
    if cmp:
        x, y = mentioned_labels(cmp.group(1), c["topic"]), mentioned_labels(cmp.group(2), c["topic"])
        said = mentioned_labels(answers[0], c["topic"])
        if len(x) == 1 and len(y) == 1 and len(said) == 1:
            return "compare", (x[0] if minutes(df, x[0]) >= minutes(df, y[0]) else y[0]) == said[0]
        return "unchecked", None
    if len(labels) != 1:
        return "unchecked", None
    label = labels[0]
    negated = bool(NEGATION.search(q))
    if re.search(r"\b(which|what) (day|days)\b|\bon what days?\b|\bwhich days?\b", q, re.I) and c["scope"] == "weekly":
        if re.search(r"\b(most|least|more|less)\b", q, re.I) and not negated:
            per_day = df.groupby("weekday")[label].apply(lambda s: int((s == 1).sum()))
            pick = per_day.idxmax() if re.search(r"\b(most|more)\b", q, re.I) else per_day.idxmin()
            return "day_most", pick in {to_day(a) for a in answers}
        if re.search(r"\b(most|least|more|less)\b", q, re.I):
            return "unchecked", None
        days = [d for d in DAYS if d in set(df["weekday"])]
        got = {d for d in days if (minutes(df[df["weekday"] == d], label) > 0) != negated}
        return "day_set", got == {to_day(a) for a in answers} - {None}
    if negated:
        return "unchecked", None
    if answers[0].strip().lower() in ("yes", "no") and re.match(r"\s*(did|was|were|have|do|am|is)\b", q, re.I) \
            and not re.search(r"\b(most|least|more|less|longer|shorter)\b", q, re.I):
        said = answers[0].strip().lower() == "yes"
        if re.search(r"\b(twice|times|always|but|only|\d+[-/]\d+[-/]\d+)\b", q, re.I):
            return "unchecked", None
        if re.search(r"\b(every|each) day\b|\bdaily\b", q, re.I):
            return "yes_no", all(minutes(df[df["date"] == d], label) > 0 for d in df["date"].unique()) == said
        words = re.sub(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", lambda m: str(NUMBER_WORDS[m.group(1).lower()]),
                       q, flags=re.I)
        threshold = to_minutes(words)
        if threshold is not None:
            got = minutes(df, label)
            if re.search(r"\b(more than|over|at least|longer than)\b", q, re.I):
                return "yes_no", (got > threshold) == said
            if re.search(r"\b(less than|under|shorter than)\b", q, re.I):
                return "yes_no", (got < threshold) == said
            return "unchecked", None   # "did I sleep eight hours?": no threshold direction
        return "yes_no", (minutes(df, label) > 0) == said
    if re.search(r"how (long|much time)|how many (hours|minutes)", q, re.I):
        got, verdicts = minutes(df, label), []
        for text in readings(answers):
            gold = to_minutes(text)
            if gold is None:
                continue
            if re.search(r"\b(over|more than|at least|above)\b", text, re.I):
                verdicts.append(got > gold * 0.9)
            elif re.search(r"\b(less than|under|below|at most)\b", text, re.I):
                verdicts.append(got < gold * 1.1)
            else:
                verdicts.append(abs(got - gold) <= max(0.25 * gold, 10))
        return ("duration", any(verdicts)) if verdicts else ("unchecked", None)
    if re.search(r"how many days|how often", q, re.I) and re.search(r"\bdays?\b", " ".join(answers) + q, re.I):
        gold = to_count(answers[0])
        if gold is not None:
            return "count_days", sum(minutes(df[df["date"] == d], label) > 0 for d in df["date"].unique()) == gold
    if re.search(r"how many times|how often", q, re.I) and not re.search(r"\bdays?\b", " ".join(answers), re.I):
        gold = to_count(answers[0])
        if gold is not None:
            return "count", len(episodes(df, label)) == gold
    return "unchecked", None


def main() -> None:
    split = next((a for a in sys.argv[1:] if not a.startswith("-")), "val")
    qa = json.loads((SENSORQA_DIR / f"overall_sensorqa_dataset_{split}_em.json").read_text(encoding="utf-8"))
    res, wrong, rows = defaultdict(Counter), defaultdict(list), []
    for i, rec in enumerate(qa):
        try:
            kind, ok = check(rec)
        except FileNotFoundError:
            kind, ok = "no_file", None
        res[kind][ok] += 1
        rows.append({"index": i, "kind": kind, "labels_agree": ok})
        if ok is False:
            wrong[kind].append((rec["question"], rec["answer"], rec["images"][0].split("/")[-1]))
    print(f"SensorQA {split}: {len(qa)} questions")
    checked = agree = 0
    for kind, c in sorted(res.items(), key=lambda kv: -sum(kv[1].values())):
        n, tested = sum(c.values()), c[True] + c[False]
        checked, agree = checked + tested, agree + c[True]
        print(f"  {kind:10s} {n:5d}" + (f"   labels agree {c[True]}/{tested} = {c[True] / tested:.0%}" if tested else ""))
    print(f"  checked {checked}: labels agree {agree}/{checked} = {agree / max(checked, 1):.0%}")
    out = SENSORQA_DIR / f"label_check_{split}.jsonl"   # per question, by position in the split file
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"  per-question results: {out}")
    if "--list" in sys.argv:
        for kind, ex in wrong.items():
            print(f"\n  disagreements ({kind}):")
            for e in ex:
                print("   ", e)


if __name__ == "__main__":
    main()
