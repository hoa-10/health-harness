"""Vague-question sub-benchmark: hand-written questions, answers computed and checked by code.

An item is only {user_id, today, question, options}; the agent gets NO data and must fetch the
user's records itself (data/wearable_users/daily.parquet, days up to `today`). This script holds
the questions as written by hand (QUESTIONS), and for each one:

  1. resolves every reasonable reading of its time phrase ("last week" = the previous Mon-Sun or
     the last 7 days, "lately" = the last 7, 14 or 28 days, ...) into date ranges,
  2. computes the answer for each reading from the user's records (only days <= today),
  3. keeps the question only if every reading gives the same correct option, no wrong option is
     also true, and each range has >= 70% of its days recorded for the metric,
  4. writes the item with its gold query (metric, ranges, operation) for scoring the agent's retrieval.

A question that fails a check stops the build with the reason, so it can be rewritten.

    uv run --no-project --python 3.13 --with pyarrow --with pandas python scripts/build_vague_qa.py
"""

from __future__ import annotations

import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "data" / "wearable_users" / "daily.parquet"
OUT = ROOT / "data" / "vague_qa"
MIN_COVERAGE = 0.7
LETTERS = "ABCDEFGHIJ"

UNIT = {"steps": "bước", "sleep_duration": "giờ", "rhr": "bpm", "active_burn": "kcal", "exercise_hours": "giờ",
        "avg_stress_level": "điểm", "vo2max": "ml/kg/phút", "deep_percentage": "%", "hrv": "ms", "bed_time_std": "phút", "rem_percentage": "%"}


# --- time phrases -> every reasonable reading as (start, end), inclusive -------------------------

def month(y: int, m: int) -> tuple[date, date]:
    start = date(y, m, 1)
    return start, (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))


def readings(phrase: str, today: date) -> list[tuple[date, date]]:
    d = timedelta
    monday = today - d(days=today.weekday())
    last = lambda n, incl=True: (today - d(days=n - 1), today) if incl else (today - d(days=n), today - d(days=1))
    table = {
        "yesterday": [(today - d(days=1), today - d(days=1))],
        # "this week / this month" with or without today (today's record may be read as unfinished)
        "this_week": [(monday, today)] + ([(monday, today - d(days=1))] if today > monday else []),
        "last_week": [(monday - d(days=7), monday - d(days=1)), last(7, False), last(7)],
        "this_month": [(today.replace(day=1), today)] + ([(today.replace(day=1), today - d(days=1))] if today.day > 1 else []),
        "last_month": [month(today.year - (today.month == 1), (today.month - 2) % 12 + 1)],
        "lately": [last(7), last(14), last(28)],
        "past_months": [last(90), (date(*(lambda m: (today.year - (m <= 0), (m - 1) % 12 + 1))(today.month - 2), 1), today)],
    }
    if phrase in table:
        return table[phrase]
    if phrase.startswith("day:"):                     # day:2025-01-15
        x = date.fromisoformat(phrase[4:])
        return [(x, x)]
    if phrase.startswith("month:"):                   # month:2024-10
        y, m = map(int, phrase[6:].split("-"))
        return [month(y, m)]
    if phrase.startswith("range:"):                   # range:2025-01-01..2025-02-28 | 2025-01-01..2025-01-31
        return [tuple(date.fromisoformat(x) for x in r.split("..")) for r in phrase[6:].split("|")]
    raise ValueError(f"unknown time phrase {phrase!r}")


# --- the questions, written by hand --------------------------------------------------------------
# op: value (one day) | mean | argmax | argmin | count (where cmp thr) | compare (mean of `time` vs `base`, % change)
#     | trend (% change from the first to the last quarter of the period)
# options: "exact" (the day's value and nearby values) | "bins" (width `w`) | "dates" | "counts" | "pct" (% change bins)

QUESTIONS = [
    # ---------- user 1, today = Friday 2025-01-31 (stable period, all metrics recorded)
    dict(qid="u001_q01", user=1, today="2025-01-31", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u001_q02", user=1, today="2025-01-31", type="value", metric="sleep_duration", time="this_month", op="mean", options="bins", w=0.5,
         vi="Tháng này trung bình mỗi đêm tôi ngủ khoảng bao nhiêu tiếng?", en="This month, roughly how many hours did I sleep per night on average?"),
    dict(qid="u001_q03", user=1, today="2025-01-31", type="value", metric="rhr", time="day:2025-01-15", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm 15/1 là bao nhiêu?", en="What was my resting heart rate on January 15?"),
    dict(qid="u001_q04", user=1, today="2025-01-31", type="value", metric="avg_stress_level", time="lately", op="mean", options="bins", w=10,
         vi="Dạo này mức stress trung bình của tôi khoảng bao nhiêu?", en="Lately, roughly what is my average stress level?"),
    dict(qid="u001_q05", user=1, today="2025-01-31", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="Which day this month did I walk the most?"),
    dict(qid="u001_q06", user=1, today="2025-01-31", type="when", metric="sleep_duration", time="last_month", op="argmin", options="dates",
         vi="Tháng trước đêm nào tôi ngủ ít nhất?", en="Which night last month did I sleep the least?"),
    dict(qid="u001_q07", user=1, today="2025-01-31", type="when", metric="sleep_duration", time="month:2024-09", op="argmax", options="dates",
         vi="Hồi tháng 9 năm ngoái đêm nào tôi ngủ dài nhất?", en="Last September, which night did I sleep the longest?"),
    dict(qid="u001_q08", user=1, today="2025-01-31", type="count", metric="deep_percentage", time="last_month", op="count", cmp=">", thr=25, options="counts",
         vi="Tháng trước có mấy đêm tỉ lệ ngủ sâu của tôi trên 25%?", en="Last month, on how many nights was my deep sleep above 25%?"),
    dict(qid="u001_q09", user=1, today="2025-01-31", type="count", metric="steps", time="month:2024-11", op="count", cmp=">", thr=28000, options="counts",
         vi="Hồi tháng 11 năm ngoái có ngày nào tôi đi hơn 28.000 bước không?", en="Last November, was there any day I walked more than 28,000 steps?"),
    dict(qid="u001_q10", user=1, today="2025-01-31", type="count", metric="avg_stress_level", time="last_month", op="count", cmp=">", thr=30, options="counts",
         vi="Tháng trước có mấy ngày mức stress của tôi vượt quá 30?", en="Last month, on how many days did my stress level go above 30?"),
    dict(qid="u001_q11", user=1, today="2025-01-31", type="compare", metric="steps", time="this_month", base="last_month", op="compare", options="pct",
         vi="Tháng này tôi đi bộ nhiều hơn hay ít hơn tháng trước?", en="Did I walk more or less this month than last month?"),
    dict(qid="u001_q12", user=1, today="2025-01-31", type="compare", metric="avg_stress_level", time="this_month", base="month:2024-04", op="compare", options="pct",
         vi="So với hồi tháng 4 năm ngoái, tháng này tôi có bị stress nhiều hơn không?",
         en="Compared with last April, am I more stressed this month?"),
    dict(qid="u001_q13", user=1, today="2025-01-31", type="compare", metric="active_burn", time="this_month", base="month:2024-03", op="compare", options="pct",
         vi="Tháng này tôi đốt calo vận động nhiều hơn hay ít hơn hồi tháng 3 năm ngoái?",
         en="Am I burning more or fewer active calories this month than last March?"),
    dict(qid="u001_q14", user=1, today="2025-01-31", type="trend", metric="vo2max", time="this_month", base="month:2024-01", op="diff", options="signed", w=2,
         vi="VO2max của tôi bây giờ so với hồi đầu năm ngoái tăng hay giảm, khoảng bao nhiêu?",
         en="Compared with the start of last year, has my VO2max gone up or down now, and by about how much?"),
    dict(qid="u001_q15", user=1, today="2025-01-31", type="trend", metric="active_burn", time="range:2024-02-01..2025-01-31|2024-02-02..2025-01-31", op="trend", options="pct",
         vi="Gần một năm qua lượng calo vận động mỗi ngày của tôi thay đổi thế nào?", en="Over roughly the past year, how has my daily active-calorie burn changed?"),
    # ---------- user 1, today = Monday 2025-08-18 (only the metrics still reliable in this period)
    dict(qid="u001_q16", user=1, today="2025-08-18", type="value", metric="active_burn", time="month:2025-07", op="mean", options="bins", w=100,
         vi="Tháng 7 trung bình mỗi ngày tôi đốt khoảng bao nhiêu calo vận động?", en="In July, roughly how many active calories did I burn per day?"),
    dict(qid="u001_q17", user=1, today="2025-08-18", type="when", metric="steps", time="month:2025-05", op="argmax", options="dates",
         vi="Hồi tháng 5, ngày nào tôi đi bộ nhiều nhất?", en="In May, on which day did I walk the most?"),
    dict(qid="u001_q18", user=1, today="2025-08-18", type="count", metric="steps", time="last_week", op="count", cmp="<", thr=15000, options="counts",
         vi="Tuần vừa rồi có hôm nào tôi đi dưới 15.000 bước không?", en="This past week, was there any day I walked fewer than 15,000 steps?"),
    dict(qid="u001_q19", user=1, today="2025-08-18", type="compare", metric="steps", time="past_months", base="month:2025-01", op="compare", options="pct",
         vi="So với hồi tháng 1, mấy tháng gần đây tôi có đi bộ ít hơn không?",
         en="Compared with January, have I been walking less in recent months?"),
    dict(qid="u001_q20", user=1, today="2025-08-18", type="trend", metric="vo2max", time="range:2025-03-01..2025-08-18", op="trend", options="pct",
         vi="Từ tháng 3 đến giờ VO2max của tôi có thay đổi gì không?",
         en="Since March, has my VO2max changed?"),

    # ---------- user 2 (woman, 50, BMI 36; no HRV / stress / VO2max), today = Friday 2025-10-24 (last data day)
    dict(qid="u002_q01", user=2, today="2025-10-24", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim lúc nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u002_q02", user=2, today="2025-10-24", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=2,
         vi="Tháng trước nhịp tim nghỉ của tôi trung bình khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u002_q03", user=2, today="2025-10-24", type="value", metric="sleep_duration", time="month:2025-09", op="mean", options="bins", w=0.5,
         vi="Hồi tháng 9 tôi thường ngủ khoảng mấy tiếng một đêm?", en="In September, about how many hours a night did I usually sleep?"),
    dict(qid="u002_q04", user=2, today="2025-10-24", type="value", metric="deep_percentage", time="month:2025-09", op="mean", options="bins", w=5,
         vi="Hồi tháng 9 giấc ngủ sâu chiếm khoảng bao nhiêu phần trăm giấc ngủ của tôi?",
         en="In September, roughly what share of my sleep was deep sleep?"),
    dict(qid="u002_q05", user=2, today="2025-10-24", type="when", metric="active_burn", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đốt nhiều calo vận động nhất?", en="This month, on which day did I burn the most active calories?"),
    dict(qid="u002_q06", user=2, today="2025-10-24", type="when", metric="steps", time="month:2025-06", op="argmax", options="dates",
         vi="Hồi tháng 6 ngày nào tôi đi được nhiều bước nhất?", en="In June, on which day did I take the most steps?"),
    dict(qid="u002_q07", user=2, today="2025-10-24", type="count", metric="steps", time="month:2025-08", op="count", cmp=">", thr=8000, options="counts",
         vi="Hồi tháng 8 có mấy hôm tôi đi được trên 8.000 bước?", en="In August, on how many days did I walk more than 8,000 steps?"),
    dict(qid="u002_q08", user=2, today="2025-10-24", type="count", metric="rhr", time="range:2025-10-11..2025-10-24|2025-10-10..2025-10-23|2025-10-13..2025-10-24", op="count", cmp=">", thr=72, options="counts",
         vi="Hai tuần nay có mấy hôm nhịp tim nghỉ của tôi trên 72?", en="In the past two weeks, on how many days was my resting heart rate above 72?"),
    dict(qid="u002_q09", user=2, today="2025-10-24", type="compare", metric="rem_percentage", time="this_month", base="month:2025-06", op="compare", options="pct",
         vi="Tỉ lệ giấc ngủ REM tháng này của tôi so với hồi tháng 6 thay đổi thế nào?",
         en="How has my share of REM sleep this month changed compared with June?"),
    dict(qid="u002_q10", user=2, today="2025-10-24", type="compare", metric="deep_percentage", time="this_month", base="month:2025-06", op="diff", options="signed", w=2,
         vi="So với tháng 6, tỉ lệ ngủ sâu tháng này của tôi cao hơn hay thấp hơn, khoảng mấy điểm phần trăm?",
         en="Compared with June, is my deep-sleep share this month higher or lower, and by about how many percentage points?"),
    dict(qid="u002_q11", user=2, today="2025-10-24", type="trend", metric="steps", time="range:2025-04-01..2025-10-24", op="trend", options="pct",
         vi="Từ tháng 4 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since April, have my daily steps gone up or down?"),
    # ---------- user 2, today = Monday 2025-03-31 (a winter low in December, more activity by spring)
    dict(qid="u002_q12", user=2, today="2025-03-31", type="value", metric="steps", time="day:2025-02-14", op="value", options="exact",
         vi="Hôm Valentine vừa rồi tôi đi được bao nhiêu bước?", en="How many steps did I take on Valentine's Day?"),
    dict(qid="u002_q13", user=2, today="2025-03-31", type="when", metric="deep_percentage", time="month:2024-12", op="argmax", options="dates",
         vi="Hồi tháng 12, đêm nào tỉ lệ ngủ sâu của tôi cao nhất?", en="In December, which night had my highest share of deep sleep?"),
    dict(qid="u002_q14", user=2, today="2025-03-31", type="when", metric="active_burn", time="last_month", op="argmax", options="dates",
         vi="Tháng trước ngày nào tôi đốt nhiều calo vận động nhất?", en="Last month, on which day did I burn the most active calories?"),
    dict(qid="u002_q15", user=2, today="2025-03-31", type="count", metric="rhr", time="this_month", op="count", cmp=">", thr=75, options="counts",
         vi="Tháng này có bao nhiêu ngày nhịp tim nghỉ của tôi trên 75?", en="This month, on how many days was my resting heart rate above 75?"),
    dict(qid="u002_q16", user=2, today="2025-03-31", type="count", metric="steps", time="last_week", op="count", cmp=">", thr=10000, options="counts",
         vi="Tuần trước có hôm nào tôi đi được hơn 10.000 bước không?", en="Last week, was there any day I walked more than 10,000 steps?"),
    dict(qid="u002_q17", user=2, today="2025-03-31", type="compare", metric="rhr", time="this_month", base="month:2025-01", op="diff", options="signed", w=2,
         vi="Nhịp tim nghỉ tháng này so với tháng 1 thì cao hơn hay thấp hơn, chênh khoảng bao nhiêu?",
         en="Is my resting heart rate this month higher or lower than in January, and by about how much?"),
    dict(qid="u002_q18", user=2, today="2025-03-31", type="compare", metric="active_burn", time="this_month", base="month:2024-12", op="compare", options="pct",
         vi="So với tháng 12, tháng này tôi đốt calo vận động nhiều hơn hay ít hơn?",
         en="Compared with December, am I burning more or fewer active calories this month?"),
    dict(qid="u002_q19", user=2, today="2025-03-31", type="trend", metric="steps", time="range:2024-12-01..2025-03-31", op="trend", options="pct",
         vi="Từ tháng 12 tới giờ tôi đi bộ nhiều lên hay ít đi?", en="Since December, have I been walking more or less?"),
    dict(qid="u002_q20", user=2, today="2025-03-31", type="trend", metric="active_burn", time="range:2024-12-01..2025-03-31", op="trend", options="pct",
         vi="Từ tháng 12 đến nay lượng calo vận động mỗi ngày của tôi thay đổi ra sao?",
         en="Since December, how has my daily active-calorie burn changed?"),

    # ---------- user 3 (woman, 46, BMI 25, very active, every metric recorded), today = Wednesday 2025-08-20
    # (2025-08-21, the last data day, is a partial day; outliers elsewhere: 54,724 steps on 2023-10-14,
    #  21.6 h of exercise on 2024-09-21, 0.18 h of sleep on 2024-08-15 - none falls in a range asked about)
    dict(qid="u003_q01", user=3, today="2025-08-20", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước vậy?", en="How many steps did I take yesterday?"),
    dict(qid="u003_q02", user=3, today="2025-08-20", type="value", metric="avg_stress_level", time="month:2025-07", op="mean", options="bins", w=10,
         vi="Tháng 7 mức stress trung bình của tôi khoảng bao nhiêu?", en="In July, roughly what was my average stress level?"),
    dict(qid="u003_q03", user=3, today="2025-08-20", type="value", metric="rhr", time="this_week", op="mean", options="bins", w=4,
         vi="Tuần này nhịp tim nghỉ của tôi trung bình khoảng bao nhiêu?", en="This week, roughly what is my average resting heart rate?"),
    dict(qid="u003_q04", user=3, today="2025-08-20", type="when", metric="avg_stress_level", time="month:2025-05", op="argmax", options="dates",
         vi="Hồi tháng 5 hôm nào tôi bị stress nhiều nhất?", en="In May, which day was I most stressed?"),
    dict(qid="u003_q05", user=3, today="2025-08-20", type="when", metric="sleep_duration", time="month:2025-06", op="argmax", options="dates",
         vi="Hồi tháng 6, đêm nào tôi ngủ dài nhất?", en="Back in June, which night did I sleep the longest?"),
    dict(qid="u003_q06", user=3, today="2025-08-20", type="when", metric="exercise_hours", time="month:2025-07", op="argmax", options="dates",
         vi="Trong tháng 7, ngày nào tôi tập thể dục lâu nhất?", en="In July, on which day did I exercise the longest?"),
    dict(qid="u003_q07", user=3, today="2025-08-20", type="count", metric="steps", time="this_month", op="count", cmp=">", thr=15000, options="counts",
         vi="Từ đầu tháng tới giờ có mấy hôm tôi đi được hơn 15.000 bước?",
         en="Since the start of the month, on how many days did I walk more than 15,000 steps?"),
    dict(qid="u003_q08", user=3, today="2025-08-20", type="count", metric="steps", time="last_month", op="count", cmp=">", thr=20000, options="counts",
         vi="Tháng trước có hôm nào tôi đi trên 20.000 bước không?", en="Last month, was there any day I walked more than 20,000 steps?"),
    dict(qid="u003_q09", user=3, today="2025-08-20", type="compare", metric="active_burn", time="this_month", base="month:2025-03", op="compare", options="pct",
         vi="So với hồi tháng 3, tháng này tôi đốt calo vận động nhiều hơn hay ít hơn?",
         en="Compared with March, am I burning more or fewer active calories this month?"),
    dict(qid="u003_q10", user=3, today="2025-08-20", type="compare", metric="active_burn", time="last_month", base="month:2025-01", op="compare", options="pct",
         vi="Tháng trước tôi đốt calo vận động nhiều hơn hay ít hơn so với tháng 1?", en="Last month, did I burn more or fewer active calories than in January?"),
    dict(qid="u003_q11", user=3, today="2025-08-20", type="trend", metric="exercise_hours", op="trend", options="pct",
         time="range:2025-03-01..2025-08-20|2025-03-20..2025-08-20",                           # "since spring": March, or the equinox
         vi="Từ mùa xuân tới giờ thời gian tập thể dục mỗi ngày của tôi tăng hay giảm?",
         en="Since the spring, has my daily exercise time gone up or down?"),
    dict(qid="u003_q12", user=3, today="2025-08-20", type="trend", metric="deep_percentage", time="range:2025-02-01..2025-08-20", op="trend", options="pct",
         vi="Từ tháng 2 tới giờ tỉ lệ ngủ sâu của tôi tăng hay giảm?", en="Since February, has my share of deep sleep gone up or down?"),
    # ---------- user 3, today = Monday 2025-03-31 (her most active month)
    dict(qid="u003_q13", user=3, today="2025-03-31", type="value", metric="steps", time="day:2025-03-08", op="value", options="exact",
         vi="Hôm 8/3 tôi đi được bao nhiêu bước?", en="How many steps did I take on March 8?"),
    dict(qid="u003_q14", user=3, today="2025-03-31", type="value", metric="sleep_duration", time="last_month", op="mean", options="bins", w=0.5,
         vi="Tháng trước trung bình mỗi đêm tôi ngủ được khoảng mấy tiếng?", en="Last month, about how many hours did I sleep per night on average?"),
    dict(qid="u003_q15", user=3, today="2025-03-31", type="when", metric="steps", time="month:2025-02", op="argmax", options="dates",
         vi="Trong tháng 2, hôm nào tôi đi bộ nhiều nhất?", en="In February, which day did I walk the most?"),
    dict(qid="u003_q16", user=3, today="2025-03-31", type="count", metric="exercise_hours", time="this_month", op="count", cmp=">", thr=3, options="counts",
         vi="Tháng này có bao nhiêu ngày tôi tập thể dục hơn 3 tiếng?", en="This month, on how many days did I exercise for more than 3 hours?"),
    dict(qid="u003_q17", user=3, today="2025-03-31", type="count", metric="avg_stress_level", time="last_month", op="count", cmp="<", thr=15, options="counts",
         vi="Tháng trước có ngày nào mức stress của tôi dưới 15 không?", en="Last month, was there any day my stress level was below 15?"),
    dict(qid="u003_q18", user=3, today="2025-03-31", type="compare", metric="steps", time="this_month", base="month:2025-01", op="compare", options="pct",
         vi="Tháng này tôi đi bộ nhiều hơn tháng 1 không, hơn khoảng bao nhiêu?", en="Am I walking more this month than in January, and by about how much?"),
    dict(qid="u003_q19", user=3, today="2025-03-31", type="compare", metric="avg_stress_level", time="this_month", base="month:2024-12", op="diff", options="signed", w=5,
         vi="Mức stress tháng này của tôi cao hơn hay thấp hơn hồi tháng 12, chênh khoảng bao nhiêu điểm?",
         en="Is my stress level this month higher or lower than in December, and by about how many points?"),
    dict(qid="u003_q20", user=3, today="2025-03-31", type="trend", metric="active_burn", time="range:2025-01-01..2025-03-31|2025-01-06..2025-03-31", op="trend", options="pct",
         vi="Từ đầu năm tới giờ tôi đốt calo vận động nhiều lên hay ít đi?", en="Since the start of the year, am I burning more or fewer active calories?"),

    # ---------- user 4 (man, 31, BMI 30; low activity, HRV recorded; activity surge Sep-Oct 2024 then a drop;
    #  sleep almost unrecorded from Dec 2024), today = Saturday 2024-11-30
    #  (avoided: HRV 134.7 ms on 2024-09-12 as an argmax answer - an outlier against a median of 49)
    dict(qid="u004_q01", user=4, today="2024-11-30", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Hôm qua nhịp tim nghỉ của tôi bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u004_q02", user=4, today="2024-11-30", type="value", metric="steps", time="this_week", op="mean", options="bins", w=1000,
         vi="Tuần này trung bình mỗi ngày tôi đi được khoảng bao nhiêu bước?", en="This week, about how many steps a day have I averaged?"),
    dict(qid="u004_q03", user=4, today="2024-11-30", type="value", metric="sleep_duration", time="month:2024-09", op="mean", options="bins", w=0.5,
         vi="Hồi tháng 9 trung bình mỗi đêm tôi ngủ khoảng bao nhiêu tiếng?", en="In September, about how many hours a night did I sleep on average?"),
    dict(qid="u004_q04", user=4, today="2024-11-30", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u004_q05", user=4, today="2024-11-30", type="when", metric="rhr", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào nhịp tim nghỉ của tôi cao nhất?", en="This month, on which day was my resting heart rate highest?"),
    dict(qid="u004_q06", user=4, today="2024-11-30", type="count", metric="steps", time="month:2024-07", op="count", cmp=">", thr=8000, options="counts",
         vi="Hồi tháng 7 có mấy ngày tôi đi trên 8.000 bước?", en="In July, on how many days did I walk more than 8,000 steps?"),
    dict(qid="u004_q07", user=4, today="2024-11-30", type="count", metric="steps", time="month:2024-09", op="count", cmp=">", thr=10000, options="counts",
         vi="Hồi tháng 9 có mấy ngày tôi đi trên 10.000 bước?", en="In September, on how many days did I walk more than 10,000 steps?"),
    dict(qid="u004_q08", user=4, today="2024-11-30", type="count", metric="hrv", time="month:2024-08", op="count", cmp=">", thr=50, options="counts",
         vi="Hồi tháng 8 có mấy hôm HRV của tôi trên 50?", en="In August, on how many days was my HRV above 50?"),
    dict(qid="u004_q09", user=4, today="2024-11-30", type="count", metric="hrv", time="this_month", op="count", cmp="<", thr=40, options="counts",
         vi="Tháng này có mấy ngày HRV của tôi xuống dưới 40?", en="This month, on how many days did my HRV drop below 40?"),
    dict(qid="u004_q10", user=4, today="2024-11-30", type="compare", metric="steps", time="this_month", base="last_month", op="compare", options="pct",
         vi="Tháng này tôi đi bộ so với tháng trước thế nào?", en="How does my walking this month compare with last month?"),
    dict(qid="u004_q11", user=4, today="2024-11-30", type="compare", metric="sleep_duration", time="month:2024-02", base="month:2024-08", op="diff", options="signed", w=0.5,
         vi="Hồi tháng 2 tôi ngủ nhiều hơn hay ít hơn tháng 8, chênh khoảng bao nhiêu tiếng mỗi đêm?",
         en="Did I sleep more or less in February than in August, and by about how many hours a night?"),
    dict(qid="u004_q12", user=4, today="2024-11-30", type="trend", metric="steps", time="range:2024-06-01..2024-10-31", op="trend", options="pct",
         vi="Từ tháng 6 đến tháng 10 số bước mỗi ngày của tôi tăng hay giảm?", en="From June to October, did my daily steps go up or down?"),
    dict(qid="u004_q13", user=4, today="2024-11-30", type="compare", metric="sleep_duration", time="last_month", base="month:2024-02", op="compare", options="pct",
         vi="Tháng trước tôi ngủ nhiều hơn hay ít hơn so với hồi tháng 2?", en="Last month, did I sleep more or less than in February?"),
    # ---------- user 4, today = Friday 2025-07-25 (only steps, RHR and HRV are recorded well in this period)
    dict(qid="u004_q14", user=4, today="2025-07-25", type="value", metric="steps", time="day:2025-07-04", op="value", options="exact",
         vi="Hôm 4/7 tôi đi được bao nhiêu bước?", en="How many steps did I take on July 4?"),
    dict(qid="u004_q15", user=4, today="2025-07-25", type="value", metric="hrv", time="last_month", op="mean", options="bins", w=10,
         vi="Tháng trước HRV trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average HRV?"),
    #  (avoided: 10-12 July 2025 look like a device glitch - RHR 91 then 52, HRV 153 - so no RHR / HRV question on July)
    dict(qid="u004_q16", user=4, today="2025-07-25", type="when", metric="steps", time="month:2025-05", op="argmax", options="dates",
         vi="Hồi tháng 5, hôm nào tôi đi bộ nhiều nhất?", en="In May, on which day did I walk the most?"),
    dict(qid="u004_q17", user=4, today="2025-07-25", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước ngày nào tôi đi được nhiều bước nhất?", en="Last month, on which day did I take the most steps?"),
    dict(qid="u004_q18", user=4, today="2025-07-25", type="compare", metric="steps", time="month:2025-06", base="month:2025-05", op="compare", options="pct",
         vi="Tháng 6 tôi đi bộ nhiều hơn hay ít hơn tháng 5?", en="Did I walk more or less in June than in May?"),
    dict(qid="u004_q19", user=4, today="2025-07-25", type="compare", metric="rhr", time="month:2025-06", base="month:2025-03", op="diff", options="signed", w=2,
         vi="Nhịp tim nghỉ hồi tháng 6 của tôi so với tháng 3 cao hơn hay thấp hơn, khoảng mấy nhịp?",
         en="Was my resting heart rate in June higher or lower than in March, and by about how many beats?"),
    dict(qid="u004_q20", user=4, today="2025-07-25", type="trend", metric="steps", op="trend", options="pct",
         time="range:2025-03-01..2025-07-25|2025-03-20..2025-07-25",
         vi="Từ mùa xuân tới giờ tôi có đi bộ nhiều lên không?", en="Since the spring, have I been walking more?"),

    # ---------- user 5 (woman, 25, BMI 23; ~8-10k steps, RHR ~77, full sleep staging; HRV / VO2max sparse;
    #  almost no data April-June 2025), today = Wednesday 2025-12-31 (a full day)
    dict(qid="u005_q01", user=5, today="2025-12-31", type="value", metric="steps", time="day:2025-12-25", op="value", options="exact",
         vi="Hôm Noel tôi đi được bao nhiêu bước?", en="How many steps did I take on Christmas Day?"),
    dict(qid="u005_q02", user=5, today="2025-12-31", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=4,
         vi="Tháng trước nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u005_q03", user=5, today="2025-12-31", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ hôm qua của tôi là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u005_q04", user=5, today="2025-12-31", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u005_q05", user=5, today="2025-12-31", type="when", metric="rhr", time="month:2025-09", op="argmax", options="dates",
         vi="Hồi tháng 9, ngày nào nhịp tim nghỉ của tôi cao nhất?", en="In September, on which day was my resting heart rate highest?"),
    dict(qid="u005_q06", user=5, today="2025-12-31", type="count", metric="steps", time="last_month", op="count", cmp=">", thr=12000, options="counts",
         vi="Tháng trước có mấy hôm tôi đi được hơn 12.000 bước?", en="Last month, on how many days did I walk more than 12,000 steps?"),
    dict(qid="u005_q07", user=5, today="2025-12-31", type="count", metric="rhr", time="month:2025-10", op="count", cmp=">", thr=70, options="counts",
         vi="Trong tháng 10 có bao nhiêu ngày nhịp tim nghỉ của tôi trên 70?", en="In October, on how many days was my resting heart rate above 70?"),
    dict(qid="u005_q08", user=5, today="2025-12-31", type="compare", metric="rem_percentage", time="last_month", base="month:2025-08", op="compare", options="pct",
         vi="Tỉ lệ ngủ REM tháng trước của tôi so với tháng 8 tăng hay giảm?", en="Was my share of REM sleep last month higher or lower than in August?"),
    dict(qid="u005_q09", user=5, today="2025-12-31", type="compare", metric="sleep_duration", time="this_month", base="month:2025-07", op="diff", options="signed", w=0.5,
         vi="So với hồi tháng 7, tháng này mỗi đêm tôi ngủ nhiều hơn hay ít hơn, khoảng bao lâu?",
         en="Compared with July, am I sleeping more or less per night this month, and by about how much?"),
    #  (deep sleep this month vs July was rejected: -17% only because of one 29.6% night on 2025-07-07)
    dict(qid="u005_q10", user=5, today="2025-12-31", type="compare", metric="active_burn", time="this_month", base="month:2025-09", op="compare", options="pct",
         vi="Tháng này tôi đốt calo vận động nhiều hơn hay ít hơn hồi tháng 9?", en="Am I burning more or fewer active calories this month than in September?"),
    dict(qid="u005_q11", user=5, today="2025-12-31", type="trend", metric="bed_time_std", time="range:2025-03-01..2025-12-31", op="trend", options="pct",
         vi="Từ tháng 3 tới giờ giờ đi ngủ của tôi thất thường hơn hay đều hơn (độ lệch tăng hay giảm)?", en="Since March, has my bedtime become more or less irregular (has its variability gone up or down)?"),
    # ---------- user 5, today = Monday 2025-03-31 (steps rose from ~7k in November to ~10k by February-March)
    dict(qid="u005_q12", user=5, today="2025-03-31", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u005_q13", user=5, today="2025-03-31", type="value", metric="sleep_duration", time="month:2024-12", op="mean", options="bins", w=0.5,
         vi="Hồi tháng 12 năm ngoái trung bình mỗi đêm tôi ngủ khoảng mấy tiếng?",
         en="Last December, about how many hours did I sleep per night on average?"),
    dict(qid="u005_q14", user=5, today="2025-03-31", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi được nhiều bước nhất?", en="This month, which day did I take the most steps?"),
    dict(qid="u005_q15", user=5, today="2025-03-31", type="when", metric="deep_percentage", time="this_month", op="argmax", options="dates",
         vi="Tháng này đêm nào tỉ lệ ngủ sâu của tôi cao nhất?", en="This month, which night had my highest share of deep sleep?"),
    dict(qid="u005_q16", user=5, today="2025-03-31", type="count", metric="steps", time="last_month", op="count", cmp="<", thr=5000, options="counts",
         vi="Tháng trước có hôm nào tôi đi chưa tới 5.000 bước không?", en="Last month, was there any day I walked fewer than 5,000 steps?"),
    dict(qid="u005_q17", user=5, today="2025-03-31", type="count", metric="active_burn", time="last_month", op="count", cmp=">", thr=600, options="counts",
         vi="Tháng trước có mấy ngày tôi đốt trên 600 calo vận động?", en="Last month, on how many days did I burn more than 600 active calories?"),
    dict(qid="u005_q18", user=5, today="2025-03-31", type="compare", metric="steps", time="this_month", base="month:2024-11", op="compare", options="pct",
         vi="So với hồi tháng 11, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with November, am I walking more or less this month?"),
    dict(qid="u005_q19", user=5, today="2025-03-31", type="trend", metric="steps", time="range:2024-11-01..2025-03-31", op="trend", options="pct",
         vi="Từ tháng 11 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since November, have my daily steps gone up or down?"),
    dict(qid="u005_q20", user=5, today="2025-03-31", type="trend", metric="bed_time_std", time="range:2024-11-01..2025-03-31", op="trend", options="pct",
         vi="Từ tháng 11 đến nay giờ đi ngủ của tôi thất thường hơn hay đều đặn hơn (độ lệch tăng hay giảm)?",
         en="Since November, has my bedtime become more or less irregular (has its variability gone up or down)?"),

    # ---------- user 6 (woman, 58, BMI 22; fit: RHR ~56, stress ~21; one continuous 662-day record, but steps on
    #  only 68% of days - so no steps questions), today = Thursday 2025-07-31 (2025-08-20/21 are partial days)
    dict(qid="u006_q01", user=6, today="2025-07-31", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Hôm qua nhịp tim nghỉ của tôi là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u006_q02", user=6, today="2025-07-31", type="value", metric="avg_stress_level", time="last_month", op="mean", options="bins", w=10,
         vi="Tháng trước mức stress trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average stress level?"),
    dict(qid="u006_q03", user=6, today="2025-07-31", type="value", metric="sleep_duration", time="this_month", op="mean", options="bins", w=0.5,
         vi="Tháng này mỗi đêm tôi ngủ trung bình khoảng mấy tiếng?", en="This month, about how many hours a night have I slept on average?"),
    #  (July's shortest night was rejected: 4.03 h on 2025-07-09 with efficiency 1.000 and 33.5% deep sleep on a
    #   no-wear day looks like a partially recorded night, not a short one)
    dict(qid="u006_q04", user=6, today="2025-07-31", type="when", metric="sleep_duration", time="this_month", op="argmax", options="dates",
         vi="Tháng này đêm nào tôi ngủ được nhiều nhất?", en="This month, which night did I sleep the most?"),
    dict(qid="u006_q05", user=6, today="2025-07-31", type="when", metric="avg_stress_level", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi căng thẳng nhất?", en="Last month, which day was I most stressed?"),
    dict(qid="u006_q06", user=6, today="2025-07-31", type="count", metric="avg_stress_level", time="this_month", op="count", cmp=">", thr=35, options="counts",
         vi="Tháng này có mấy hôm mức stress của tôi vượt 35?", en="This month, on how many days did my stress level go above 35?"),
    dict(qid="u006_q07", user=6, today="2025-07-31", type="count", metric="sleep_duration", time="last_month", op="count", cmp="<", thr=6, options="counts",
         vi="Tháng trước có đêm nào tôi ngủ dưới 6 tiếng không?", en="Last month, was there any night I slept under 6 hours?"),
    dict(qid="u006_q08", user=6, today="2025-07-31", type="compare", metric="active_burn", time="this_month", base="last_month", op="compare", options="pct",
         vi="Tháng này tôi đốt calo vận động nhiều hơn hay ít hơn tháng trước?", en="Am I burning more or fewer active calories this month than last month?"),
    dict(qid="u006_q09", user=6, today="2025-07-31", type="compare", metric="rhr", time="this_month", base="month:2025-01", op="diff", options="signed", w=2,
         vi="Nhịp tim nghỉ tháng này của tôi so với hồi tháng 1 cao hơn hay thấp hơn, khoảng mấy nhịp?",
         en="Is my resting heart rate this month higher or lower than in January, and by about how many beats?"),
    dict(qid="u006_q10", user=6, today="2025-07-31", type="compare", metric="deep_percentage", time="this_month", base="month:2025-01", op="compare", options="pct",
         vi="Tỉ lệ ngủ sâu tháng này của tôi so với tháng 1 tăng hay giảm?", en="Has my share of deep sleep this month gone up or down compared with January?"),
    dict(qid="u006_q11", user=6, today="2025-07-31", type="trend", metric="rhr", time="range:2025-03-01..2025-07-31", op="trend", options="pct",
         vi="Từ tháng 3 tới giờ nhịp tim nghỉ của tôi có thay đổi gì không?", en="Since March, has my resting heart rate changed?"),
    dict(qid="u006_q12", user=6, today="2024-12-31", type="compare", metric="deep_percentage", time="this_month", base="month:2024-05", op="compare", options="pct",
         vi="Tỉ lệ ngủ sâu tháng này của tôi so với hồi tháng 5 tăng hay giảm?", en="Has my share of deep sleep this month gone up or down compared with May?"),
    # ---------- user 6, today = Tuesday 2024-12-31
    dict(qid="u006_q13", user=6, today="2024-12-31", type="value", metric="active_burn", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đốt được bao nhiêu calo vận động?", en="How many active calories did I burn yesterday?"),
    dict(qid="u006_q14", user=6, today="2024-12-31", type="value", metric="deep_percentage", time="last_month", op="mean", options="bins", w=5,
         vi="Tháng trước giấc ngủ sâu chiếm khoảng bao nhiêu phần trăm giấc ngủ của tôi?", en="Last month, roughly what share of my sleep was deep sleep?"),
    #  (October's top active-calorie day was rejected: 1,835 vs 1,829 kcal on the runner-up day)
    dict(qid="u006_q15", user=6, today="2024-12-31", type="when", metric="avg_stress_level", time="month:2024-11", op="argmax", options="dates",
         vi="Hồi tháng 11, ngày nào mức stress của tôi cao nhất?", en="In November, on which day was my stress level highest?"),
    dict(qid="u006_q16", user=6, today="2024-12-31", type="when", metric="rhr", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào nhịp tim nghỉ của tôi cao nhất?", en="This month, on which day was my resting heart rate highest?"),
    dict(qid="u006_q17", user=6, today="2024-12-31", type="count", metric="active_burn", time="this_month", op="count", cmp=">", thr=500, options="counts",
         vi="Tháng này có bao nhiêu ngày tôi đốt trên 500 calo vận động?", en="This month, on how many days did I burn more than 500 active calories?"),
    dict(qid="u006_q18", user=6, today="2024-12-31", type="count", metric="deep_percentage", time="last_month", op="count", cmp="<", thr=8, options="counts",
         vi="Tháng trước có mấy đêm giấc ngủ sâu của tôi chiếm dưới 8%?", en="Last month, on how many nights was my deep sleep under 8%?"),
    dict(qid="u006_q19", user=6, today="2024-12-31", type="compare", metric="bed_time_std", time="this_month", base="month:2024-09", op="compare", options="pct",
         vi="So với tháng 9, tháng này giờ đi ngủ của tôi thất thường hơn hay đều hơn (độ lệch tăng hay giảm)?",
         en="Compared with September, is my bedtime more or less irregular this month (has its variability gone up or down)?"),
    dict(qid="u006_q20", user=6, today="2024-12-31", type="trend", metric="bed_time_std", time="range:2024-07-01..2024-12-31", op="trend", options="pct",
         vi="Nửa cuối năm nay giờ đi ngủ của tôi có đều đặn hơn không (độ lệch tăng hay giảm)?",
         en="Over the second half of this year, has my bedtime become more regular (has its variability gone up or down)?"),

    # ---------- user 7 (man, 25, BMI 20; ~5k steps, RHR ~53, HRV on 96% of days; one continuous 348-day record;
    #  sleep efficiency is ~1.0 on most nights with this device, so partial nights show as implausibly short sleep
    #  (1.2-1.6 h); March 2025 is partial), today = Friday 2025-02-28
    #  (rejected 'when' answers: HRV 137.6 ms on 2025-02-20 (outlier), 1.42 h of sleep on 2024-12-11 (partial night),
    #   January's top steps day 12,188 vs 12,073)
    dict(qid="u007_q01", user=7, today="2025-02-28", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u007_q02", user=7, today="2025-02-28", type="value", metric="hrv", time="last_month", op="mean", options="bins", w=10,
         vi="Tháng trước HRV trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average HRV?"),
    dict(qid="u007_q03", user=7, today="2025-02-28", type="value", metric="steps", time="day:2025-02-14", op="value", options="exact",
         vi="Hôm Valentine tôi đi được bao nhiêu bước?", en="How many steps did I take on Valentine's Day?"),
    dict(qid="u007_q04", user=7, today="2025-02-28", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u007_q05", user=7, today="2025-02-28", type="count", metric="steps", time="month:2024-11", op="count", cmp=">", thr=9000, options="counts",
         vi="Hồi tháng 11 năm ngoái có mấy ngày tôi đi trên 9.000 bước?", en="Last November, on how many days did I walk more than 9,000 steps?"),
    #  (nights under 6 h this month was rejected: it counted a partial night, 2.31 h on 2025-02-22, and a 5.97 h night)
    dict(qid="u007_q06", user=7, today="2025-02-28", type="count", metric="sleep_duration", time="last_month", op="count", cmp=">", thr=8.5, options="counts",
         vi="Tháng trước có mấy đêm tôi ngủ trên 8 tiếng rưỡi?", en="Last month, on how many nights did I sleep more than 8.5 hours?"),
    dict(qid="u007_q07", user=7, today="2025-02-28", type="compare", metric="hrv", time="this_month", base="month:2024-04", op="compare", options="pct",
         vi="So với tháng 4 năm ngoái, HRV tháng này của tôi tăng hay giảm?", en="Compared with last April, has my HRV this month gone up or down?"),
    dict(qid="u007_q08", user=7, today="2025-02-28", type="compare", metric="rhr", time="this_month", base="month:2024-08", op="diff", options="signed", w=2,
         vi="Nhịp tim nghỉ tháng này của tôi so với hồi tháng 8 năm ngoái cao hơn hay thấp hơn, khoảng mấy nhịp?",
         en="Is my resting heart rate this month higher or lower than last August, and by about how many beats?"),
    dict(qid="u007_q09", user=7, today="2025-02-28", type="compare", metric="rem_percentage", time="this_month", base="month:2024-12", op="diff", options="signed", w=2,
         vi="Tỉ lệ ngủ REM tháng này so với tháng 12 cao hơn hay thấp hơn, chênh khoảng mấy điểm phần trăm?",
         en="Is my REM-sleep share this month higher or lower than in December, and by about how many percentage points?"),
    dict(qid="u007_q10", user=7, today="2025-02-28", type="trend", metric="deep_percentage", time="range:2024-10-01..2025-02-28", op="trend", options="pct",
         vi="Từ tháng 10 năm ngoái tới giờ tỉ lệ ngủ sâu của tôi tăng hay giảm?", en="Since last October, has my share of deep sleep gone up or down?"),
    #  (deep sleep since August was rejected: +7.5% only because of 3 extreme nights; +4.6% without them)
    dict(qid="u007_q11", user=7, today="2024-10-31", type="trend", metric="steps", time="range:2024-06-01..2024-10-31", op="trend", options="pct",
         vi="Từ tháng 6 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since June, has my daily step count gone up or down?"),
    # ---------- user 7, today = Thursday 2024-10-31 (steps fell from ~7.5k in July to ~5k by October)
    dict(qid="u007_q12", user=7, today="2024-10-31", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u007_q13", user=7, today="2024-10-31", type="value", metric="rhr", time="this_month", op="mean", options="bins", w=2,
         vi="Tháng này nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="This month, roughly what is my average resting heart rate?"),
    dict(qid="u007_q14", user=7, today="2024-10-31", type="when", metric="steps", time="month:2024-07", op="argmax", options="dates",
         vi="Hồi tháng 7, ngày nào tôi đi được nhiều bước nhất?", en="In July, on which day did I take the most steps?"),
    dict(qid="u007_q15", user=7, today="2024-10-31", type="when", metric="sleep_duration", time="last_month", op="argmax", options="dates",
         vi="Tháng trước đêm nào tôi ngủ dài nhất?", en="Last month, which night did I sleep the longest?"),
    dict(qid="u007_q16", user=7, today="2024-10-31", type="when", metric="hrv", time="this_month", op="argmin", options="dates",
         vi="Tháng này hôm nào HRV của tôi thấp nhất?", en="This month, on which day was my HRV lowest?"),
    dict(qid="u007_q17", user=7, today="2024-10-31", type="count", metric="steps", time="month:2024-08", op="count", cmp=">", thr=8000, options="counts",
         vi="Hồi tháng 8 có mấy ngày tôi đi trên 8.000 bước?", en="In August, on how many days did I walk more than 8,000 steps?"),
    dict(qid="u007_q18", user=7, today="2024-10-31", type="count", metric="sleep_duration", time="this_month", op="count", cmp=">", thr=9, options="counts",
         vi="Tháng này có đêm nào tôi ngủ hơn 9 tiếng không?", en="This month, was there any night I slept more than 9 hours?"),
    dict(qid="u007_q19", user=7, today="2024-10-31", type="compare", metric="bed_time_std", time="this_month", base="month:2024-07", op="compare", options="pct",
         vi="So với tháng 7, tháng này giờ đi ngủ của tôi thất thường hơn hay đều hơn (độ lệch tăng hay giảm)?",
         en="Compared with July, is my bedtime more or less irregular this month (has its variability gone up or down)?"),
    dict(qid="u007_q20", user=7, today="2024-10-31", type="trend", metric="hrv", time="range:2024-04-01..2024-10-31", op="trend", options="pct",
         vi="Từ tháng 4 tới giờ HRV của tôi tăng hay giảm?", en="Since April, has my HRV gone up or down?"),
    # ---------- user 8, today = Monday 2025-06-30 (steps fell from ~11k in 2024 to ~5-6k by June 2025; 30/06 itself not worn)
    dict(qid="u008_q01", user=8, today="2025-06-30", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u008_q02", user=8, today="2025-06-30", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=4,
         vi="Tháng trước nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u008_q03", user=8, today="2025-06-30", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u008_q04", user=8, today="2025-06-30", type="when", metric="deep_percentage", time="month:2025-01", op="argmin", options="dates",
         vi="Hồi tháng 1, đêm nào tỉ lệ ngủ sâu của tôi thấp nhất?", en="In January, which night had my lowest share of deep sleep?"),
    dict(qid="u008_q05", user=8, today="2025-06-30", type="count", metric="steps", time="month:2025-04", op="count", cmp="<", thr=5000, options="counts",
         vi="Hồi tháng 4 có mấy ngày tôi đi chưa tới 5.000 bước?", en="In April, on how many days did I walk fewer than 5,000 steps?"),
    dict(qid="u008_q06", user=8, today="2025-06-30", type="count", metric="sleep_duration", time="this_month", op="count", cmp="<", thr=6.5, options="counts",
         vi="Tháng này có mấy đêm tôi ngủ chưa tới 6 tiếng rưỡi?", en="This month, on how many nights did I sleep less than 6.5 hours?"),
    dict(qid="u008_q07", user=8, today="2025-06-30", type="compare", metric="steps", time="this_month", base="month:2024-12", op="compare", options="pct",
         vi="So với tháng 12 năm ngoái, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with last December, am I walking more or less this month?"),
    dict(qid="u008_q08", user=8, today="2025-06-30", type="compare", metric="steps", time="last_month", base="month:2024-11", op="compare", options="pct",
         vi="Tháng trước tôi đi bộ nhiều hơn hay ít hơn so với tháng 11 năm ngoái?", en="Last month, did I walk more or less than last November?"),
    dict(qid="u008_q09", user=8, today="2025-06-30", type="trend", metric="steps", time="range:2025-01-01..2025-06-30", op="trend", options="pct",
         vi="Từ đầu năm tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since the start of the year, has my daily step count gone up or down?"),
    dict(qid="u008_q10", user=8, today="2025-06-30", type="trend", metric="active_burn", time="range:2025-03-01..2025-06-30", op="trend", options="pct",
         vi="Từ tháng 3 tới giờ lượng calo vận động mỗi ngày của tôi tăng hay giảm?", en="Since March, have my daily active calories gone up or down?"),
    # ---------- user 8, today = Tuesday 2024-12-31 (~11-12k steps, RHR rising from ~65 in August to ~71)
    dict(qid="u008_q11", user=8, today="2024-12-31", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u008_q12", user=8, today="2024-12-31", type="value", metric="steps", time="last_month", op="mean", options="bins", w=1000,
         vi="Tháng trước trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="Last month, roughly how many steps did I take per day on average?"),
    dict(qid="u008_q13", user=8, today="2024-12-31", type="value", metric="steps", time="day:2024-12-25", op="value", options="exact",
         vi="Hôm Giáng sinh tôi đi được bao nhiêu bước?", en="How many steps did I take on Christmas Day?"),
    dict(qid="u008_q14", user=8, today="2024-12-31", type="when", metric="deep_percentage", time="this_month", op="argmax", options="dates",
         vi="Tháng này đêm nào tỉ lệ ngủ sâu của tôi cao nhất?", en="This month, which night had my highest share of deep sleep?"),
    dict(qid="u008_q15", user=8, today="2024-12-31", type="when", metric="sleep_duration", time="month:2024-10", op="argmin", options="dates",
         vi="Hồi tháng 10, đêm nào tôi ngủ ít nhất?", en="In October, which night did I sleep the least?"),
    dict(qid="u008_q16", user=8, today="2024-12-31", type="count", metric="steps", time="this_month", op="count", cmp=">", thr=15000, options="counts",
         vi="Tháng này có mấy ngày tôi đi trên 15.000 bước?", en="This month, on how many days did I walk more than 15,000 steps?"),
    dict(qid="u008_q17", user=8, today="2024-12-31", type="count", metric="sleep_duration", time="last_month", op="count", cmp="<", thr=7.5, options="counts",
         vi="Tháng trước có mấy đêm tôi ngủ chưa tới 7 tiếng rưỡi?", en="Last month, on how many nights did I sleep less than 7.5 hours?"),
    dict(qid="u008_q18", user=8, today="2024-12-31", type="compare", metric="rhr", time="this_month", base="month:2024-09", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 9 tăng hay giảm?", en="Is my resting heart rate this month higher or lower than in September?"),
    dict(qid="u008_q19", user=8, today="2024-12-31", type="compare", metric="sleep_duration", time="this_month", base="month:2024-06", op="diff", options="signed", w=0.5,
         vi="So với tháng 6, tháng này mỗi đêm tôi ngủ nhiều hơn hay ít hơn, khoảng bao nhiêu?", en="Compared with June, do I sleep more or less per night this month, and by about how much?"),
    dict(qid="u008_q20", user=8, today="2024-12-31", type="trend", metric="rem_percentage", time="range:2024-05-01..2024-12-31", op="trend", options="pct",
         vi="Từ tháng 5 tới giờ tỉ lệ ngủ REM của tôi có thay đổi gì không?", en="Since May, has my share of REM sleep changed?"),
    # ---------- user 9, today = Monday 2025-06-30 (data Jun-Aug 2023, then Aug 2024 on; active calories from February to May up ~50%)
    dict(qid="u009_q01", user=9, today="2025-06-30", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u009_q02", user=9, today="2025-06-30", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=4,
         vi="Tháng trước nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u009_q03", user=9, today="2025-06-30", type="value", metric="steps", time="day:2025-04-30", op="value", options="exact",
         vi="Hôm 30/4 tôi đi được bao nhiêu bước?", en="How many steps did I take on 30 April?"),
    dict(qid="u009_q04", user=9, today="2025-06-30", type="when", metric="active_burn", time="month:2025-04", op="argmax", options="dates",
         vi="Hồi tháng 4, hôm nào tôi đốt nhiều calo vận động nhất?", en="In April, on which day did I burn the most active calories?"),
    dict(qid="u009_q05", user=9, today="2025-06-30", type="when", metric="deep_percentage", time="last_month", op="argmax", options="dates",
         vi="Tháng trước đêm nào tỉ lệ ngủ sâu của tôi cao nhất?", en="Last month, which night had my highest share of deep sleep?"),
    dict(qid="u009_q06", user=9, today="2025-06-30", type="count", metric="steps", time="last_month", op="count", cmp=">", thr=10000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi được trên 10.000 bước?", en="Last month, on how many days did I walk more than 10,000 steps?"),
    dict(qid="u009_q07", user=9, today="2025-06-30", type="count", metric="steps", time="this_month", op="count", cmp=">", thr=12000, options="counts",
         vi="Tháng này có mấy ngày tôi đi trên 12.000 bước?", en="This month, on how many days did I walk more than 12,000 steps?"),
    dict(qid="u009_q08", user=9, today="2025-06-30", type="compare", metric="steps", time="this_month", base="month:2025-02", op="compare", options="pct",
         vi="So với tháng 2, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with February, am I walking more or less this month?"),
    dict(qid="u009_q09", user=9, today="2025-06-30", type="compare", metric="deep_percentage", time="this_month", base="month:2025-03", op="compare", options="pct",
         vi="Tỉ lệ ngủ sâu tháng này của tôi so với tháng 3 tăng hay giảm?", en="Has my share of deep sleep this month gone up or down compared with March?"),
    dict(qid="u009_q10", user=9, today="2025-06-30", type="compare", metric="active_burn", time="last_month", base="month:2025-02", op="compare", options="pct",
         vi="Tháng trước tôi đốt calo vận động nhiều hơn hay ít hơn so với tháng 2?", en="Last month, did I burn more or fewer active calories than in February?"),
    dict(qid="u009_q11", user=9, today="2025-06-30", type="compare", metric="steps", time="last_month", base="month:2024-08", op="compare", options="pct",
         vi="So với tháng 8 năm ngoái, tháng trước tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with last August, did I walk more or less last month?"),
    # ---------- user 9, today = Wednesday 2025-12-31 (no steps in November, no RHR in October-November; active calories
    # change scale from 08/10/2025 (device change), so no active-calorie questions here)
    dict(qid="u009_q12", user=9, today="2025-12-31", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u009_q13", user=9, today="2025-12-31", type="value", metric="steps", time="day:2025-12-25", op="value", options="exact",
         vi="Hôm Giáng sinh tôi đi được bao nhiêu bước?", en="How many steps did I take on Christmas Day?"),
    dict(qid="u009_q14", user=9, today="2025-12-31", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u009_q15", user=9, today="2025-12-31", type="when", metric="sleep_duration", time="last_month", op="argmax", options="dates",
         vi="Tháng trước đêm nào tôi ngủ dài nhất?", en="Last month, which night did I sleep the longest?"),
    dict(qid="u009_q16", user=9, today="2025-12-31", type="count", metric="sleep_duration", time="this_month", op="count", cmp="<", thr=6.5, options="counts",
         vi="Tháng này có mấy đêm tôi ngủ chưa tới 6 tiếng rưỡi?", en="This month, on how many nights did I sleep less than 6.5 hours?"),
    dict(qid="u009_q17", user=9, today="2025-12-31", type="count", metric="sleep_duration", time="last_month", op="count", cmp="<", thr=7, options="counts",
         vi="Tháng trước có mấy đêm tôi ngủ dưới 7 tiếng?", en="Last month, on how many nights did I sleep less than 7 hours?"),
    dict(qid="u009_q18", user=9, today="2025-12-31", type="compare", metric="rhr", time="this_month", base="month:2025-01", op="diff", options="signed", w=2,
         vi="Nhịp tim nghỉ tháng này của tôi so với hồi tháng 1 cao hơn hay thấp hơn, khoảng mấy nhịp?",
         en="Is my resting heart rate this month higher or lower than in January, and by about how many beats?"),
    dict(qid="u009_q19", user=9, today="2025-12-31", type="trend", metric="sleep_duration", time="range:2025-01-01..2025-12-31", op="trend", options="pct",
         vi="Từ đầu năm tới giờ thời gian ngủ của tôi tăng hay giảm?", en="Since the start of the year, has my sleep time gone up or down?"),
    dict(qid="u009_q20", user=9, today="2025-12-31", type="trend", metric="steps", time="range:2025-04-01..2025-12-31", op="trend", options="pct",
         vi="Từ tháng 4 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since April, has my daily step count gone up or down?"),
    # ---------- user 10, today = Thursday 2025-07-31 (RHR back down from ~62-64 in Feb-Apr to ~55; active calories up since April)
    dict(qid="u010_q01", user=10, today="2025-07-31", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u010_q02", user=10, today="2025-07-31", type="value", metric="steps", time="day:2025-07-04", op="value", options="exact",
         vi="Hôm 4/7 tôi đi được bao nhiêu bước?", en="How many steps did I take on the 4th of July?"),
    dict(qid="u010_q03", user=10, today="2025-07-31", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u010_q04", user=10, today="2025-07-31", type="when", metric="rhr", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào nhịp tim nghỉ của tôi cao nhất?", en="This month, on which day was my resting heart rate highest?"),
    dict(qid="u010_q05", user=10, today="2025-07-31", type="count", metric="active_burn", time="this_month", op="count", cmp=">", thr=600, options="counts",
         vi="Tháng này có mấy ngày tôi đốt trên 600 calo vận động?", en="This month, on how many days did I burn more than 600 active calories?"),
    dict(qid="u010_q06", user=10, today="2025-07-31", type="count", metric="steps", time="last_month", op="count", cmp=">", thr=6000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi được trên 6.000 bước?", en="Last month, on how many days did I walk more than 6,000 steps?"),
    dict(qid="u010_q07", user=10, today="2025-07-31", type="compare", metric="steps", time="last_month", base="month:2025-05", op="compare", options="pct",
         vi="Tháng trước tôi đi bộ nhiều hơn hay ít hơn so với tháng 5?", en="Last month, did I walk more or less than in May?"),
    dict(qid="u010_q08", user=10, today="2025-07-31", type="compare", metric="steps", time="this_month", base="last_month", op="compare", options="pct",
         vi="Tháng này tôi đi bộ nhiều hơn hay ít hơn tháng trước?", en="Am I walking more or less this month than last month?"),
    dict(qid="u010_q09", user=10, today="2025-07-31", type="trend", metric="active_burn", time="range:2025-02-01..2025-07-31", op="trend", options="pct",
         vi="Từ tháng 2 tới giờ lượng calo vận động mỗi ngày của tôi tăng hay giảm?", en="Since February, have my daily active calories gone up or down?"),
    dict(qid="u010_q10", user=10, today="2025-07-31", type="trend", metric="steps", time="range:2024-11-01..2025-07-31", op="trend", options="pct",
         vi="Từ tháng 11 năm ngoái tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since last November, has my daily step count gone up or down?"),
    # ---------- user 10, today = Friday 2025-01-31 (steps fell from ~6k in August to ~2.5-3.5k in December-January)
    dict(qid="u010_q11", user=10, today="2025-01-31", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u010_q12", user=10, today="2025-01-31", type="value", metric="steps", time="day:2024-12-25", op="value", options="exact",
         vi="Hôm Giáng sinh tôi đi được bao nhiêu bước?", en="How many steps did I take on Christmas Day?"),
    dict(qid="u010_q13", user=10, today="2025-01-31", type="value", metric="sleep_duration", time="this_month", op="mean", options="bins", w=0.5,
         vi="Tháng này mỗi đêm tôi ngủ trung bình khoảng mấy tiếng?", en="This month, about how many hours do I sleep per night on average?"),
    dict(qid="u010_q14", user=10, today="2025-01-31", type="when", metric="deep_percentage", time="this_month", op="argmax", options="dates",
         vi="Tháng này đêm nào tỉ lệ ngủ sâu của tôi cao nhất?", en="This month, which night had my highest share of deep sleep?"),
    dict(qid="u010_q15", user=10, today="2025-01-31", type="when", metric="active_burn", time="month:2024-09", op="argmax", options="dates",
         vi="Hồi tháng 9, hôm nào tôi đốt nhiều calo vận động nhất?", en="In September, on which day did I burn the most active calories?"),
    dict(qid="u010_q16", user=10, today="2025-01-31", type="count", metric="active_burn", time="month:2024-09", op="count", cmp=">", thr=600, options="counts",
         vi="Hồi tháng 9 có mấy ngày tôi đốt trên 600 calo vận động?", en="In September, on how many days did I burn more than 600 active calories?"),
    dict(qid="u010_q17", user=10, today="2025-01-31", type="count", metric="steps", time="month:2024-11", op="count", cmp=">", thr=6000, options="counts",
         vi="Hồi tháng 11 có mấy ngày tôi đi trên 6.000 bước?", en="In November, on how many days did I walk more than 6,000 steps?"),
    dict(qid="u010_q18", user=10, today="2025-01-31", type="compare", metric="steps", time="month:2024-11", base="month:2024-08", op="compare", options="pct",
         vi="Hồi tháng 11 tôi đi bộ nhiều hơn hay ít hơn so với tháng 8?", en="In November, did I walk more or less than in August?"),
    dict(qid="u010_q19", user=10, today="2025-01-31", type="compare", metric="rhr", time="last_month", base="month:2024-09", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng trước của tôi so với tháng 9 tăng hay giảm?", en="Was my resting heart rate last month higher or lower than in September?"),
    dict(qid="u010_q20", user=10, today="2025-01-31", type="trend", metric="steps", time="range:2024-08-01..2025-01-31", op="trend", options="pct",
         vi="Từ tháng 8 năm ngoái tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since last August, has my daily step count gone up or down?"),
    # ---------- user 11, today = Monday 2024-09-30 (only steps and RHR are usable: HRV has device spikes of 200-364 ms,
    # sleep is sparse and always efficiency 1.0, no active calories; no data Feb-Mar and Nov-Dec 2024)
    dict(qid="u011_q01", user=11, today="2024-09-30", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u011_q02", user=11, today="2024-09-30", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u011_q03", user=11, today="2024-09-30", type="value", metric="rhr", time="this_month", op="mean", options="bins", w=4,
         vi="Tháng này nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="This month, roughly what is my average resting heart rate?"),
    dict(qid="u011_q04", user=11, today="2024-09-30", type="value", metric="steps", time="month:2024-06", op="mean", options="bins", w=1000,
         vi="Hồi tháng 6 trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="In June, roughly how many steps did I take per day on average?"),
    dict(qid="u011_q05", user=11, today="2024-09-30", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u011_q06", user=11, today="2024-09-30", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u011_q07", user=11, today="2024-09-30", type="count", metric="steps", time="month:2024-06", op="count", cmp=">", thr=12000, options="counts",
         vi="Hồi tháng 6 có mấy ngày tôi đi trên 12.000 bước?", en="In June, on how many days did I walk more than 12,000 steps?"),
    dict(qid="u011_q08", user=11, today="2024-09-30", type="count", metric="steps", time="last_month", op="count", cmp="<", thr=5000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi chưa tới 5.000 bước?", en="Last month, on how many days did I walk fewer than 5,000 steps?"),
    dict(qid="u011_q09", user=11, today="2024-09-30", type="compare", metric="steps", time="this_month", base="month:2024-07", op="compare", options="pct",
         vi="So với tháng 7, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with July, am I walking more or less this month?"),
    dict(qid="u011_q10", user=11, today="2024-09-30", type="compare", metric="rhr", time="this_month", base="month:2024-05", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với hồi tháng 5 có khác gì không?", en="Is my resting heart rate this month any different from May?"),
    # ---------- user 11, today = Friday 2025-02-28 (steps ~6k, down from ~9.7k in July 2024; RHR ~69-70, up from ~66)
    dict(qid="u011_q11", user=11, today="2025-02-28", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u011_q12", user=11, today="2025-02-28", type="value", metric="rhr", time="this_month", op="mean", options="bins", w=2,
         vi="Tháng này nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="This month, roughly what is my average resting heart rate?"),
    dict(qid="u011_q13", user=11, today="2025-02-28", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u011_q14", user=11, today="2025-02-28", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u011_q15", user=11, today="2025-02-28", type="count", metric="steps", time="month:2024-05", op="count", cmp=">", thr=12000, options="counts",
         vi="Hồi tháng 5 năm ngoái có mấy ngày tôi đi trên 12.000 bước?", en="Last May, on how many days did I walk more than 12,000 steps?"),
    dict(qid="u011_q16", user=11, today="2025-02-28", type="count", metric="steps", time="last_month", op="count", cmp=">", thr=8000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi được trên 8.000 bước?", en="Last month, on how many days did I walk more than 8,000 steps?"),
    dict(qid="u011_q17", user=11, today="2025-02-28", type="compare", metric="steps", time="this_month", base="month:2024-05", op="compare", options="pct",
         vi="So với tháng 5 năm ngoái, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with last May, am I walking more or less this month?"),
    dict(qid="u011_q18", user=11, today="2025-02-28", type="compare", metric="rhr", time="this_month", base="month:2024-09", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 9 năm ngoái tăng hay giảm?", en="Is my resting heart rate this month higher or lower than last September?"),
    dict(qid="u011_q19", user=11, today="2025-02-28", type="compare", metric="rhr", time="last_month", base="month:2024-05", op="diff", options="signed", w=2,
         vi="Nhịp tim nghỉ tháng trước của tôi so với hồi tháng 5 năm ngoái cao hơn hay thấp hơn, khoảng mấy nhịp?",
         en="Was my resting heart rate last month higher or lower than last May, and by about how many beats?"),
    dict(qid="u011_q20", user=11, today="2025-02-28", type="trend", metric="steps", time="range:2024-07-01..2025-02-28", op="trend", options="pct",
         vi="Từ tháng 7 năm ngoái tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since last July, has my daily step count gone up or down?"),
    # ---------- user 12, today = Tuesday 2024-12-31 (steps up from ~5k in June-July to ~8k in Nov-Dec; RHR down from ~76 in August)
    dict(qid="u012_q01", user=12, today="2024-12-31", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u012_q02", user=12, today="2024-12-31", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u012_q03", user=12, today="2024-12-31", type="value", metric="active_burn", time="last_month", op="mean", options="bins", w=100,
         vi="Tháng trước trung bình mỗi ngày tôi đốt khoảng bao nhiêu calo vận động?", en="Last month, roughly how many active calories did I burn per day on average?"),
    dict(qid="u012_q04", user=12, today="2024-12-31", type="when", metric="steps", time="month:2024-08", op="argmax", options="dates",
         vi="Hồi tháng 8, hôm nào tôi đi bộ nhiều nhất?", en="In August, on which day did I walk the most?"),
    dict(qid="u012_q05", user=12, today="2024-12-31", type="when", metric="steps", time="month:2024-09", op="argmax", options="dates",
         vi="Hồi tháng 9, hôm nào tôi đi bộ nhiều nhất?", en="In September, on which day did I walk the most?"),
    dict(qid="u012_q06", user=12, today="2024-12-31", type="count", metric="active_burn", time="month:2024-09", op="count", cmp=">", thr=500, options="counts",
         vi="Hồi tháng 9 có mấy ngày tôi đốt trên 500 calo vận động?", en="In September, on how many days did I burn more than 500 active calories?"),
    dict(qid="u012_q07", user=12, today="2024-12-31", type="count", metric="active_burn", time="month:2024-10", op="count", cmp=">", thr=400, options="counts",
         vi="Hồi tháng 10 có mấy ngày tôi đốt trên 400 calo vận động?", en="In October, on how many days did I burn more than 400 active calories?"),
    dict(qid="u012_q08", user=12, today="2024-12-31", type="compare", metric="steps", time="this_month", base="month:2024-07", op="compare", options="pct",
         vi="So với tháng 7, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with July, am I walking more or less this month?"),
    dict(qid="u012_q09", user=12, today="2024-12-31", type="compare", metric="rhr", time="this_month", base="month:2024-06", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với hồi tháng 6 có khác gì không?", en="Is my resting heart rate this month any different from June?"),
    dict(qid="u012_q10", user=12, today="2024-12-31", type="trend", metric="steps", time="range:2024-07-01..2024-12-31", op="trend", options="pct",
         vi="Từ tháng 7 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since July, has my daily step count gone up or down?"),
    dict(qid="u012_q11", user=12, today="2024-12-31", type="trend", metric="rhr", time="range:2024-08-01..2024-12-31", op="trend", options="pct",
         vi="Từ tháng 8 tới giờ nhịp tim nghỉ của tôi tăng hay giảm?", en="Since August, has my resting heart rate gone up or down?"),
    # ---------- user 12, today = Monday 2025-05-26 (no data after 25/05; steps down to ~4k, RHR up to ~78)
    dict(qid="u012_q12", user=12, today="2025-05-26", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u012_q13", user=12, today="2025-05-26", type="value", metric="active_burn", time="this_month", op="mean", options="bins", w=100,
         vi="Tháng này trung bình mỗi ngày tôi đốt khoảng bao nhiêu calo vận động?", en="This month, roughly how many active calories do I burn per day on average?"),
    dict(qid="u012_q14", user=12, today="2025-05-26", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u012_q15", user=12, today="2025-05-26", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u012_q16", user=12, today="2025-05-26", type="count", metric="steps", time="last_month", op="count", cmp=">", thr=8000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi trên 8.000 bước?", en="Last month, on how many days did I walk more than 8,000 steps?"),
    dict(qid="u012_q17", user=12, today="2025-05-26", type="count", metric="active_burn", time="last_month", op="count", cmp=">", thr=400, options="counts",
         vi="Tháng trước có mấy ngày tôi đốt trên 400 calo vận động?", en="Last month, on how many days did I burn more than 400 active calories?"),
    dict(qid="u012_q18", user=12, today="2025-05-26", type="compare", metric="rhr", time="this_month", base="month:2024-11", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 11 năm ngoái tăng hay giảm?", en="Is my resting heart rate this month higher or lower than last November?"),
    dict(qid="u012_q19", user=12, today="2025-05-26", type="compare", metric="active_burn", time="last_month", base="month:2024-07", op="compare", options="pct",
         vi="Tháng trước tôi đốt calo vận động nhiều hơn hay ít hơn so với tháng 7 năm ngoái?", en="Last month, did I burn more or fewer active calories than last July?"),
    dict(qid="u012_q20", user=12, today="2025-05-26", type="trend", metric="steps", time="range:2025-01-01..2025-05-26", op="trend", options="pct",
         vi="Từ đầu năm tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since the start of the year, has my daily step count gone up or down?"),
    # ---------- user 13, today = Sunday 2024-01-14 (data Oct 2022 - 13 Jan 2024; steps only from May 2023; no sleep stages;
    # steps down from ~6k in June to ~4.5k; RHR ~70, HRV low ~13 ms)
    dict(qid="u013_q01", user=13, today="2024-01-14", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u013_q02", user=13, today="2024-01-14", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u013_q03", user=13, today="2024-01-14", type="value", metric="hrv", time="last_month", op="mean", options="bins", w=10,
         vi="Tháng trước HRV trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average HRV?"),
    dict(qid="u013_q04", user=13, today="2024-01-14", type="value", metric="rhr", time="month:2023-10", op="mean", options="bins", w=4,
         vi="Hồi tháng 10 nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="In October, roughly what was my average resting heart rate?"),
    dict(qid="u013_q05", user=13, today="2024-01-14", type="when", metric="rhr", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào nhịp tim nghỉ của tôi cao nhất?", en="Last month, on which day was my resting heart rate highest?"),
    dict(qid="u013_q06", user=13, today="2024-01-14", type="when", metric="steps", time="month:2023-11", op="argmax", options="dates",
         vi="Hồi tháng 11, hôm nào tôi đi bộ nhiều nhất?", en="In November, on which day did I walk the most?"),
    dict(qid="u013_q07", user=13, today="2024-01-14", type="count", metric="hrv", time="month:2023-11", op="count", cmp="<", thr=10, options="counts",
         vi="Hồi tháng 11 có mấy hôm HRV của tôi dưới 10?", en="In November, on how many days was my HRV below 10?"),
    dict(qid="u013_q08", user=13, today="2024-01-14", type="count", metric="steps", time="month:2023-09", op="count", cmp=">", thr=6000, options="counts",
         vi="Hồi tháng 9 có mấy ngày tôi đi trên 6.000 bước?", en="In September, on how many days did I walk more than 6,000 steps?"),
    dict(qid="u013_q09", user=13, today="2024-01-14", type="compare", metric="rhr", time="this_month", base="month:2023-06", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 6 năm ngoái tăng hay giảm?", en="Is my resting heart rate this month higher or lower than last June?"),
    dict(qid="u013_q10", user=13, today="2024-01-14", type="compare", metric="hrv", time="last_month", base="month:2023-02", op="compare", options="pct",
         vi="HRV tháng trước của tôi so với hồi tháng 2 năm ngoái tăng hay giảm?", en="Was my HRV last month higher or lower than last February?"),
    dict(qid="u013_q11", user=13, today="2024-01-14", type="compare", metric="sleep_duration", time="this_month", base="month:2023-06", op="compare", options="pct",
         vi="So với tháng 6 năm ngoái, tháng này tôi ngủ nhiều hơn hay ít hơn?", en="Compared with last June, am I sleeping more or less this month?"),
    dict(qid="u013_q12", user=13, today="2024-01-14", type="compare", metric="steps", time="last_month", base="month:2023-06", op="compare", options="pct",
         vi="Tháng trước tôi đi bộ nhiều hơn hay ít hơn so với tháng 6?", en="Last month, did I walk more or less than in June?"),

    dict(qid="u013_q14", user=13, today="2024-01-14", type="trend", metric="steps", time="range:2023-06-01..2024-01-14", op="trend", options="pct",
         vi="Từ tháng 6 năm ngoái tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since last June, has my daily step count gone up or down?"),
    # ---------- user 13, today = Monday 2023-07-31 (no data on 30-31/07)
    dict(qid="u013_q15", user=13, today="2023-07-31", type="value", metric="hrv", time="this_month", op="mean", options="bins", w=10,
         vi="Tháng này HRV trung bình của tôi khoảng bao nhiêu?", en="This month, roughly what is my average HRV?"),
    dict(qid="u013_q16", user=13, today="2023-07-31", type="when", metric="hrv", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào HRV của tôi cao nhất?", en="This month, on which day was my HRV highest?"),
    dict(qid="u013_q17", user=13, today="2023-07-31", type="when", metric="rhr", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào nhịp tim nghỉ của tôi cao nhất?", en="Last month, on which day was my resting heart rate highest?"),
    dict(qid="u013_q18", user=13, today="2023-07-31", type="count", metric="hrv", time="last_month", op="count", cmp=">", thr=25, options="counts",
         vi="Tháng trước có mấy hôm HRV của tôi trên 25?", en="Last month, on how many days was my HRV above 25?"),
    dict(qid="u013_q19", user=13, today="2024-01-14", type="count", metric="hrv", time="month:2023-11", op="count", cmp=">", thr=20, options="counts",
         vi="Hồi tháng 11 có mấy hôm HRV của tôi trên 20?", en="In November, on how many days was my HRV above 20?"),
    # ---------- user 14, today = Tuesday 2025-01-14 (data Jan-May 2024 and Oct 2024 - 13 Jan 2025; no RHR, no sleep stages,
    # no active calories; steps under 2,500 on 37% of days; HRV only from May 2024 and very variable day to day)
    dict(qid="u014_q01", user=14, today="2025-01-14", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u014_q02", user=14, today="2025-01-14", type="value", metric="sleep_duration", time="yesterday", op="value", options="exact",
         vi="Đêm qua tôi ngủ được bao lâu?", en="How long did I sleep last night?"),
    dict(qid="u014_q03", user=14, today="2025-01-14", type="value", metric="hrv", time="last_month", op="mean", options="bins", w=20,
         vi="Tháng trước HRV trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average HRV?"),
    dict(qid="u014_q04", user=14, today="2025-01-14", type="when", metric="hrv", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào HRV của tôi cao nhất?", en="Last month, on which day was my HRV highest?"),
    dict(qid="u014_q05", user=14, today="2025-01-14", type="when", metric="sleep_duration", time="last_month", op="argmax", options="dates",
         vi="Tháng trước đêm nào tôi ngủ dài nhất?", en="Last month, which night did I sleep the longest?"),
    dict(qid="u014_q06", user=14, today="2025-01-14", type="count", metric="sleep_duration", time="last_month", op="count", cmp=">", thr=8.5, options="counts",
         vi="Tháng trước có mấy đêm tôi ngủ hơn 8 tiếng rưỡi?", en="Last month, on how many nights did I sleep more than 8.5 hours?"),
    dict(qid="u014_q07", user=14, today="2025-01-14", type="count", metric="hrv", time="month:2024-11", op="count", cmp="<", thr=30, options="counts",
         vi="Hồi tháng 11 có mấy hôm HRV của tôi dưới 30?", en="In November, on how many days was my HRV below 30?"),
    dict(qid="u014_q08", user=14, today="2025-01-14", type="count", metric="sleep_duration", time="month:2024-11", op="count", cmp=">", thr=7.5, options="counts",
         vi="Hồi tháng 11 có mấy đêm tôi ngủ hơn 7 tiếng rưỡi?", en="In November, on how many nights did I sleep more than 7.5 hours?"),
    dict(qid="u014_q09", user=14, today="2025-01-14", type="compare", metric="hrv", time="last_month", base="month:2024-05", op="compare", options="pct",
         vi="HRV tháng trước của tôi so với hồi tháng 5 tăng hay giảm?", en="Was my HRV last month higher or lower than in May?"),
    # ---------- user 14, today = Tuesday 2024-04-30 (only steps and sleep are recorded at this time)
    dict(qid="u014_q10", user=14, today="2024-04-30", type="value", metric="sleep_duration", time="yesterday", op="value", options="exact",
         vi="Đêm qua tôi ngủ được bao lâu?", en="How long did I sleep last night?"),
    dict(qid="u014_q11", user=14, today="2024-04-30", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u014_q12", user=14, today="2024-04-30", type="when", metric="sleep_duration", time="last_month", op="argmax", options="dates",
         vi="Tháng trước đêm nào tôi ngủ dài nhất?", en="Last month, which night did I sleep the longest?"),
    dict(qid="u014_q13", user=14, today="2024-04-30", type="count", metric="sleep_duration", time="this_month", op="count", cmp="<", thr=7.5, options="counts",
         vi="Tháng này có mấy đêm tôi ngủ chưa tới 7 tiếng rưỡi?", en="This month, on how many nights did I sleep less than 7.5 hours?"),
    dict(qid="u014_q14", user=14, today="2024-04-30", type="compare", metric="sleep_duration", time="last_month", base="month:2024-02", op="compare", options="pct",
         vi="Tháng trước tôi ngủ nhiều hơn hay ít hơn so với tháng 2?", en="Last month, did I sleep more or less than in February?"),
    # ---------- user 15, today = Thursday 2023-11-30 (very active: steps ~9k in July-August, ~16k in November; RHR ~58)
    dict(qid="u015_q01", user=15, today="2023-11-30", type="value", metric="steps", time="month:2023-09", op="mean", options="bins", w=2000,
         vi="Hồi tháng 9 trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="In September, roughly how many steps did I take per day on average?"),
    dict(qid="u015_q02", user=15, today="2023-11-30", type="value", metric="hrv", time="last_month", op="mean", options="bins", w=10,
         vi="Tháng trước HRV trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average HRV?"),
    dict(qid="u015_q03", user=15, today="2023-11-30", type="value", metric="hrv", time="month:2023-07", op="mean", options="bins", w=10,
         vi="Hồi tháng 7 HRV trung bình của tôi khoảng bao nhiêu?", en="In July, roughly what was my average HRV?"),
    dict(qid="u015_q04", user=15, today="2023-11-30", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u015_q05", user=15, today="2023-11-30", type="when", metric="sleep_duration", time="month:2023-08", op="argmax", options="dates",
         vi="Hồi tháng 8, đêm nào tôi ngủ dài nhất?", en="In August, which night did I sleep the longest?"),
    dict(qid="u015_q06", user=15, today="2023-11-30", type="count", metric="sleep_duration", time="last_month", op="count", cmp=">", thr=9, options="counts",
         vi="Tháng trước có mấy đêm tôi ngủ hơn 9 tiếng?", en="Last month, on how many nights did I sleep more than 9 hours?"),
    dict(qid="u015_q07", user=15, today="2023-11-30", type="count", metric="steps", time="month:2023-08", op="count", cmp=">", thr=12000, options="counts",
         vi="Hồi tháng 8 có mấy ngày tôi đi trên 12.000 bước?", en="In August, on how many days did I walk more than 12,000 steps?"),
    dict(qid="u015_q08", user=15, today="2023-11-30", type="compare", metric="steps", time="this_month", base="last_month", op="compare", options="pct",
         vi="Tháng này tôi đi bộ nhiều hơn hay ít hơn tháng trước?", en="Am I walking more or less this month than last month?"),
    dict(qid="u015_q09", user=15, today="2023-11-30", type="compare", metric="rhr", time="this_month", base="month:2023-07", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với hồi tháng 7 có khác gì không?", en="Is my resting heart rate this month any different from July?"),
    dict(qid="u015_q10", user=15, today="2023-11-30", type="trend", metric="steps", time="range:2023-07-01..2023-11-30", op="trend", options="pct",
         vi="Từ tháng 7 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since July, has my daily step count gone up or down?"),
    dict(qid="u015_q11", user=15, today="2023-11-30", type="trend", metric="hrv", time="range:2023-08-01..2023-11-30", op="trend", options="pct",
         vi="Từ tháng 8 tới giờ HRV của tôi tăng hay giảm?", en="Since August, has my HRV gone up or down?"),
    # ---------- user 15, today = Saturday 2024-08-31 (new device from May 2024 with sleep stages; no data Mar-Apr and Oct-Dec 2024)
    dict(qid="u015_q12", user=15, today="2024-08-31", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u015_q13", user=15, today="2024-08-31", type="value", metric="sleep_duration", time="yesterday", op="value", options="exact",
         vi="Đêm qua tôi ngủ được bao lâu?", en="How long did I sleep last night?"),
    dict(qid="u015_q14", user=15, today="2024-08-31", type="value", metric="rhr", time="this_month", op="mean", options="bins", w=2,
         vi="Tháng này nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="This month, roughly what is my average resting heart rate?"),
    dict(qid="u015_q15", user=15, today="2024-08-31", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u015_q16", user=15, today="2024-08-31", type="when", metric="sleep_duration", time="month:2024-06", op="argmax", options="dates",
         vi="Hồi tháng 6, đêm nào tôi ngủ dài nhất?", en="In June, which night did I sleep the longest?"),
    dict(qid="u015_q17", user=15, today="2024-08-31", type="count", metric="steps", time="last_month", op="count", cmp=">", thr=12000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi trên 12.000 bước?", en="Last month, on how many days did I walk more than 12,000 steps?"),
    dict(qid="u015_q18", user=15, today="2024-08-31", type="count", metric="steps", time="this_month", op="count", cmp="<", thr=12000, options="counts",
         vi="Tháng này có mấy ngày tôi đi chưa tới 12.000 bước?", en="This month, on how many days did I walk fewer than 12,000 steps?"),
    dict(qid="u015_q19", user=15, today="2024-08-31", type="compare", metric="rhr", time="this_month", base="month:2024-06", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 6 tăng hay giảm?", en="Is my resting heart rate this month higher or lower than in June?"),
    dict(qid="u015_q20", user=15, today="2024-08-31", type="compare", metric="steps", time="last_month", base="month:2023-11", op="compare", options="pct",
         vi="Tháng trước tôi đi bộ nhiều hơn hay ít hơn so với tháng 11 năm ngoái?", en="Last month, did I walk more or less than last November?"),
    # ---------- user 16, today = Sunday 2025-11-30. Device change on 21/04/2025: sleep starts, HRV stops, steps jump from ~6k
    # to ~10-12k, so nothing is compared across that date. This part only uses May-Nov 2025.
    dict(qid="u016_q01", user=16, today="2025-11-30", type="value", metric="steps", time="last_month", op="mean", options="bins", w=1000,
         vi="Tháng trước trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="Last month, roughly how many steps did I take per day on average?"),
    dict(qid="u016_q02", user=16, today="2025-11-30", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=4,
         vi="Tháng trước nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u016_q03", user=16, today="2025-11-30", type="value", metric="sleep_duration", time="this_month", op="mean", options="bins", w=0.5,
         vi="Tháng này mỗi đêm tôi ngủ trung bình khoảng mấy tiếng?", en="This month, about how many hours do I sleep per night on average?"),
    dict(qid="u016_q04", user=16, today="2025-11-30", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u016_q05", user=16, today="2025-11-30", type="when", metric="sleep_duration", time="month:2025-06", op="argmax", options="dates",
         vi="Hồi tháng 6, đêm nào tôi ngủ dài nhất?", en="In June, which night did I sleep the longest?"),
    dict(qid="u016_q06", user=16, today="2025-11-30", type="when", metric="steps", time="month:2025-09", op="argmax", options="dates",
         vi="Hồi tháng 9, hôm nào tôi đi bộ nhiều nhất?", en="In September, on which day did I walk the most?"),
    dict(qid="u016_q07", user=16, today="2025-11-30", type="count", metric="steps", time="last_month", op="count", cmp=">", thr=10000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi trên 10.000 bước?", en="Last month, on how many days did I walk more than 10,000 steps?"),
    dict(qid="u016_q08", user=16, today="2025-11-30", type="count", metric="sleep_duration", time="last_month", op="count", cmp=">", thr=8, options="counts",
         vi="Tháng trước có mấy đêm tôi ngủ hơn 8 tiếng?", en="Last month, on how many nights did I sleep more than 8 hours?"),
    dict(qid="u016_q09", user=16, today="2025-11-30", type="count", metric="sleep_duration", time="this_month", op="count", cmp=">", thr=7.5, options="counts",
         vi="Tháng này có mấy đêm tôi ngủ hơn 7 tiếng rưỡi?", en="This month, on how many nights did I sleep more than 7.5 hours?"),
    dict(qid="u016_q10", user=16, today="2025-11-30", type="compare", metric="steps", time="this_month", base="last_month", op="compare", options="pct",
         vi="Tháng này tôi đi bộ nhiều hơn hay ít hơn tháng trước?", en="Am I walking more or less this month than last month?"),
    dict(qid="u016_q11", user=16, today="2025-11-30", type="compare", metric="steps", time="last_month", base="month:2025-07", op="compare", options="pct",
         vi="Tháng trước tôi đi bộ nhiều hơn hay ít hơn so với tháng 7?", en="Last month, did I walk more or less than in July?"),
    dict(qid="u016_q12", user=16, today="2025-11-30", type="compare", metric="steps", time="this_month", base="month:2025-08", op="compare", options="pct",
         vi="So với tháng 8, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with August, am I walking more or less this month?"),
    # ---------- user 16, today = Friday 2025-01-31 (old device: steps ~5-7k, RHR, HRV, no sleep)
    dict(qid="u016_q13", user=16, today="2025-01-31", type="value", metric="steps", time="yesterday", op="value", options="exact",
         vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
    dict(qid="u016_q14", user=16, today="2025-01-31", type="value", metric="rhr", time="yesterday", op="value", options="exact",
         vi="Nhịp tim nghỉ của tôi hôm qua là bao nhiêu?", en="What was my resting heart rate yesterday?"),
    dict(qid="u016_q15", user=16, today="2025-01-31", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u016_q16", user=16, today="2025-01-31", type="when", metric="steps", time="month:2024-11", op="argmax", options="dates",
         vi="Hồi tháng 11, hôm nào tôi đi bộ nhiều nhất?", en="In November, on which day did I walk the most?"),
    dict(qid="u016_q17", user=16, today="2025-01-31", type="count", metric="steps", time="month:2024-11", op="count", cmp=">", thr=8000, options="counts",
         vi="Hồi tháng 11 có mấy ngày tôi đi trên 8.000 bước?", en="In November, on how many days did I walk more than 8,000 steps?"),
    dict(qid="u016_q18", user=16, today="2025-01-31", type="compare", metric="steps", time="this_month", base="month:2024-11", op="compare", options="pct",
         vi="So với tháng 11, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with November, am I walking more or less this month?"),
    # ---------- user 17, today = Saturday 2024-08-31. Only Oct 2023 - Sep 2024 is used: in Jan-Jun 2025 RHR jumps from ~42 to
    # ~55 and deep sleep swings 3-36% (device/algorithm change), and deep/REM are erratic throughout, so they are not asked.
    dict(qid="u017_q01", user=17, today="2024-08-31", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=2,
         vi="Tháng trước nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u017_q02", user=17, today="2024-08-31", type="value", metric="avg_stress_level", time="this_month", op="mean", options="bins", w=5,
         vi="Tháng này mức stress trung bình của tôi khoảng bao nhiêu?", en="This month, roughly what is my average stress level?"),
    dict(qid="u017_q03", user=17, today="2024-08-31", type="value", metric="steps", time="month:2024-04", op="mean", options="bins", w=1000,
         vi="Hồi tháng 4 trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="In April, roughly how many steps did I take per day on average?"),
    dict(qid="u017_q04", user=17, today="2024-08-31", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u017_q05", user=17, today="2024-08-31", type="when", metric="active_burn", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đốt nhiều calo vận động nhất?", en="This month, on which day did I burn the most active calories?"),
    dict(qid="u017_q06", user=17, today="2024-08-31", type="when", metric="avg_stress_level", time="month:2024-06", op="argmax", options="dates",
         vi="Hồi tháng 6, hôm nào tôi căng thẳng nhất?", en="In June, on which day was I most stressed?"),
    dict(qid="u017_q07", user=17, today="2024-08-31", type="count", metric="steps", time="last_month", op="count", cmp="<", thr=5000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi chưa tới 5.000 bước?", en="Last month, on how many days did I walk fewer than 5,000 steps?"),
    dict(qid="u017_q08", user=17, today="2024-08-31", type="count", metric="avg_stress_level", time="this_month", op="count", cmp="<", thr=20, options="counts",
         vi="Tháng này có mấy hôm mức stress của tôi dưới 20?", en="This month, on how many days was my stress level below 20?"),
    dict(qid="u017_q09", user=17, today="2024-08-31", type="compare", metric="rhr", time="this_month", base="month:2023-10", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 10 năm ngoái tăng hay giảm?", en="Is my resting heart rate this month higher or lower than last October?"),
    dict(qid="u017_q10", user=17, today="2024-08-31", type="compare", metric="avg_stress_level", time="last_month", base="month:2023-10", op="compare", options="pct",
         vi="Mức stress tháng trước của tôi so với tháng 10 năm ngoái tăng hay giảm?", en="Was my stress level last month higher or lower than last October?"),
    dict(qid="u017_q11", user=17, today="2024-08-31", type="compare", metric="steps", time="this_month", base="month:2023-11", op="compare", options="pct",
         vi="So với tháng 11 năm ngoái, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with last November, am I walking more or less this month?"),
    dict(qid="u017_q12", user=17, today="2024-08-31", type="trend", metric="steps", time="range:2024-04-01..2024-08-31", op="trend", options="pct",
         vi="Từ tháng 4 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since April, has my daily step count gone up or down?"),
    # ---------- user 17, today = Thursday 2024-02-29
    dict(qid="u017_q13", user=17, today="2024-02-29", type="value", metric="steps", time="month:2023-11", op="mean", options="bins", w=1000,
         vi="Hồi tháng 11 trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="In November, roughly how many steps did I take per day on average?"),
    dict(qid="u017_q14", user=17, today="2024-02-29", type="value", metric="sleep_duration", time="month:2023-10", op="mean", options="bins", w=0.5,
         vi="Hồi tháng 10 mỗi đêm tôi ngủ trung bình khoảng mấy tiếng?", en="In October, about how many hours did I sleep per night on average?"),
    dict(qid="u017_q15", user=17, today="2024-02-29", type="value", metric="avg_stress_level", time="last_month", op="mean", options="bins", w=5,
         vi="Tháng trước mức stress trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average stress level?"),
    dict(qid="u017_q16", user=17, today="2024-02-29", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u017_q17", user=17, today="2024-02-29", type="count", metric="steps", time="month:2023-12", op="count", cmp="<", thr=5000, options="counts",
         vi="Hồi tháng 12 có mấy ngày tôi đi chưa tới 5.000 bước?", en="In December, on how many days did I walk fewer than 5,000 steps?"),
    dict(qid="u017_q18", user=17, today="2024-02-29", type="count", metric="active_burn", time="last_month", op="count", cmp=">", thr=500, options="counts",
         vi="Tháng trước có mấy ngày tôi đốt trên 500 calo vận động?", en="Last month, on how many days did I burn more than 500 active calories?"),
    dict(qid="u017_q19", user=17, today="2024-02-29", type="compare", metric="avg_stress_level", time="this_month", base="month:2023-11", op="compare", options="pct",
         vi="Mức stress tháng này của tôi so với tháng 11 tăng hay giảm?", en="Is my stress level this month higher or lower than in November?"),
    dict(qid="u017_q20", user=17, today="2024-02-29", type="trend", metric="rhr", time="range:2023-11-01..2024-02-29", op="trend", options="pct",
         vi="Từ tháng 11 tới giờ nhịp tim nghỉ của tôi tăng hay giảm?", en="Since November, has my resting heart rate gone up or down?"),
    # ---------- user 18, today = Saturday 2024-11-30 (very active 62-year-old: steps ~9k in March 2024 up to ~21k in November)
    dict(qid="u018_q01", user=18, today="2024-11-30", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=2,
         vi="Tháng trước nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u018_q02", user=18, today="2024-11-30", type="value", metric="active_burn", time="month:2024-09", op="mean", options="bins", w=100,
         vi="Hồi tháng 9 trung bình mỗi ngày tôi đốt khoảng bao nhiêu calo vận động?", en="In September, roughly how many active calories did I burn per day on average?"),
    dict(qid="u018_q03", user=18, today="2024-11-30", type="value", metric="hrv", time="month:2024-08", op="mean", options="bins", w=10,
         vi="Hồi tháng 8 HRV trung bình của tôi khoảng bao nhiêu?", en="In August, roughly what was my average HRV?"),
    dict(qid="u018_q04", user=18, today="2024-11-30", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u018_q05", user=18, today="2024-11-30", type="when", metric="sleep_duration", time="last_month", op="argmax", options="dates",
         vi="Tháng trước đêm nào tôi ngủ dài nhất?", en="Last month, which night did I sleep the longest?"),
    dict(qid="u018_q06", user=18, today="2024-11-30", type="when", metric="deep_percentage", time="this_month", op="argmax", options="dates",
         vi="Tháng này đêm nào tỉ lệ ngủ sâu của tôi cao nhất?", en="This month, which night had my highest share of deep sleep?"),
    dict(qid="u018_q07", user=18, today="2024-11-30", type="count", metric="deep_percentage", time="this_month", op="count", cmp="<", thr=10, options="counts",
         vi="Tháng này có mấy đêm tỉ lệ ngủ sâu của tôi dưới 10%?", en="This month, on how many nights was my deep sleep below 10%?"),
    dict(qid="u018_q08", user=18, today="2024-11-30", type="count", metric="steps", time="this_month", op="count", cmp="<", thr=15000, options="counts",
         vi="Tháng này có mấy ngày tôi đi chưa tới 15.000 bước?", en="This month, on how many days did I walk fewer than 15,000 steps?"),
    dict(qid="u018_q09", user=18, today="2024-11-30", type="compare", metric="rhr", time="last_month", base="month:2024-08", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng trước của tôi so với tháng 8 tăng hay giảm?", en="Was my resting heart rate last month higher or lower than in August?"),
    dict(qid="u018_q10", user=18, today="2024-11-30", type="compare", metric="hrv", time="last_month", base="month:2024-08", op="compare", options="pct",
         vi="HRV tháng trước của tôi so với tháng 8 tăng hay giảm?", en="Was my HRV last month higher or lower than in August?"),
    dict(qid="u018_q11", user=18, today="2024-11-30", type="trend", metric="steps", time="range:2024-04-01..2024-11-30", op="trend", options="pct",
         vi="Từ tháng 4 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since April, has my daily step count gone up or down?"),
    dict(qid="u018_q12", user=18, today="2024-11-30", type="trend", metric="deep_percentage", time="range:2024-08-01..2024-11-30", op="trend", options="pct",
         vi="Từ tháng 8 tới giờ tỉ lệ ngủ sâu của tôi tăng hay giảm?", en="Since August, has my share of deep sleep gone up or down?"),
    # ---------- user 18, today = Saturday 2025-05-31 (steps down from ~22k in December to ~10.5k)
    dict(qid="u018_q13", user=18, today="2025-05-31", type="value", metric="rem_percentage", time="this_month", op="mean", options="bins", w=2,
         vi="Tháng này giấc ngủ REM chiếm trung bình khoảng bao nhiêu phần trăm giấc ngủ của tôi?", en="This month, roughly what share of my sleep is REM on average?"),
    dict(qid="u018_q14", user=18, today="2025-05-31", type="value", metric="steps", time="month:2025-03", op="mean", options="bins", w=1000,
         vi="Hồi tháng 3 trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="In March, roughly how many steps did I take per day on average?"),
    dict(qid="u018_q15", user=18, today="2025-05-31", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u018_q16", user=18, today="2025-05-31", type="count", metric="steps", time="last_month", op="count", cmp="<", thr=8000, options="counts",
         vi="Tháng trước có mấy ngày tôi đi chưa tới 8.000 bước?", en="Last month, on how many days did I walk fewer than 8,000 steps?"),
    dict(qid="u018_q17", user=18, today="2025-05-31", type="count", metric="sleep_duration", time="month:2025-01", op="count", cmp=">", thr=8, options="counts",
         vi="Hồi tháng 1 có mấy đêm tôi ngủ hơn 8 tiếng?", en="In January, on how many nights did I sleep more than 8 hours?"),
    dict(qid="u018_q18", user=18, today="2025-05-31", type="compare", metric="deep_percentage", time="last_month", base="month:2025-01", op="compare", options="pct",
         vi="Tỉ lệ ngủ sâu tháng trước của tôi so với tháng 1 tăng hay giảm?", en="Was my share of deep sleep last month higher or lower than in January?"),
    dict(qid="u018_q19", user=18, today="2025-05-31", type="compare", metric="rhr", time="last_month", base="month:2024-10", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng trước của tôi so với tháng 10 năm ngoái tăng hay giảm?", en="Was my resting heart rate last month higher or lower than last October?"),
    dict(qid="u018_q20", user=18, today="2025-05-31", type="trend", metric="steps", time="range:2025-01-01..2025-05-31", op="trend", options="pct",
         vi="Từ đầu năm tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since the start of the year, has my daily step count gone up or down?"),
    # ---------- user 19, today = Friday 2023-06-30 (steps from ~4k in Jan-Feb 2023 to ~9k in May-June; RHR from ~70 to ~60-65).
    # She sleeps ~5 h a night, so about half her nights count as "partial" and sleep is not asked.
    dict(qid="u019_q01", user=19, today="2023-06-30", type="value", metric="steps", time="last_month", op="mean", options="bins", w=1000,
         vi="Tháng trước trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="Last month, roughly how many steps did I take per day on average?"),
    dict(qid="u019_q02", user=19, today="2023-06-30", type="value", metric="rhr", time="month:2023-04", op="mean", options="bins", w=4,
         vi="Hồi tháng 4 nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="In April, roughly what was my average resting heart rate?"),
    dict(qid="u019_q03", user=19, today="2023-06-30", type="value", metric="steps", time="month:2023-03", op="mean", options="bins", w=1000,
         vi="Hồi tháng 3 trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="In March, roughly how many steps did I take per day on average?"),
    dict(qid="u019_q04", user=19, today="2023-06-30", type="when", metric="steps", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đi bộ nhiều nhất?", en="Last month, which day did I walk the most?"),
    dict(qid="u019_q05", user=19, today="2023-06-30", type="when", metric="active_burn", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đốt nhiều calo vận động nhất?", en="This month, on which day did I burn the most active calories?"),
    dict(qid="u019_q06", user=19, today="2023-06-30", type="count", metric="steps", time="month:2023-03", op="count", cmp=">", thr=10000, options="counts",
         vi="Hồi tháng 3 có mấy ngày tôi đi trên 10.000 bước?", en="In March, on how many days did I walk more than 10,000 steps?"),
    dict(qid="u019_q07", user=19, today="2023-06-30", type="count", metric="active_burn", time="month:2023-02", op="count", cmp=">", thr=1000, options="counts",
         vi="Hồi tháng 2 có mấy ngày tôi đốt trên 1.000 calo vận động?", en="In February, on how many days did I burn more than 1,000 active calories?"),
    dict(qid="u019_q08", user=19, today="2023-06-30", type="compare", metric="rhr", time="last_month", base="month:2023-02", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng trước của tôi so với tháng 2 tăng hay giảm?", en="Was my resting heart rate last month higher or lower than in February?"),
    dict(qid="u019_q09", user=19, today="2023-06-30", type="compare", metric="rhr", time="this_month", base="month:2022-11", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 11 năm ngoái tăng hay giảm?", en="Is my resting heart rate this month higher or lower than last November?"),
    dict(qid="u019_q10", user=19, today="2023-06-30", type="trend", metric="steps", time="range:2023-03-01..2023-06-30", op="trend", options="pct",
         vi="Từ tháng 3 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since March, has my daily step count gone up or down?"),
    dict(qid="u019_q11", user=19, today="2023-06-30", type="trend", metric="active_burn", time="range:2023-02-01..2023-06-30", op="trend", options="pct",
         vi="Từ tháng 2 tới giờ lượng calo vận động mỗi ngày của tôi tăng hay giảm?", en="Since February, have my daily active calories gone up or down?"),
    # ---------- user 19, today = Friday 2024-05-31 (steps down from ~6k in January to ~3k in May)
    dict(qid="u019_q12", user=19, today="2024-05-31", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=2,
         vi="Tháng trước nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u019_q13", user=19, today="2024-05-31", type="value", metric="rhr", time="month:2024-03", op="mean", options="bins", w=2,
         vi="Hồi tháng 3 nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="In March, roughly what was my average resting heart rate?"),
    dict(qid="u019_q14", user=19, today="2024-05-31", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u019_q15", user=19, today="2024-05-31", type="when", metric="active_burn", time="last_month", op="argmax", options="dates",
         vi="Tháng trước hôm nào tôi đốt nhiều calo vận động nhất?", en="Last month, on which day did I burn the most active calories?"),
    dict(qid="u019_q16", user=19, today="2024-05-31", type="count", metric="steps", time="month:2024-03", op="count", cmp=">", thr=10000, options="counts",
         vi="Hồi tháng 3 có mấy ngày tôi đi trên 10.000 bước?", en="In March, on how many days did I walk more than 10,000 steps?"),
    dict(qid="u019_q17", user=19, today="2024-05-31", type="count", metric="active_burn", time="last_month", op="count", cmp=">", thr=1000, options="counts",
         vi="Tháng trước có mấy ngày tôi đốt trên 1.000 calo vận động?", en="Last month, on how many days did I burn more than 1,000 active calories?"),
    dict(qid="u019_q18", user=19, today="2024-05-31", type="compare", metric="active_burn", time="this_month", base="month:2024-02", op="compare", options="pct",
         vi="So với tháng 2, tháng này tôi đốt calo vận động nhiều hơn hay ít hơn?", en="Compared with February, am I burning more or fewer active calories this month?"),
    dict(qid="u019_q19", user=19, today="2024-05-31", type="compare", metric="rhr", time="this_month", base="month:2024-01", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 1 tăng hay giảm?", en="Is my resting heart rate this month higher or lower than in January?"),
    dict(qid="u019_q20", user=19, today="2024-05-31", type="trend", metric="steps", time="range:2024-01-01..2024-05-31", op="trend", options="pct",
         vi="Từ đầu năm tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since the start of the year, has my daily step count gone up or down?"),
    # ---------- user 20, today = Tuesday 2024-12-31 (athletic: RHR ~37-46; steps ~15k in Nov 2023 - Feb 2024, ~6k in March 2024,
    # ~10k in summer, ~7k in December; no data July 2022 - September 2023)
    dict(qid="u020_q01", user=20, today="2024-12-31", type="value", metric="avg_stress_level", time="this_month", op="mean", options="bins", w=5,
         vi="Tháng này mức stress trung bình của tôi khoảng bao nhiêu?", en="This month, roughly what is my average stress level?"),
    dict(qid="u020_q02", user=20, today="2024-12-31", type="value", metric="active_burn", time="month:2024-10", op="mean", options="bins", w=100,
         vi="Hồi tháng 10 trung bình mỗi ngày tôi đốt khoảng bao nhiêu calo vận động?", en="In October, roughly how many active calories did I burn per day on average?"),
    dict(qid="u020_q03", user=20, today="2024-12-31", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u020_q04", user=20, today="2024-12-31", type="when", metric="steps", time="month:2024-10", op="argmax", options="dates",
         vi="Hồi tháng 10, hôm nào tôi đi bộ nhiều nhất?", en="In October, on which day did I walk the most?"),
    dict(qid="u020_q05", user=20, today="2024-12-31", type="count", metric="avg_stress_level", time="last_month", op="count", cmp=">", thr=30, options="counts",
         vi="Tháng trước có mấy hôm mức stress của tôi trên 30?", en="Last month, on how many days was my stress level above 30?"),
    dict(qid="u020_q06", user=20, today="2024-12-31", type="count", metric="sleep_duration", time="month:2024-10", op="count", cmp=">", thr=7.5, options="counts",
         vi="Hồi tháng 10 có mấy đêm tôi ngủ hơn 7 tiếng rưỡi?", en="In October, on how many nights did I sleep more than 7.5 hours?"),
    dict(qid="u020_q07", user=20, today="2024-12-31", type="compare", metric="rhr", time="this_month", base="month:2024-01", op="compare", options="pct",
         vi="Nhịp tim nghỉ tháng này của tôi so với tháng 1 tăng hay giảm?", en="Is my resting heart rate this month higher or lower than in January?"),
    dict(qid="u020_q08", user=20, today="2024-12-31", type="compare", metric="avg_stress_level", time="this_month", base="month:2024-08", op="compare", options="pct",
         vi="Mức stress tháng này của tôi so với tháng 8 tăng hay giảm?", en="Is my stress level this month higher or lower than in August?"),
    dict(qid="u020_q09", user=20, today="2024-12-31", type="trend", metric="steps", time="range:2024-05-01..2024-12-31", op="trend", options="pct",
         vi="Từ tháng 5 tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since May, has my daily step count gone up or down?"),
    dict(qid="u020_q10", user=20, today="2024-12-31", type="trend", metric="active_burn", time="range:2024-05-01..2024-12-31", op="trend", options="pct",
         vi="Từ tháng 5 tới giờ lượng calo vận động mỗi ngày của tôi tăng hay giảm?", en="Since May, have my daily active calories gone up or down?"),
    # ---------- user 20, today = Monday 2025-06-30 (steps back up from ~7k in January to ~12k in June)
    dict(qid="u020_q11", user=20, today="2025-06-30", type="value", metric="steps", time="month:2025-04", op="mean", options="bins", w=1000,
         vi="Hồi tháng 4 trung bình mỗi ngày tôi đi khoảng bao nhiêu bước?", en="In April, roughly how many steps did I take per day on average?"),
    dict(qid="u020_q12", user=20, today="2025-06-30", type="value", metric="rhr", time="last_month", op="mean", options="bins", w=2,
         vi="Tháng trước nhịp tim nghỉ trung bình của tôi khoảng bao nhiêu?", en="Last month, roughly what was my average resting heart rate?"),
    dict(qid="u020_q13", user=20, today="2025-06-30", type="value", metric="avg_stress_level", time="month:2025-04", op="mean", options="bins", w=5,
         vi="Hồi tháng 4 mức stress trung bình của tôi khoảng bao nhiêu?", en="In April, roughly what was my average stress level?"),
    dict(qid="u020_q14", user=20, today="2025-06-30", type="when", metric="steps", time="this_month", op="argmax", options="dates",
         vi="Tháng này hôm nào tôi đi bộ nhiều nhất?", en="This month, which day did I walk the most?"),
    dict(qid="u020_q15", user=20, today="2025-06-30", type="when", metric="sleep_duration", time="last_month", op="argmax", options="dates",
         vi="Tháng trước đêm nào tôi ngủ dài nhất?", en="Last month, which night did I sleep the longest?"),
    dict(qid="u020_q16", user=20, today="2025-06-30", type="count", metric="steps", time="month:2025-03", op="count", cmp=">", thr=12000, options="counts",
         vi="Hồi tháng 3 có mấy ngày tôi đi trên 12.000 bước?", en="In March, on how many days did I walk more than 12,000 steps?"),
    dict(qid="u020_q17", user=20, today="2025-06-30", type="count", metric="avg_stress_level", time="last_month", op="count", cmp=">", thr=40, options="counts",
         vi="Tháng trước có mấy hôm mức stress của tôi trên 40?", en="Last month, on how many days was my stress level above 40?"),
    dict(qid="u020_q18", user=20, today="2025-06-30", type="compare", metric="steps", time="this_month", base="month:2025-04", op="compare", options="pct",
         vi="So với tháng 4, tháng này tôi đi bộ nhiều hơn hay ít hơn?", en="Compared with April, am I walking more or less this month?"),
    dict(qid="u020_q19", user=20, today="2025-06-30", type="compare", metric="sleep_duration", time="last_month", base="month:2025-01", op="compare", options="pct",
         vi="Tháng trước tôi ngủ nhiều hơn hay ít hơn so với tháng 1?", en="Last month, did I sleep more or less than in January?"),
    dict(qid="u020_q20", user=20, today="2025-06-30", type="trend", metric="steps", time="range:2025-01-01..2025-06-30", op="trend", options="pct",
         vi="Từ đầu năm tới giờ số bước mỗi ngày của tôi tăng hay giảm?", en="Since the start of the year, has my daily step count gone up or down?"),
]


# --- computing an answer for one reading ---------------------------------------------------------

def series(daily: pd.DataFrame, user: int, metric: str, today: date) -> pd.Series:
    s = daily[(daily.user_id == user) & (daily.date <= today)].set_index("date")[metric].dropna()
    return s.sort_index()


def window(s: pd.Series, r: tuple[date, date]) -> tuple[pd.Series, float]:
    days = (r[1] - r[0]).days + 1
    w = s[(s.index >= r[0]) & (s.index <= r[1])]
    return w, len(w) / days


def compute(q: dict, s: pd.Series, r: tuple[date, date], base: tuple[date, date] | None):
    w, cov = window(s, r)
    if cov < MIN_COVERAGE:
        raise ValueError(f"coverage {cov:.0%} in {r[0]}..{r[1]}")
    op = q["op"]
    if op == "value":
        return float(w.iloc[0])
    # mean and median are both readings of "average / more or less than": the harness's own tools compare
    # medians, so an answer that only holds for the mean would mark a correct agent wrong
    if op == "mean":
        return [float(w.mean()), float(w.median())]
    if op in ("argmax", "argmin"):
        best = w.max() if op == "argmax" else w.min()
        if (w == best).sum() > 1:
            raise ValueError(f"tie for the {op} in {r[0]}..{r[1]}")
        return w.idxmax() if op == "argmax" else w.idxmin()
    if op == "count":
        return int((w < q["thr"]).sum() if q["cmp"] == "<" else (w > q["thr"]).sum())
    if op == "compare":
        b, bcov = window(s, base)
        if bcov < MIN_COVERAGE:
            raise ValueError(f"coverage {bcov:.0%} in base {base[0]}..{base[1]}")
        return [100 * (w.mean() - b.mean()) / b.mean(), 100 * (w.median() - b.median()) / b.median()]
    if op == "diff":                                   # absolute difference of the means, in the metric's unit
        b, bcov = window(s, base)
        if bcov < MIN_COVERAGE:
            raise ValueError(f"coverage {bcov:.0%} in base {base[0]}..{base[1]}")
        return [float(w.mean() - b.mean()), float(w.median() - b.median())]
    if op == "trend":   # % change start -> end, by three methods an analyst might use; all must agree
        n = (r[1] - r[0]).days + 1
        pct = lambda a, b: 100 * (b - a) / a
        q1, q4 = w[w.index < r[0] + timedelta(days=n // 4)], w[w.index > r[1] - timedelta(days=n // 4)]
        m1, m30 = w[w.index < r[0] + timedelta(days=30)], w[w.index > r[1] - timedelta(days=30)]
        x = pd.Series([(d - r[0]).days for d in w.index], dtype=float)
        slope, icpt = np.polyfit(x, w.to_numpy(dtype=float), 1)
        fit = pct(icpt, icpt + slope * (n - 1))
        # medians too: a few very large days can make the means move far more than a typical day does
        return [pct(q1.mean(), q4.mean()), pct(m1.mean(), m30.mean()), fit,
                pct(q1.median(), q4.median()), pct(m1.median(), m30.median())]
    raise ValueError(op)


# --- options: the correct one plus distractors that are wrong under every reading --------------

PCT_BINS = [(-1e9, -15, "giảm nhiều (hơn 15%)"), (-15, -5, "giảm rõ (khoảng 5–15%)"), (-5, -2, "giảm nhẹ (khoảng 2–5%)"),
            (-2, 2, "gần như không đổi (chênh dưới 2%)"), (2, 5, "tăng nhẹ (khoảng 2–5%)"), (5, 15, "tăng rõ (khoảng 5–15%)"),
            (15, 1e9, "tăng nhiều (hơn 15%)")]


# Upper end of each bounded scale: options never go past it (a "110-120" stress option would give itself away).
MAX_VALUE = {"avg_stress_level": 100, "deep_percentage": 100, "rem_percentage": 100, "sleep_duration": 24, "exercise_hours": 24}
SLEEP_METRICS = {"sleep_duration", "sleep_efficiency", "deep_percentage", "rem_percentage"}


def fmt_num(x: float, metric: str) -> str:
    if metric in ("steps", "active_burn"):
        return f"{x:,.0f}".replace(",", ".")
    return f"{x:g}"


def vn_date(x: date) -> str:
    return f"{x.day:02d}/{x.month:02d}/{x.year}"


def build_options(q: dict, answers: list, s: pd.Series, ranges) -> tuple[list[str], int, str]:
    """-> (option texts, index of the correct one, why the distractors are wrong)."""
    kind, metric, unit = q["options"], q["metric"], UNIT[q["metric"]]
    rng = random.Random(q["qid"])
    # Ladders of values / bins: the correct one sits at a random rung (`o`), so its place in the
    # sorted list says nothing; a ladder that would go below zero is shifted, never clipped.
    if kind == "exact":
        v = answers[0]
        # ~6% steps: the ladder spans at most +-55% of the answer, so no rung is absurd (e.g. "200 steps" next to 4,700)
        step = max(200, round(v * 0.06, -2)) if metric == "steps" else \
            max(10, round(v * 0.06, -1)) if metric == "active_burn" else \
            0.25 if metric == "sleep_duration" else 1.0   # hour steps would offer "0.12 giờ" next to 6.12
        o = min(rng.randrange(10), int((v - 1e-9) // step))
        values = [v + (k - o) * step for k in range(10)]
        return [f"{fmt_num(x, metric)} {unit}" for x in values], o, f"ladder of step {step:g}, correct at rung {o}"
    if kind in ("bins", "signed"):
        w = q["w"]
        lo = min(answers) // w * w
        if max(answers) >= lo + w or min(a - lo for a in answers) < 0.2 * w or min(lo + w - a for a in answers) < 0.2 * w:
            raise ValueError(f"readings {['%.2f' % a for a in answers]} do not sit well inside one {w:g}-wide bin")
        if kind == "signed":   # the 10 bins always straddle zero, so the options never give the direction away
            k_lo = int(round(lo / w))
            first_min, first_max = max(k_lo - 9, -7), min(k_lo, -3)   # >= 3 bins on each side of zero, so the
            if first_min > first_max:                                 # one "higher" option is not an odd one out
                first_min, first_max = max(k_lo - 9, -9), min(k_lo, -1)
            if first_min > first_max:
                raise ValueError(f"difference {lo:g} is too far from zero for bins of {w:g}: use wider bins")
            o = k_lo - rng.randint(first_min, first_max)
        else:   # 10 consecutive bins inside the metric's possible range [0, MAX], the correct one at a random place
            top = MAX_VALUE.get(metric)
            k_lo = int(round(lo / w))
            k_max = int(round((top - w) / w)) if top is not None else k_lo + 20
            first = rng.randint(max(0, k_lo - 9), max(0, min(k_lo, k_max - 9)))
            o = k_lo - first
        bins = [lo + (k - o) * w for k in range(10)]
        if kind == "bins" and MAX_VALUE.get(metric) is not None:
            bins = [b for b in bins if b + w <= MAX_VALUE[metric] + 1e-9]
        if kind == "bins":
            texts = [f"khoảng {fmt_num(b, metric)}–{fmt_num(b + w, metric)} {unit}" for b in bins]
        else:   # higher / lower by about [k, k+w) units
            du = "điểm %" if unit == "%" else unit   # a difference of two percentages is in percentage points
            texts = [f"cao hơn khoảng {fmt_num(b, metric)}–{fmt_num(b + w, metric)} {du}" if b >= 0 else
                     f"thấp hơn khoảng {fmt_num(-b - w, metric)}–{fmt_num(-b, metric)} {du}" for b in bins]
        return texts, o, f"{kind} of width {w:g}, correct at rung {o}"
    if kind == "dates":
        if len(set(answers)) != 1:
            raise ValueError(f"readings disagree on the day: {answers}")
        gold = answers[0]
        w, _ = window(s, ranges[0])
        others = w.drop(gold).sort_values(ascending=q["op"] == "argmin").index[:9]   # the closest runners-up
        days = [gold, *others]
        texts = [vn_date(x) for x in days]
        return texts, 0, "runner-up days of the same period"
    if kind == "counts":
        if len(set(answers)) != 1:
            raise ValueError(f"readings disagree on the count: {answers}")
        n = answers[0]
        days = max((r[1] - r[0]).days + 1 for r in ranges)
        if days <= 9:                                  # every possible count is an option
            choices = list(range(days + 1))
        else:                                          # 10 consecutive counts, the correct one at a random place
            start = rng.randint(max(0, n - 9), min(n, days - 9))
            choices = list(range(start, start + 10))
        noun = "đêm" if metric in SLEEP_METRICS else "hôm"
        texts = [f"không có {noun} nào" if c == 0 else f"{c} {noun}" for c in choices]
        return texts, choices.index(n), "consecutive counts"
    if kind == "pct":
        idx = {next(i for i, (a, b, _) in enumerate(PCT_BINS) if a <= x < b) for x in answers}
        if len(idx) != 1:
            raise ValueError(f"readings fall in different change bins: {['%.1f%%' % a for a in answers]}")
        i = idx.pop()
        a, b, _ = PCT_BINS[i]
        if min(min(x - a, b - x) for x in answers) < 1.0:
            raise ValueError(f"a reading is within 1 point of a bin edge: {['%.1f%%' % a for a in answers]}")
        return [t for _, _, t in PCT_BINS], i, "mutually exclusive % change bins"
    raise ValueError(kind)


def main() -> None:
    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily["date"]).dt.date
    items, failed = [], []
    letter_use = {L: 0 for L in LETTERS}
    for q in QUESTIONS:
        today = date.fromisoformat(q["today"])
        s = series(daily, q["user"], q["metric"], today)
        ranges = readings(q["time"], today)
        bases = readings(q["base"], today) if "base" in q else [None]
        try:
            answers = []
            for r in ranges:
                for b in bases:
                    a = compute(q, s, r, b)
                    answers += a if isinstance(a, list) else [a]
            texts, gold, why = build_options(q, answers, s, ranges)
        except ValueError as e:
            failed.append(f"{q['qid']}: {e}")
            continue
        # Balanced answer letters over the whole set: questions with 7 or 8 options can only use A-G / A-H,
        # so the correct letter goes to the least-used letter this question allows (ties: a fixed pseudo-random pick).
        allowed = LETTERS[:len(texts)]
        letter = min(allowed, key=lambda L: (letter_use[L], random.Random(q["qid"] + L).random()))
        letter_use[letter] += 1
        others = [j for j in range(len(texts)) if j != gold]
        random.Random(q["qid"] + "/order").shuffle(others)
        order = others[:LETTERS.index(letter)] + [gold] + others[LETTERS.index(letter):]
        options = {LETTERS[i]: texts[j] for i, j in enumerate(order)}
        shown = [a.isoformat() if isinstance(a, date) else round(float(a), 2) for a in answers]
        items.append({
            "id": q["qid"], "user_id": q["user"], "today": q["today"], "type": q["type"],
            "question": q["vi"], "question_en": q["en"], "options": options, "answer": letter,
            "gold_query": {"metric": q["metric"], "op": q["op"],
                           "ranges": [[str(r[0]), str(r[1])] for r in ranges],
                           **({"base": [[str(b[0]), str(b[1])] for b in bases]} if "base" in q else {}),
                           **({"where": f"{q['cmp']} {q['thr']}"} if q["op"] == "count" else {})},
            "gold_values": shown, "distractors": why,
        })
        items[-1]["_rank"] = (q["options"], gold, len(texts))
    if failed:
        raise SystemExit("questions to rewrite:\n  " + "\n  ".join(failed))
    # where the correct option sits in its (unshuffled) ladder, per option kind: should look random
    ranks: dict[str, list[str]] = {}
    for it in items:
        kind, gold, n = it.pop("_rank")
        ranks.setdefault(kind, []).append(f"{gold + 1}/{n}")
    print("correct option's place in its ladder:", {k: v for k, v in ranks.items() if k not in ("dates", "pct")})
    print("answer letters:", "".join(it["answer"] for it in items))
    OUT.mkdir(parents=True, exist_ok=True)
    for uid in sorted({it["user_id"] for it in items}):
        mine = [it for it in items if it["user_id"] == uid]
        with open(OUT / f"user_{uid:03d}.jsonl", "w", encoding="utf-8") as f:
            for it in mine:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        lines = [f"# Vague QA — user {uid}\n"]
        for it in mine:
            lines.append(f"## {it['id']} · {it['type']} · hôm nay {it['today']}\n\n**{it['question']}**  \n_{it['question_en']}_\n")
            lines += [f"- {k}. {v}{'  ✅' if k == it['answer'] else ''}" for k, v in it["options"].items()]
            lines.append(f"\nTruy vấn đúng: `{json.dumps(it['gold_query'], ensure_ascii=False)}`  \n"
                         f"Giá trị tính theo từng cách hiểu: {it['gold_values']}\n")
        (OUT / f"user_{uid:03d}.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"user {uid}: {len(mine)} questions -> {OUT / f'user_{uid:03d}.jsonl'}")

    combined_path = OUT / "all_users.jsonl"
    with open(combined_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"all users: {len(items)} questions -> {combined_path}")


if __name__ == "__main__":
    main()
