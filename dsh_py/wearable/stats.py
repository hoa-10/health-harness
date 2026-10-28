"""Small-sample statistics for the wearable tools (stdlib only; n is ~28 days)."""

from __future__ import annotations

import math
import statistics
from itertools import combinations
from typing import Sequence

NMAD = 1.4826   # scales the median absolute deviation to a normal-consistent sigma


def median(xs: Sequence[float]) -> float:
    return statistics.median(xs)


def nmad(xs: Sequence[float]) -> float:
    m = statistics.median(xs)
    return NMAD * statistics.median(abs(x - m) for x in xs)


def quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def describe(xs: Sequence[float]) -> dict[str, float | int]:
    return {
        "n": len(xs), "mean": statistics.fmean(xs), "median": statistics.median(xs),
        "min": min(xs), "max": max(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
    }


def _ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1     # average rank for ties
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 3:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    return pearson(_ranks(x), _ranks(y)) if len(x) >= 3 else None


def theil_sen(xs: Sequence[float], ys: Sequence[float]) -> float:
    slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i, j in combinations(range(len(xs)), 2) if xs[j] != xs[i]]
    return statistics.median(slopes) if slopes else 0.0


def mann_kendall(ys: Sequence[float]) -> dict[str, float]:
    """Two-sided Mann–Kendall trend test (no tie correction beyond ignoring zero signs)."""
    n = len(ys)
    s = sum((ys[j] > ys[i]) - (ys[j] < ys[i]) for i, j in combinations(range(n), 2))
    var = n * (n - 1) * (2 * n + 5) / 18
    z = 0.0 if s == 0 or var == 0 else (s - math.copysign(1, s)) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return {"s": s, "z": z, "p": p}


def runs(flags: Sequence[bool]) -> list[tuple[int, int]]:
    """(start, length) of each run of consecutive True values."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - start))
            start = None
    return out


def _sse(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    m = statistics.fmean(xs)
    return sum((x - m) ** 2 for x in xs)


def binary_segmentation(ys: Sequence[float], max_changes: int = 3, min_size: int = 5) -> list[int]:
    """Indices where the mean shifts (each splits ys[:i] / ys[i:]), BIC-penalised."""
    n = len(ys)
    if n < 2 * min_size:
        return []
    sigma2 = (nmad(ys) ** 2) or statistics.pvariance(ys) or 1e-12
    penalty = 2 * sigma2 * math.log(n)
    segments, cps = [(0, n)], []
    while len(cps) < max_changes:
        best = None
        for a, b in segments:
            whole = _sse(ys[a:b])
            for i in range(a + min_size, b - min_size + 1):
                gain = whole - _sse(ys[a:i]) - _sse(ys[i:b])
                if best is None or gain > best[0]:
                    best = (gain, i, (a, b))
        if best is None or best[0] <= penalty:
            break
        _, i, (a, b) = best
        segments.remove((a, b))
        segments += [(a, i), (i, b)]
        cps.append(i)
    return sorted(cps)


def least_squares(rows: Sequence[Sequence[float]], ys: Sequence[float]) -> list[float] | None:
    """Coefficients [intercept, b1, ...] of ys ~ rows (Gaussian elimination on the normal equations)."""
    X = [[1.0, *r] for r in rows]
    k = len(X[0])
    if len(X) <= k:
        return None
    a = [[sum(X[r][i] * X[r][j] for r in range(len(X))) for j in range(k)]
         + [sum(X[r][i] * ys[r] for r in range(len(X)))] for i in range(k)]
    for col in range(k):
        pivot = max(range(col, k), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(k):
            if r != col:
                f = a[r][col] / a[col][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col])]
    return [a[i][k] / a[i][i] for i in range(k)]
