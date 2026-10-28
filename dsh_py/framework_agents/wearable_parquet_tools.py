"""Two read-only tools for the shared wearable ``daily.parquet`` dataset."""

from __future__ import annotations

import math
import os
import statistics
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Callable


def _result(status: str, summary: str, *, data: dict[str, Any] | None = None) -> dict[str, Any]:
    result = {"status": status, "summary": summary, "next_actions": [], "artifacts": []}
    if data is not None:
        result["data"] = data
    return result


def _resolve_parquet(file_path: str) -> Path:
    candidate = Path(file_path).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve()
    roots = [Path.cwd().resolve()]
    if configured := os.environ.get("WEARABLE_DATA_ROOT"):
        roots.append(Path(configured).expanduser().resolve())
    if not any(candidate == root or root in candidate.parents for root in roots):
        raise ValueError(f"Parquet path is outside the allowed data roots: {candidate}")
    if candidate.suffix.lower() != ".parquet":
        raise ValueError("Only .parquet data files are allowed")
    if not candidate.is_file():
        raise ValueError(f"Parquet file does not exist: {candidate}")
    return candidate


def _read_user_rows(path: Path, user_id: int) -> tuple[list[str], list[dict[str, Any]]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("pyarrow is required to read daily.parquet") from exc
    table = pq.read_table(path, filters=[("user_id", "=", int(user_id))])
    return list(table.column_names), table.to_pylist()


def _iso_day(value: Any, name: str) -> str:
    try:
        if isinstance(value, date):
            return value.isoformat()
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must use YYYY-MM-DD format") from exc


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and (not value.strip() or value.strip().lower() in {"nan", "none", "null", "-"}):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric metric value: {value!r}") from exc
    return parsed if math.isfinite(parsed) else None


def inspect_parquet(file_path: str, user_id: int) -> dict[str, Any]:
    """Inspect columns and date coverage for one user in ``daily.parquet``."""
    try:
        path = _resolve_parquet(file_path)
        columns, rows = _read_user_rows(path, int(user_id))
        if "user_id" not in columns or "date" not in columns:
            raise ValueError("Parquet must contain 'user_id' and 'date' columns")
        if not rows:
            raise ValueError(f"no rows found for user_id={user_id}")
        dates = sorted(_iso_day(row["date"], "date") for row in rows)
        visible_columns = [column for column in columns if column != "user_id"]
        return _result(
            "success",
            f"Inspected {len(rows)} rows for user_id={user_id}.",
            data={
                "user_id": int(user_id),
                "columns": visible_columns,
                "row_count": len(rows),
                "date_range": [dates[0], dates[-1]],
                "non_missing_by_column": {
                    column: sum(row.get(column) is not None for row in rows) for column in visible_columns
                },
            },
        )
    except (OSError, ValueError) as exc:
        return _result("error", str(exc))


def _aggregate(entries: list[tuple[str, float]], operation: str,
               comparator: str, threshold: float | None) -> Any:
    values = [value for _, value in entries]
    if operation == "summary":
        return {
            "count": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values),
            "argmin": {"date": min(entries, key=lambda item: item[1])[0], "metric_value": min(values)},
            "argmax": {"date": max(entries, key=lambda item: item[1])[0], "metric_value": max(values)},
        }
    scalar: dict[str, Callable[[list[float]], Any]] = {
        "mean": statistics.fmean, "median": statistics.median, "sum": sum, "min": min, "max": max,
    }
    if operation in scalar:
        return scalar[operation](values)
    if operation in {"argmin", "argmax", "first", "last"}:
        keys = {
            "argmin": lambda item: item[1], "argmax": lambda item: item[1],
            "first": lambda item: item[0], "last": lambda item: item[0],
        }
        pick_fn = max if operation in {"argmax", "last"} else min
        pick = pick_fn(entries, key=keys[operation])
        return {"date": pick[0], "metric_value": pick[1]}
    if operation == "count" and not comparator:
        return len(values)
    if operation == "count":
        if threshold is None:
            raise ValueError("threshold is required when count uses a comparator")
        comparisons: dict[str, Callable[[float, float], bool]] = {
            "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
            ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
            "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
        }
        if comparator not in comparisons:
            raise ValueError("comparator must be one of <, <=, >, >=, ==, !=")
        return sum(comparisons[comparator](value, float(threshold)) for value in values)
    raise ValueError("unsupported operation")


def summarize_metric(
    file_path: str,
    user_id: int,
    metric: str,
    start_date: str,
    end_date: str,
    operation: str = "summary",
    comparator: str = "",
    threshold: float | None = None,
    group_by: str = "none",
) -> dict[str, Any]:
    """Aggregate one user's metric over an inclusive date range."""
    try:
        path = _resolve_parquet(file_path)
        columns, rows = _read_user_rows(path, int(user_id))
        if not rows:
            raise ValueError(f"no rows found for user_id={user_id}")
        if metric not in columns or metric in {"user_id", "date"}:
            raise ValueError(f"unknown metric column {metric!r}; call inspect_parquet first")
        start, end = _iso_day(start_date, "start_date"), _iso_day(end_date, "end_date")
        if start > end:
            raise ValueError("start_date must not be after end_date")
        selected = [row for row in rows if start <= _iso_day(row["date"], "date") <= end]
        entries = [(_iso_day(row["date"], "date"), number) for row in selected
                   if (number := _number(row.get(metric))) is not None]
        if not entries:
            raise ValueError(f"no recorded values for {metric!r} in {start}..{end}")
        if group_by not in {"none", "month"}:
            raise ValueError("group_by must be 'none' or 'month'")
        data: dict[str, Any] = {
            "user_id": int(user_id), "metric": metric, "operation": operation,
            "date_range": [start, end], "records_used": len(entries),
        }
        if group_by == "month":
            grouped: dict[str, list[tuple[str, float]]] = defaultdict(list)
            for day, value in entries:
                grouped[day[:7]].append((day, value))
            data["groups"] = [
                {"period": period, "records_used": len(group),
                 "value": _aggregate(group, operation, comparator, threshold)}
                for period, group in sorted(grouped.items())
            ]
        else:
            value = _aggregate(entries, operation, comparator, threshold)
            data.update(value if operation == "summary" else {"value": value})
        return _result("success", f"Computed {operation} for {metric} using {len(entries)} rows.", data=data)
    except (OSError, ValueError, statistics.StatisticsError) as exc:
        return _result("error", str(exc))
