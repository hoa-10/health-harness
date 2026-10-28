from __future__ import annotations

from datetime import date

import pytest

import dsh_py.framework_agents.wearable_parquet_tools as tools


ROWS = [
    {"user_id": 17, "date": date(2024, 1, 1), "steps": 1000.0, "rhr": 60.0},
    {"user_id": 17, "date": date(2024, 1, 2), "steps": 3000.0, "rhr": 62.0},
    {"user_id": 17, "date": date(2024, 2, 1), "steps": 5000.0, "rhr": None},
    {"user_id": 17, "date": date(2024, 2, 2), "steps": 7000.0, "rhr": 64.0},
]


@pytest.fixture
def parquet_file(tmp_path, monkeypatch):
    path = tmp_path / "daily.parquet"
    path.write_bytes(b"PAR1")
    monkeypatch.setenv("WEARABLE_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(
        tools,
        "_read_user_rows",
        lambda _path, user_id: (["user_id", "date", "steps", "rhr"], ROWS if user_id == 17 else []),
    )
    return path


def test_inspect_parquet_reports_one_user_schema_and_coverage(parquet_file):
    result = tools.inspect_parquet(str(parquet_file), 17)

    assert result["status"] == "success"
    assert result["data"]["user_id"] == 17
    assert result["data"]["row_count"] == 4
    assert result["data"]["date_range"] == ["2024-01-01", "2024-02-02"]
    assert result["data"]["columns"] == ["date", "steps", "rhr"]


def test_summarize_parquet_metric_supports_aggregation_and_months(parquet_file):
    mean = tools.summarize_metric(str(parquet_file), 17, "steps", "2024-01-01", "2024-02-29", "mean")
    grouped = tools.summarize_metric(
        str(parquet_file), 17, "steps", "2024-01-01", "2024-02-29", "mean", group_by="month"
    )
    counted = tools.summarize_metric(
        str(parquet_file), 17, "steps", "2024-01-01", "2024-02-29", "count", ">", 4000
    )

    assert mean["data"]["value"] == 4000.0
    assert grouped["data"]["groups"][1]["value"] == 6000.0
    assert counted["data"]["value"] == 2


def test_parquet_tools_reject_unknown_user_metric_and_non_parquet(parquet_file, tmp_path):
    assert tools.inspect_parquet(str(parquet_file), 99)["status"] == "error"
    assert tools.summarize_metric(
        str(parquet_file), 17, "unknown", "2024-01-01", "2024-01-31", "mean"
    )["status"] == "error"
    csv_file = tmp_path / "daily.csv"
    csv_file.write_text("date\n", encoding="utf-8")
    assert "parquet" in tools.inspect_parquet(str(csv_file), 17)["summary"]


@pytest.mark.parametrize("operation", ["summary", "median", "sum", "min", "max", "argmin", "argmax", "first", "last", "count"])
def test_parquet_tools_support_all_operations(parquet_file, operation):
    result = tools.summarize_metric(
        str(parquet_file), 17, "steps", "2024-01-01", "2024-02-29", operation
    )
    assert result["status"] == "success"
