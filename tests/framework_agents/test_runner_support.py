from __future__ import annotations

import json

import pytest

from dsh_py.framework_agents.runner_support import build_agent_prompt, load_question, parse_agent_output


def test_load_question_exposes_only_public_benchmark_fields(tmp_path):
    source = tmp_path / "questions.jsonl"
    source.write_text(json.dumps({
        "id": "u017_q01",
        "user_id": 17,
        "today": "2024-08-31",
        "question": "Tháng trước RHR trung bình là bao nhiêu?",
        "options": {"A": "40", "B": "42"},
        "answer": "B",
        "gold_query": {"metric": "rhr", "op": "mean"},
        "gold_values": [42],
    }, ensure_ascii=False) + "\n", encoding="utf-8")

    item = load_question(source, "u017_q01")

    assert set(item) == {"id", "user_id", "today", "question", "question_en", "options"}
    assert "answer" not in item and "gold_query" not in item


def test_build_prompt_requires_tools_and_three_key_value_fields():
    prompt = build_agent_prompt(
        {"id": "q1", "user_id": 1, "today": "2024-01-31", "question": "Question?", "options": {"A": "x"}},
        "daily.parquet",
    )

    assert "inspect_parquet" in prompt and "summarize_metric" in prompt
    assert "user_id=1" in prompt
    assert "ANSWER: A" in prompt and "2024-01-31" in prompt
    assert "METRIC: steps" in prompt
    assert "DATE_RANGE: 2024-01-01 to 2024-01-31" in prompt
    assert "FINAL_JSON" not in prompt
    assert "computed_value" not in prompt
    assert "Return only these three lines" in prompt
    assert "Do not explain" in prompt
    assert len(prompt) < 1_100


def test_parse_agent_output_accepts_four_fields_and_multiple_ranges():
    text = """Calculation complete.
ANSWER: B
METRIC: steps
DATE_RANGE: 2024-01-01 to 2024-01-31; 2024-02-01 to 2024-02-29
"""

    assert parse_agent_output(text, {"A", "B", "C", "D"}) == {
        "answer": "B",
        "metric": "steps",
        "date_ranges": [["2024-01-01", "2024-01-31"], ["2024-02-01", "2024-02-29"]],
    }


def test_parse_agent_output_rejects_missing_field_or_invalid_label():
    with pytest.raises(ValueError, match="ANSWER"):
        parse_agent_output("The result seems to be B.", {"A", "B"})
    with pytest.raises(ValueError, match="not one of"):
        parse_agent_output(
            "ANSWER: C\nMETRIC: steps\nDATE_RANGE: 2024-01-01 to 2024-01-31",
            {"A", "B"},
        )
    with pytest.raises(ValueError, match="METRIC"):
        parse_agent_output(
            "ANSWER: A\nDATE_RANGE: 2024-01-01 to 2024-01-31",
            {"A", "B"},
        )


def test_parse_agent_output_rejects_invalid_or_reversed_date_range():
    with pytest.raises(ValueError, match="DATE_RANGE"):
        parse_agent_output(
            "ANSWER: A\nMETRIC: steps\nDATE_RANGE: last month",
            {"A"},
        )
    with pytest.raises(ValueError, match="starts after"):
        parse_agent_output(
            "ANSWER: A\nMETRIC: steps\nDATE_RANGE: 2024-02-01 to 2024-01-01",
            {"A"},
        )


def test_load_question_rejects_unknown_id(tmp_path):
    source = tmp_path / "questions.jsonl"
    source.write_text('{"id":"q1"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="question id not found"):
        load_question(source, "missing")
