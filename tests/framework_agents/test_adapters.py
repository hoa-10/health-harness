from __future__ import annotations

import os
from pathlib import Path

import pytest

from dsh_py.framework_agents.adapters import (
    UploadedFile,
    configure_openai_environment,
    run_infiagent,
    run_metagpt,
)


class Message:
    def __init__(self, content: str):
        self.content = content


class FakeMemory:
    def get(self):
        return [Message(
            "Calculation complete.\nANSWER: C\nMETRIC: rhr\n"
            "DATE_RANGE: 2024-01-01 to 2024-01-31"
        )]


class FakeMetaRole:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.working_memory = FakeMemory()

    async def run(self, prompt):
        self.prompt = prompt
        return Message("generated code")


@pytest.mark.asyncio
async def test_metagpt_adapter_passes_narrow_tools_and_extracts_memory_result(tmp_path):
    tool_file = tmp_path / "tools.py"
    tool_file.write_text("# tool", encoding="utf-8")
    result = await run_metagpt(
        "prompt", tool_file=tool_file, valid_options={"A", "B", "C"}, role_factory=FakeMetaRole
    )

    assert result["answer"] == "C"
    assert result["metric"] == "rhr"
    assert result["date_ranges"] == [["2024-01-01", "2024-01-31"]]
    assert result["framework"] == "metagpt"


@pytest.mark.asyncio
async def test_metagpt_adapter_limits_react_work_to_reduce_tokens(tmp_path):
    tool_file = tmp_path / "tools.py"
    tool_file.write_text("# tool", encoding="utf-8")
    role = None

    class CapturingRole(FakeMetaRole):
        def __init__(self, **kwargs):
            nonlocal role
            super().__init__(**kwargs)
            role = self

    await run_metagpt(
        "prompt", tool_file=tool_file, valid_options={"A", "B", "C"}, role_factory=CapturingRole
    )

    assert role is not None
    assert role.kwargs["max_react_loop"] == 4
    assert role.kwargs["use_reflection"] is False


@pytest.mark.asyncio
async def test_metagpt_adapter_receives_openai_compatible_config(tmp_path):
    tool_file = tmp_path / "tools.py"
    tool_file.write_text("# tool", encoding="utf-8")
    settings = {
        "base_url": "http://127.0.0.1:8080/v1",
        "api_key": "sk-1",
        "model": "gpt-4",
        "reasoning": False,
    }
    seen = {}

    def fake_config_factory(value):
        seen.update(value)
        return "metagpt-config"

    result = await run_metagpt(
        "prompt",
        tool_file=tool_file,
        valid_options={"A", "B", "C"},
        role_factory=FakeMetaRole,
        llm_settings=settings,
        config_factory=fake_config_factory,
    )

    assert result["answer"] == "C"
    assert seen == settings


def test_configure_openai_environment_sets_old_and_new_sdk_names(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)

    configure_openai_environment("http://127.0.0.1:8080/v1", "sk-1")

    assert os.environ["OPENAI_API_KEY"] == "sk-1"
    assert os.environ["OPENAI_API_BASE"] == "http://127.0.0.1:8080/v1"
    assert os.environ["OPENAI_BASE_URL"] == "http://127.0.0.1:8080/v1"


@pytest.mark.asyncio
async def test_infiagent_adapter_uploads_parquet_and_tool_file(tmp_path):
    parquet_file = tmp_path / "daily.parquet"
    parquet_file.write_bytes(b"parquet")
    tool_file = tmp_path / "tools.py"
    tool_file.write_text("# tool", encoding="utf-8")
    seen = {}

    async def fake_predict(**kwargs):
        seen.update(kwargs)
        return (
            "Used both tools.\nANSWER: A\nMETRIC: steps\n"
            "DATE_RANGE: 2024-01-01 to 2024-01-31"
        )

    result = await run_infiagent(
        "prompt", data_file=parquet_file, tool_file=tool_file, model="OPEN_AI",
        config_path=Path("config.yaml"), valid_options={"A", "B"}, predict_fn=fake_predict,
    )

    assert result["answer"] == "A"
    assert result["framework"] == "infiagent"
    assert [f.name for f in seen["uploaded_files"]] == ["daily.parquet", "wearable_parquet_tools.py"]


def test_uploaded_file_exposes_streamlit_compatible_metadata(tmp_path):
    data_file = tmp_path / "daily.parquet"
    data_file.write_bytes(b"PAR1")

    uploaded = UploadedFile(data_file)

    assert len(uploaded) == uploaded.size
    assert uploaded.type == "application/vnd.apache.parquet"
    assert uploaded.read() == b"PAR1"


class EmptyMemoryRole:
    def __init__(self, **kwargs):
        self.working_memory = FakeMemory()

    async def run(self, prompt):
        self.working_memory.get = lambda: []
        return Message("no structured answer")


@pytest.mark.asyncio
async def test_metagpt_adapter_rejects_missing_answer_line(tmp_path):
    tool_file = tmp_path / "tools.py"
    tool_file.write_text("# tool", encoding="utf-8")

    with pytest.raises(ValueError, match="ANSWER"):
        await run_metagpt(
            "prompt", tool_file=tool_file, valid_options={"A", "B"}, role_factory=EmptyMemoryRole
        )
