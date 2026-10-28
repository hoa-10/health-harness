"""End-to-end integration tests for ReactLoopAgent using bash and filesystem tools.

Corresponds to Milestone 5 in PYTHON_PORT_PLAN.md.
"""

from __future__ import annotations
import asyncio
from pathlib import Path
from typing import Any
import pytest

from dsh_py.engine.agent import LlmResponse, ReactLoopAgent
from dsh_py.engine.infra.fs import LocalFileSystem
from dsh_py.engine.infra.shell import LocalShellExecutor
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.tools import ToolRegistry
from dsh_py.engine.tools.bash_tool import create_bash_tool
from dsh_py.engine.tools.fs_tool import create_read_file_tool, create_write_file_tool


@pytest.mark.asyncio
async def test_agent_e2e_write_and_read_tool(tmp_path: Path):
    """Verify agent executes real write_file and read_file tools over 2 steps."""
    session = SessionLog()
    registry = ToolRegistry()
    fs = LocalFileSystem(root_dir=str(tmp_path))

    registry.register(create_write_file_tool(fs=fs))
    registry.register(create_read_file_tool(fs=fs))

    step = 0

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        nonlocal step
        step += 1
        if step == 1:
            # Step 1: Write file
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "c1",
                            "name": "write_file",
                            "arguments": '{"file_path": "greeting.txt", "content": "Hello DeepSeek Harness!"}',
                        }
                    ],
                },
                finish_reason="tool_calls",
            )
        elif step == 2:
            # Step 2: Read file back
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "c2",
                            "name": "read_file",
                            "arguments": '{"file_path": "greeting.txt"}',
                        }
                    ],
                },
                finish_reason="tool_calls",
            )
        else:
            # Step 3: Complete
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Task finished successfully."}],
                },
                finish_reason="stop",
            )

    agent = ReactLoopAgent(
        session=session,
        registry=registry,
        llm=mock_llm,
    )

    agent.followup("Write a greeting and read it back")
    await agent.kick()

    assert step == 3

    # Check file exists on disk
    created_file = tmp_path / "greeting.txt"
    assert created_file.exists()
    assert created_file.read_text(encoding="utf-8") == "Hello DeepSeek Harness!"

    # Verify session log recorded tool calls and results
    tool_calls = [e for e in session.events if e.type == "tool/call"]
    tool_results = [e for e in session.events if e.type == "tool/result"]
    assert len(tool_calls) == 2
    assert len(tool_results) == 2

    assert tool_calls[0].name == "write_file"
    assert tool_calls[1].name == "read_file"
    assert "Hello DeepSeek Harness!" in str(tool_results[1].message["content"])

    turn_end = session[-1]
    assert turn_end.type == "turn/end"
    assert turn_end.reason.kind == "completed"


@pytest.mark.asyncio
async def test_agent_e2e_bash_and_fs_tools_together(tmp_path: Path):
    """Milestone 5's acceptance criterion explicitly requires run_bash together
    with read_file/write_file in the same end-to-end run — the previous e2e
    test only covered the two fs tools. This closes that gap: the model
    (mocked) runs a real shell command that writes a file, then reads it back
    through the fs tool, across 3 real steps of the actual ReactLoopAgent."""
    session = SessionLog()
    registry = ToolRegistry()
    fs = LocalFileSystem(root_dir=str(tmp_path))
    shell = LocalShellExecutor(default_workdir=str(tmp_path))

    registry.register(create_bash_tool(executor=shell))
    registry.register(create_read_file_tool(fs=fs))

    step = 0

    async def mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], signal: asyncio.Event) -> LlmResponse:
        nonlocal step
        step += 1
        if step == 1:
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "c1",
                            "name": "bash",
                            "arguments": '{"command": "echo hello-from-bash > from_bash.txt"}',
                        }
                    ],
                },
                finish_reason="tool_calls",
            )
        elif step == 2:
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "c2",
                            "name": "read_file",
                            "arguments": '{"file_path": "from_bash.txt"}',
                        }
                    ],
                },
                finish_reason="tool_calls",
            )
        else:
            return LlmResponse(
                message={
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Task finished successfully."}],
                },
                finish_reason="stop",
            )

    agent = ReactLoopAgent(session=session, registry=registry, llm=mock_llm)
    agent.followup("Write a file via shell and read it back")
    await agent.kick()

    assert step == 3

    created_file = tmp_path / "from_bash.txt"
    assert created_file.exists()
    assert "hello-from-bash" in created_file.read_text(encoding="utf-8")

    tool_calls = [e for e in session.events if e.type == "tool/call"]
    tool_results = [e for e in session.events if e.type == "tool/result"]
    assert [c.name for c in tool_calls] == ["bash", "read_file"]
    assert all(r.message["is_error"] is False for r in tool_results)
    assert "hello-from-bash" in str(tool_results[1].message["content"])
