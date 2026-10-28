"""Unit tests for LocalShellExecutor.

Corresponds to Milestone 5 in PYTHON_PORT_PLAN.md.
"""

from __future__ import annotations
import asyncio
import sys
import pytest

from dsh_py.engine.infra.shell import LocalShellExecutor, ShellExecRequest


@pytest.mark.asyncio
async def test_shell_command_success():
    """Verify standard stdout capture and exit code 0."""
    executor = LocalShellExecutor()
    # Cross-platform command
    cmd = f'"{sys.executable}" -c "print(\'hello from python shell\')"'
    res = await executor.run(ShellExecRequest(command=cmd))

    assert res.exit_code == 0
    assert "hello from python shell" in res.stdout
    assert not res.timed_out
    assert not res.aborted


@pytest.mark.asyncio
async def test_shell_command_stderr_and_nonzero_exit():
    """Verify stderr capture and non-zero exit code."""
    executor = LocalShellExecutor()
    cmd = f'"{sys.executable}" -c "import sys; sys.stderr.write(\'error message\\n\'); sys.exit(42)"'
    res = await executor.run(ShellExecRequest(command=cmd))

    assert res.exit_code == 42
    assert "error message" in res.stderr
    assert not res.timed_out


@pytest.mark.asyncio
async def test_shell_command_timeout():
    """Verify process timeout terminates process."""
    executor = LocalShellExecutor()
    cmd = f'"{sys.executable}" -c "import time; time.sleep(2)"'
    res = await executor.run(ShellExecRequest(command=cmd, timeout_seconds=0.1))

    assert res.timed_out is True
    assert "timed out" in res.stderr


@pytest.mark.asyncio
async def test_shell_command_aborted_before_start():
    """Verify signal set before execution returns aborted."""
    executor = LocalShellExecutor()
    sig = asyncio.Event()
    sig.set()

    res = await executor.run(ShellExecRequest(command="echo hi", signal=sig))
    assert res.aborted is True
    assert res.exit_code is None
