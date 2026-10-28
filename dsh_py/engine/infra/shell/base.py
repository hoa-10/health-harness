"""Base types and protocol for shell command execution.

Derived from packages/shell/shell/src/types.ts.
"""

from __future__ import annotations
import asyncio
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class ShellExecRequest:
    """Request to execute a shell command."""
    command: str
    workdir: str | None = None
    timeout_seconds: float = 60.0
    env: dict[str, str] | None = None
    stdin: str | None = None
    signal: asyncio.Event | None = None


@dataclass
class ShellRunResult:
    """Outcome of a shell command execution."""
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    aborted: bool = False


class ShellExecutor(Protocol):
    """Protocol for executing shell commands."""

    async def run(self, request: ShellExecRequest) -> ShellRunResult:
        """Run a shell command to completion."""
        ...
