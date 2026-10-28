"""Local subprocess-based shell executor for dsh_py.

Derived from packages/shell/bash-local/src/index.ts.
Cross-platform support for executing shell commands with timeouts, cancellation,
and stdout/stderr capture.
"""

from __future__ import annotations
import asyncio
import os
import sys
from dsh_py.engine.infra.shell.base import ShellExecRequest, ShellExecutor, ShellRunResult


class LocalShellExecutor(ShellExecutor):
    """Executes shell commands locally using asyncio subprocesses."""

    def __init__(self, default_workdir: str | None = None, env: dict[str, str] | None = None) -> None:
        self.default_workdir = default_workdir or os.getcwd()
        self.env = env or {}  # applied to every command, under any per-request env

    async def run(self, request: ShellExecRequest) -> ShellRunResult:
        """Run a shell command with timeout and cooperative cancellation."""
        if request.signal and request.signal.is_set():
            return ShellRunResult(
                exit_code=None,
                stdout="",
                stderr="Execution aborted before start",
                aborted=True,
            )

        workdir = request.workdir or self.default_workdir
        merged_env = {**os.environ, **self.env}
        if request.env:
            merged_env.update(request.env)

        stdin_data = request.stdin.encode("utf-8") if request.stdin is not None else None

        try:
            proc = await asyncio.create_subprocess_shell(
                request.command,
                stdin=asyncio.subprocess.PIPE if stdin_data else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
                env=merged_env,
            )
        except Exception as e:
            return ShellRunResult(
                exit_code=1,
                stdout="",
                stderr=f"Process launch error: {e}",
            )

        def kill() -> None:
            # ponytail: kills the shell only; grandchildren it spawned may survive.
            # Use a process group (POSIX) / job object (Windows) if that matters.
            try:
                proc.kill()
            except ProcessLookupError:
                pass

        comm = asyncio.ensure_future(proc.communicate(input=stdin_data))
        # Race the process against the cooperative cancel signal, so setting
        # the signal actually stops a long-running command.
        sig = asyncio.ensure_future(request.signal.wait()) if request.signal else None
        try:
            await asyncio.wait(
                {comm, sig} if sig else {comm},
                timeout=request.timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            kill()
            comm.cancel()
            return ShellRunResult(exit_code=None, stdout="", stderr="Command aborted", aborted=True)
        finally:
            if sig:
                sig.cancel()

        if comm.done():
            stdout_bytes, stderr_bytes = comm.result()
            return ShellRunResult(
                exit_code=proc.returncode,
                stdout=stdout_bytes.decode("utf-8", errors="replace"),
                stderr=stderr_bytes.decode("utf-8", errors="replace"),
            )

        aborted = bool(request.signal and request.signal.is_set())
        kill()
        try:
            await asyncio.wait_for(comm, timeout=5)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            comm.cancel()
        if aborted:
            return ShellRunResult(exit_code=None, stdout="", stderr="Command aborted", aborted=True)
        return ShellRunResult(
            exit_code=None,
            stdout="",
            stderr=f"Command timed out after {request.timeout_seconds}s",
            timed_out=True,
        )
