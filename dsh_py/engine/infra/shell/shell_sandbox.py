"""Sandboxed ShellExecutor decorator for dsh_py.

Derived from packages/shell/bash-sandbox/src/index.ts. Wraps any
ShellExecutor and applies best-effort confinement before delegating.

Read dsh_py/engine/infra/sandbox/policy.py's module docstring before trusting this
for anything adversarial: unlike the original's Landlock/Seatbelt/bwrap
backends, this is a WORKING-DIRECTORY confinement plus a destructive-command
denylist checked in pure Python before the process starts -- it cannot stop
the spawned process itself from writing anywhere the OS user account can
once it is running. Treat it as an accident guardrail, not a security
boundary.
"""

from __future__ import annotations
from dataclasses import replace
from typing import Sequence

from dsh_py.engine.infra.shell.base import ShellExecRequest, ShellExecutor, ShellRunResult
from dsh_py.engine.infra.sandbox.policy import (
    DEFAULT_DENIED_COMMAND_PATTERNS,
    SandboxPolicy,
    check_command_allowed,
    check_read_allowed,
)


class SandboxedShellExecutor:
    """A ShellExecutor that confines `inner` to `policy`'s workspace root
    and rejects a denylist of destructive command patterns before
    dispatch."""

    def __init__(
        self,
        inner: ShellExecutor,
        policy: SandboxPolicy,
        *,
        denied_patterns: Sequence[str] = DEFAULT_DENIED_COMMAND_PATTERNS,
    ) -> None:
        self._inner = inner
        self._policy = policy
        self._denied_patterns = denied_patterns

    async def run(self, request: ShellExecRequest) -> ShellRunResult:
        check_command_allowed(request.command, denied_patterns=self._denied_patterns)

        # Confine the working directory: a caller-supplied workdir outside
        # the workspace root is rejected rather than silently ignored, and
        # an unset workdir defaults to the workspace root instead of the
        # host process's own cwd.
        workdir = request.workdir or str(self._policy.workspace_root)
        resolved_workdir = check_read_allowed(self._policy, workdir)

        confined_request = replace(request, workdir=str(resolved_workdir))
        return await self._inner.run(confined_request)
