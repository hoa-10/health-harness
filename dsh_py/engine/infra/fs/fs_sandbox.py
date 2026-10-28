"""Sandboxed FileSystem decorator for dsh_py.

Derived from packages/fs/fs-sandbox/src (the in-process filesystem fence).
Wraps any FileSystem implementation and enforces a SandboxPolicy before
every operation reaches it -- same Protocol, so it drops in wherever a plain
FileSystem is expected (bash_tool/fs_tool need no changes).
"""

from __future__ import annotations

from pathlib import Path

from dsh_py.engine.infra.fs.base import FileSystem, FsStat
from dsh_py.engine.infra.sandbox.policy import SandboxPolicy, check_read_allowed, check_write_allowed


class SandboxedFileSystem:
    """A FileSystem that enforces `policy` before delegating to `inner`.

    This is the strong half of dsh_py's sandbox (see
    dsh_py/engine/infra/sandbox/policy.py's module docstring): every fs_tool
    operation genuinely goes through this check before touching disk.
    """

    def __init__(self, inner: FileSystem, policy: SandboxPolicy) -> None:
        self._inner = inner
        self._policy = policy

    def _abs(self, path: str) -> str:
        # Anchor relative paths to the workspace root, not the host process cwd,
        # so the checked path and the path `inner` touches are the same file.
        p = Path(path)
        return str(p if p.is_absolute() else self._policy.workspace_root / p)

    def read_text(self, path: str, offset: int = 1, limit: int = 2000) -> str:
        path = self._abs(path)
        check_read_allowed(self._policy, path)
        return self._inner.read_text(path, offset=offset, limit=limit)

    def write_text(self, path: str, content: str) -> None:
        path = self._abs(path)
        check_write_allowed(self._policy, path)
        self._inner.write_text(path, content)

    def edit_text(self, path: str, old_string: str, new_string: str, allow_multiple: bool = False) -> None:
        # Editing is a write for confinement purposes: it must be checked
        # against the SAME writable-roots rule as write_text, not the wider
        # read rule -- a 'read-only' session must not be able to mutate a
        # file it is merely allowed to read.
        path = self._abs(path)
        check_write_allowed(self._policy, path)
        self._inner.edit_text(path, old_string, new_string, allow_multiple=allow_multiple)

    def stat(self, path: str) -> FsStat | None:
        path = self._abs(path)
        check_read_allowed(self._policy, path)
        return self._inner.stat(path)

    def list_dir(self, path: str) -> list[str]:
        path = self._abs(path)
        check_read_allowed(self._policy, path)
        return self._inner.list_dir(path)
