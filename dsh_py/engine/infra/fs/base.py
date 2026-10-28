"""Filesystem base protocol and types for dsh_py.

Derived from packages/fs/fs/src/types.ts.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol


@dataclass
class FsStat:
    """File or directory metadata."""
    path: str
    is_file: bool
    is_dir: bool
    size: int
    mtime: float


class FileSystem(Protocol):
    """Protocol for filesystem operations."""

    def read_text(self, path: str, offset: int = 1, limit: int = 2000) -> str:
        """Read a line-bounded window of text from a file (1-based offset)."""
        ...

    def write_text(self, path: str, content: str) -> None:
        """Write text to a file, creating parent directories as needed."""
        ...

    def edit_text(self, path: str, old_string: str, new_string: str, allow_multiple: bool = False) -> None:
        """Replace exact substring in a file."""
        ...

    def stat(self, path: str) -> FsStat | None:
        """Return stat metadata or None if the target does not exist."""
        ...

    def list_dir(self, path: str) -> list[str]:
        """List filenames in a directory."""
        ...
