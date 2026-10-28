"""Local filesystem implementation for dsh_py.

Derived from packages/fs/fs-local/src/fsio.ts.
"""

from __future__ import annotations
import os
from pathlib import Path

from dsh_py.engine.infra.fs.base import FileSystem, FsStat


class LocalFileSystem(FileSystem):
    """Direct local filesystem access with line windowing and atomic edits."""

    def __init__(self, root_dir: str | None = None) -> None:
        self.root_dir = Path(root_dir).resolve() if root_dir else Path.cwd()

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if not p.is_absolute():
            p = self.root_dir / p
        return p.resolve()

    def read_text(self, path: str, offset: int = 1, limit: int = 2000) -> str:
        """Read a line-bounded window of text from a file (1-based offset)."""
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if target.is_dir():
            raise IsADirectoryError(f"Target is a directory, not a file: {path}")

        with open(target, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()

        start_idx = max(0, offset - 1)
        end_idx = min(len(all_lines), start_idx + limit)
        selected = all_lines[start_idx:end_idx]

        # Return line-numbered text
        formatted: list[str] = []
        for i, line in enumerate(selected, start=start_idx + 1):
            formatted.append(f"{i:6d} | {line}")

        return "".join(formatted)

    def write_text(self, path: str, content: str) -> None:
        """Write text to a file, creating parent directories if needed."""
        target = self._resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(content)

    def edit_text(self, path: str, old_string: str, new_string: str, allow_multiple: bool = False) -> None:
        """Replace exact occurrences of old_string with new_string."""
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")

        with open(target, "r", encoding="utf-8") as f:
            content = f.read()

        count = content.count(old_string)
        if count == 0:
            raise ValueError(f"old_string not found in file: {path}")
        if count > 1 and not allow_multiple:
            raise ValueError(
                f"old_string occurs {count} times in {path}; specify allow_multiple=True to replace all"
            )

        new_content = content.replace(old_string, new_string) if allow_multiple else content.replace(old_string, new_string, 1)

        # Atomic: write a sibling temp file, then swap it in, so a crash
        # mid-write never leaves a half-edited file behind.
        tmp = target.with_name(f".{target.name}.dsh-tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(new_content)
        os.replace(tmp, target)

    def stat(self, path: str) -> FsStat | None:
        """Return stat information or None if not found."""
        target = self._resolve_path(path)
        if not target.exists():
            return None
        st = target.stat()
        return FsStat(
            path=str(target),
            is_file=target.is_file(),
            is_dir=target.is_dir(),
            size=st.st_size,
            mtime=st.st_mtime,
        )

    def list_dir(self, path: str) -> list[str]:
        """List entries in a directory."""
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Target is not a directory: {path}")
        return os.listdir(target)
