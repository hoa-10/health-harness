"""Filesystem infrastructure for dsh_py."""

from dsh_py.engine.infra.fs.base import FileSystem, FsStat
from dsh_py.engine.infra.fs.fs_local import LocalFileSystem

__all__ = [
    "FileSystem",
    "FsStat",
    "LocalFileSystem",
]
