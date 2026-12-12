"""Small portability layer for the few POSIX-only file APIs Watch relies on.

macOS and Linux keep the original behaviour: directory descriptors opened with
``O_DIRECTORY | O_NOFOLLOW``, ``openat``-style child opens, and ``flock``.
Windows has none of these in Python's ``os`` module, so a directory reference
there is the absolute path string. Every caller already re-checks identity
(``st_dev``/``st_ino`` and stamps) after opening, which is what makes the
path-based fallback acceptable; reparse points (symlinks and junctions) are
refused before any open.
"""

from __future__ import annotations

import errno
import os
import stat
import sys
from contextlib import contextmanager
from collections.abc import Iterator
from typing import BinaryIO, Union

IS_WINDOWS = sys.platform == "win32"
DirRef = Union[int, str]

_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_NOINHERIT = getattr(os, "O_NOINHERIT", 0)


def _is_link_like(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT
    )


def _checked_dir(path: str) -> os.stat_result:
    info = os.lstat(path)
    if _is_link_like(info):
        raise OSError(errno.ELOOP, "Refusing to follow a link or junction", path)
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
    return info


def open_dir(path: os.PathLike[str] | str) -> DirRef:
    """Open a directory without following a final link."""
    if IS_WINDOWS:
        absolute = os.path.abspath(os.fspath(path))
        _checked_dir(absolute)
        return absolute
    return os.open(path, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW)


def close_dir(ref: DirRef) -> None:
    if isinstance(ref, int):
        os.close(ref)


def fstat_dir(ref: DirRef) -> os.stat_result:
    if isinstance(ref, int):
        return os.fstat(ref)
    return _checked_dir(ref)


@contextmanager
def opened_dir(path: os.PathLike[str] | str) -> Iterator[DirRef]:
    ref = open_dir(path)
    try:
        yield ref
    finally:
        close_dir(ref)


def open_at(ref: DirRef, name: str, flags: int = os.O_RDONLY) -> int:
    """Open ``name`` inside an opened directory without following a final link."""
    if isinstance(ref, int):
        return os.open(name, flags | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=ref)
    full = os.path.join(ref, name)
    if _is_link_like(os.lstat(full)):
        raise OSError(errno.ELOOP, "Refusing to follow a link or junction", full)
    return os.open(full, flags | _O_BINARY | _O_NOINHERIT)


def stat_at(ref: DirRef, name: str) -> os.stat_result:
    if isinstance(ref, int):
        return os.stat(name, dir_fd=ref, follow_symlinks=False)
    return os.lstat(os.path.join(ref, name))


def open_lock_file(path: os.PathLike[str] | str, *, create: bool) -> int:
    """Open a lock rendezvous file without following links."""
    flags = os.O_RDWR | _O_NONBLOCK | _O_NOFOLLOW | _O_BINARY | _O_NOINHERIT | (os.O_CREAT if create else 0)
    if IS_WINDOWS:
        try:
            if _is_link_like(os.lstat(path)):
                raise OSError(errno.ELOOP, "Refusing to follow a link or junction", os.fspath(path))
        except FileNotFoundError:
            if not create:
                raise
    return os.open(path, flags, 0o600)


def owned_by_current_user(info: os.stat_result) -> bool:
    """POSIX ownership check; Windows temp dirs are already per-user."""
    getuid = getattr(os, "getuid", None)
    return True if getuid is None else info.st_uid == getuid()


def user_tag() -> str:
    """A stable per-user suffix for files in a shared temporary directory."""
    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        return str(getuid())
    name = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


# --- advisory locks -------------------------------------------------------

if IS_WINDOWS:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _LOCKFILE_FAIL_IMMEDIATELY = 0x1
    _LOCKFILE_EXCLUSIVE_LOCK = 0x2
    _ERROR_LOCK_VIOLATION = 33
    _ERROR_IO_PENDING = 997

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _LockFileEx = _kernel32.LockFileEx
    _LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                            wintypes.DWORD, ctypes.POINTER(_OVERLAPPED)]
    _LockFileEx.restype = wintypes.BOOL
    _UnlockFileEx = _kernel32.UnlockFileEx
    _UnlockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                              ctypes.POINTER(_OVERLAPPED)]
    _UnlockFileEx.restype = wintypes.BOOL

    def _handle(fd: int) -> int:
        return msvcrt.get_osfhandle(fd)

    def _lock(fd: int, *, exclusive: bool, blocking: bool) -> None:
        flags = (_LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0) | (0 if blocking else _LOCKFILE_FAIL_IMMEDIATELY)
        overlapped = _OVERLAPPED()
        # Lock one byte far beyond any data, so readers of the file are unaffected.
        if not _LockFileEx(_handle(fd), flags, 0, 1, 0, ctypes.byref(overlapped)):
            code = ctypes.get_last_error()
            if code in (_ERROR_LOCK_VIOLATION, _ERROR_IO_PENDING):
                raise BlockingIOError(errno.EAGAIN, "Lock is held by another process")
            raise ctypes.WinError(code)

    def _unlock(fd: int) -> None:
        overlapped = _OVERLAPPED()
        if not _UnlockFileEx(_handle(fd), 0, 1, 0, ctypes.byref(overlapped)):
            raise ctypes.WinError(ctypes.get_last_error())
else:
    import fcntl

    def _lock(fd: int, *, exclusive: bool, blocking: bool) -> None:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if blocking else fcntl.LOCK_NB))

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _fileno(target: int | BinaryIO) -> int:
    return target if isinstance(target, int) else target.fileno()


def lock_shared(target: int | BinaryIO, *, blocking: bool = False) -> None:
    """Take a shared lock; raise ``BlockingIOError`` if non-blocking and held."""
    _lock(_fileno(target), exclusive=False, blocking=blocking)


def lock_exclusive(target: int | BinaryIO, *, blocking: bool = False) -> None:
    """Take an exclusive lock; raise ``BlockingIOError`` if non-blocking and held."""
    _lock(_fileno(target), exclusive=True, blocking=blocking)


def unlock(target: int | BinaryIO) -> None:
    _unlock(_fileno(target))
