"""
Descriptor-relative file operations for the supervisor (C-19).

Every path operation starts from an open directory descriptor and resolves
one component at a time with ``O_NOFOLLOW`` (and ``O_DIRECTORY`` for
directories), so a component swapped for a symlink fails instead of
redirecting the operation. Every open of a broker-writable entry adds
``O_NONBLOCK``, so a planted FIFO fails the regular-file check instead of
blocking the supervisor.

Records are published either atomically without replacement
(:func:`publish_record`: an ``O_TMPFILE`` linked under its final name, or a
uniquely named temporary file hard-linked, so the name appears complete or
not at all) or atomically with replacement (:func:`replace_record`: a
temporary file renamed over the name). A write failing with ``ENOSPC``,
``EDQUOT`` or ``EIO`` raises :class:`StorageError`.
"""

from __future__ import annotations

import errno
import hashlib
import os
import secrets
import stat
from typing import Final

__all__ = [
    "O_DIR",
    "TEMP_PREFIX",
    "FsError",
    "StorageError",
    "check_name",
    "copy_capped",
    "list_dir",
    "open_dir",
    "open_regular",
    "publish_record",
    "read_capped",
    "remove_entry",
    "replace_record",
    "write_new",
]

O_DIR: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
O_READ: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
O_CREATE: Final = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
TEMP_PREFIX: Final = ".tmp-"
_STEP: Final = 1024 * 1024
_STORAGE_ERRNOS: Final = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EIO})


class FsError(OSError):
    """
    A descriptor-relative operation was refused.

    ``code`` is ``missing``, ``not_directory`` (including a symlink),
    ``not_regular``, ``too_large``, ``exists`` or ``bad_name``.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code


class StorageError(OSError):
    """A supervisor write failed with ``ENOSPC``, ``EDQUOT`` or ``EIO``."""


def _storage(exc: OSError) -> OSError:
    if exc.errno in _STORAGE_ERRNOS:
        return StorageError(exc.errno, exc.strerror)
    return exc


def check_name(name: str) -> str:
    """Refuse an empty, dotted, slashed or NUL-carrying single component."""
    if not name or name in (".", "..") or "/" in name or "\x00" in name:
        raise FsError("bad_name", repr(name))
    return name


def open_dir(parent_fd: int, name: str) -> int:
    """Open the directory ``name`` below ``parent_fd``; never follow a symlink."""
    try:
        return os.open(check_name(name), O_DIR, dir_fd=parent_fd)
    except FileNotFoundError:
        raise FsError("missing", name) from None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise FsError("not_directory", name) from None
        raise


def list_dir(dir_fd: int) -> list[str]:
    """
    The names in ``dir_fd``, without ``.`` and ``..``.

    ``os.listdir`` reads through its own duplicate, closes it and rewinds,
    so ``dir_fd`` stays open, can be listed again, and no descriptor leaks
    (the supervisor lists its inbox every turn and ``out/`` every watch
    interval).
    """
    return os.listdir(dir_fd)


def open_regular(dir_fd: int, name: str) -> tuple[int, os.stat_result]:
    """Open ``name`` read-only, non-blocking; refuse anything but a regular file."""
    try:
        fd = os.open(check_name(name), O_READ, dir_fd=dir_fd)
    except FileNotFoundError:
        raise FsError("missing", name) from None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENXIO, errno.EISDIR):
            raise FsError("not_regular", name) from None
        raise
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        os.close(fd)
        raise FsError("not_regular", name)
    return fd, info


def read_capped(dir_fd: int, name: str, cap: int) -> bytes:
    """Read the regular file ``name`` once, never past ``cap`` bytes."""
    fd, info = open_regular(dir_fd, name)
    try:
        if info.st_size > cap:
            raise FsError("too_large", f"{name}: {info.st_size} > {cap}")
        data = bytearray()
        while piece := os.read(fd, min(_STEP, cap + 1 - len(data))):
            data += piece
            if len(data) > cap:
                raise FsError("too_large", f"{name} grew past {cap}")
        return bytes(data)
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    try:
        while view:
            view = view[os.write(fd, view) :]
    except OSError as exc:
        raise _storage(exc) from None


def write_new(dir_fd: int, name: str, data: bytes, mode: int) -> None:
    """Create ``name`` exclusively with ``mode`` and write ``data``."""
    try:
        fd = os.open(check_name(name), O_CREATE, mode, dir_fd=dir_fd)
    except FileExistsError:
        raise FsError("exists", name) from None
    except OSError as exc:
        raise _storage(exc) from None
    try:
        _write_all(fd, data)
    finally:
        os.close(fd)


def copy_capped(
    src_dir_fd: int,
    name: str,
    dst_dir_fd: int,
    dst_name: str,
    cap: int,
    owner: tuple[int, int, int],
) -> tuple[int, str]:
    """
    Copy the regular file ``name`` into a fresh ``dst_name``, hashing as it goes.

    The source is opened once and read at most ``cap + 1`` bytes; a source
    larger than ``cap`` (at ``fstat`` or grown during the copy) raises
    :class:`FsError` ``too_large``. The copy is ``fsync``ed, then given
    ``owner = (uid, gid, mode)`` through its descriptor, whatever the umask.
    Returns ``(size, sha256)`` of the copy.
    """
    src, info = open_regular(src_dir_fd, name)
    try:
        if info.st_size > cap:
            raise FsError("too_large", f"{name}: {info.st_size} > {cap}")
        uid, gid, mode = owner
        try:
            dst = os.open(check_name(dst_name), O_CREATE, 0o600, dir_fd=dst_dir_fd)
        except FileExistsError:
            raise FsError("exists", dst_name) from None
        except OSError as exc:
            raise _storage(exc) from None
        digest = hashlib.sha256()
        size = 0
        try:
            while piece := os.read(src, min(_STEP, cap + 1 - size)):
                size += len(piece)
                if size > cap:
                    raise FsError("too_large", f"{name} grew past {cap}")
                digest.update(piece)
                _write_all(dst, piece)
            _finish(dst, uid, gid, mode)
        finally:
            os.close(dst)
        return size, digest.hexdigest()
    finally:
        os.close(src)


def _finish(fd: int, uid: int, gid: int, mode: int) -> None:
    try:
        os.fsync(fd)
    except OSError as exc:
        raise _storage(exc) from None
    os.fchown(fd, uid, gid)
    os.fchmod(fd, mode)


def _sync_dir(dir_fd: int) -> None:
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        raise _storage(exc) from None


def publish_record(
    dir_fd: int, name: str, data: bytes, uid: int, gid: int, mode: int
) -> None:
    """
    Make ``name`` appear, complete, without replacing anything.

    ``FileExistsError`` means the name is already taken (for a claim: the
    invocation is consumed). A crash leaves either no name or a complete
    file; the uniquely named fallback temporary is removed by the sweep.
    """
    check_name(name)
    try:
        fd = os.open(
            ".", os.O_TMPFILE | os.O_WRONLY | os.O_CLOEXEC, 0o600, dir_fd=dir_fd
        )
    except OSError as exc:
        if exc.errno not in (errno.EOPNOTSUPP, errno.EISDIR, errno.EINVAL):
            raise _storage(exc) from None
        _publish_by_temp(dir_fd, name, data, uid, gid, mode)
        return
    try:
        _write_all(fd, data)
        _finish(fd, uid, gid, mode)
        os.link(f"/proc/self/fd/{fd}", name, dst_dir_fd=dir_fd, follow_symlinks=True)
    except OSError as exc:
        if isinstance(exc, FileExistsError):
            raise
        raise _storage(exc) from None
    finally:
        os.close(fd)
    _sync_dir(dir_fd)


def _publish_by_temp(
    dir_fd: int, name: str, data: bytes, uid: int, gid: int, mode: int
) -> None:
    temp = f"{TEMP_PREFIX}{secrets.token_hex(8)}"
    try:
        fd = os.open(temp, O_CREATE, 0o600, dir_fd=dir_fd)
    except OSError as exc:
        raise _storage(exc) from None
    try:
        try:
            _write_all(fd, data)
            _finish(fd, uid, gid, mode)
        finally:
            os.close(fd)
        os.link(temp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except FileExistsError:
        raise
    except OSError as exc:
        raise _storage(exc) from None
    finally:
        _unlink_quietly(dir_fd, temp)
    _sync_dir(dir_fd)


def replace_record(
    dir_fd: int, name: str, data: bytes, uid: int, gid: int, mode: int
) -> None:
    """Atomically replace ``name``: a temporary file renamed over it."""
    temp = f"{TEMP_PREFIX}{check_name(name)}.{secrets.token_hex(8)}"
    try:
        fd = os.open(temp, O_CREATE, 0o600, dir_fd=dir_fd)
    except OSError as exc:
        raise _storage(exc) from None
    try:
        try:
            _write_all(fd, data)
            _finish(fd, uid, gid, mode)
        finally:
            os.close(fd)
        os.rename(temp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except OSError as exc:
        _unlink_quietly(dir_fd, temp)
        raise _storage(exc) from None


def _unlink_quietly(dir_fd: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=dir_fd)
    except FileNotFoundError:
        pass


def remove_entry(parent_fd: int, name: str, uid: int, gid: int) -> bool:
    """
    Delete ``name`` below ``parent_fd``, recursively and descriptor-relatively.

    A directory is first re-owned to ``uid:gid`` and made ``0700`` (an
    attempt-owned ``out/`` or a ``0710`` invocation directory cannot be
    emptied otherwise, and the supervisor holds no ``DAC_OVERRIDE``). Symlinks are unlinked, never
    followed. Returns whether anything was removed.
    """
    check_name(name)
    try:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode):
        _unlink_quietly(parent_fd, name)
        return True
    fd = open_dir(parent_fd, name)
    try:
        os.fchown(fd, uid, gid)
        os.fchmod(fd, 0o700)  # nosemgrep - owner-only, so the tree can be emptied
        for child in list_dir(fd):
            remove_entry(fd, child, uid, gid)
    finally:
        os.close(fd)
    os.rmdir(name, dir_fd=parent_fd)
    return True
