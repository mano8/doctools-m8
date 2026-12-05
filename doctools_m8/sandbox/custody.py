"""
Custody of one invocation: the private execution tree and the outbox (C-19).

* :func:`create_tree` makes ``.exec/<invocation_id>/`` (``0700``) with
  ``in/`` (``0755``) and ``out/`` (``0700``), all supervisor-owned, and keeps
  a descriptor on each: every later step works through them, never through
  a path the child could have changed.
* :func:`copy_inputs` copies each inbox input exactly once into a fresh
  root-owned ``in/<name>`` (``0444``), hashing as it writes; the digests of
  these private copies are what the status attests.
* :func:`hand_over` and :func:`take_back` are C-19's chown transitions; the
  mode is always set while the supervisor still owns the inode (it holds no
  ``FOWNER``).
* :func:`validate_outputs` runs only after kill-by-uid convergence:
  regular files, ``st_nlink == 1``, owned by the attempt uid, allowlisted
  names, depth 1, within the clamped caps. Anything else is deleted and the
  invocation ends ``output_invalid``.
* :func:`publish` copies the validated files into a fresh
  ``.out/<invocation_id>/`` (``0:<broker_gid>``, directory ``0550``, files
  ``0440``). A pre-existing entry is ``containment_failed``; a storage
  failure removes the partial entry and is ``storage_exhausted``.
"""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from doctools_m8.sandbox.fsutil import (
    O_READ,
    FsError,
    StorageError,
    copy_capped,
    list_dir,
    open_dir,
    remove_entry,
)
from doctools_m8.sandbox.layout import (
    EXEC_DIR_MODE,
    EXEC_IN_MODE,
    EXEC_RUN_MODE,
    OUTBOX_DIR_MODE,
    PRIVATE_INPUT_MODE,
    RECORD_MODE,
    Identity,
)
from doctools_m8.sandbox.statuses import Status

__all__ = [
    "IN_DIR",
    "OUT_DIR",
    "CustodyError",
    "FileDigest",
    "PrivateTree",
    "Validation",
    "copy_inputs",
    "create_tree",
    "discard_tree",
    "hand_over",
    "publish",
    "take_back",
    "validate_outputs",
]

IN_DIR: Final = "in"
OUT_DIR: Final = "out"
_STEP: Final = 1024 * 1024


class FileDigest(BaseModel):
    """``{name, size_bytes, sha256}`` of one private input or output."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    name: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CustodyError(Exception):
    """A custody step ended the invocation with ``status``."""

    def __init__(self, status: Status, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status: Status = status
        self.detail = detail


def _storage_or(status: Status, exc: OSError) -> CustodyError:
    if isinstance(exc, StorageError):
        return CustodyError("storage_exhausted", str(exc))
    return CustodyError(status, str(exc))


@dataclass
class PrivateTree:
    """Descriptors on ``.exec/<id>/``, its ``in/`` and its ``out/``."""

    invocation_id: str
    root_fd: int
    in_fd: int
    out_fd: int

    def close(self) -> None:
        """Close the three descriptors."""
        for fd in (self.out_fd, self.in_fd, self.root_fd):
            os.close(fd)


def _make_dir(parent_fd: int, name: str, mode: int, me: Identity) -> int:
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        raise CustodyError(
            "containment_failed", f"{name} already exists in a supervisor tree"
        ) from None
    except OSError as exc:
        if _is_storage(exc):
            raise CustodyError("storage_exhausted", str(exc)) from None
        raise
    fd = open_dir(parent_fd, name)
    os.fchown(fd, me.supervisor_uid, me.supervisor_gid)
    os.fchmod(fd, mode)
    return fd


def create_tree(exec_fd: int, invocation_id: str, me: Identity) -> PrivateTree:
    """Create ``.exec/<invocation_id>/{in,out}``, supervisor-owned."""
    root = _make_dir(exec_fd, invocation_id, EXEC_DIR_MODE, me)
    try:
        in_fd = _make_dir(root, IN_DIR, EXEC_IN_MODE, me)
        try:
            out_fd = _make_dir(root, OUT_DIR, EXEC_DIR_MODE, me)
        except BaseException:
            os.close(in_fd)
            raise
    except BaseException:
        os.close(root)
        raise
    return PrivateTree(invocation_id, root, in_fd, out_fd)


def copy_inputs(
    entry_fd: int,
    tree: PrivateTree,
    names: Iterable[str],
    max_input_bytes: int,
    me: Identity,
) -> tuple[FileDigest, ...]:
    """
    Copy each named inbox input once into ``in/``, hashing the private copy.

    A missing, non-regular, symlinked or oversized input (at ``fstat`` or
    grown during the copy) is ``input_invalid``; a write failure on the
    volume is ``storage_exhausted``.
    """
    digests: list[FileDigest] = []
    owner = (me.supervisor_uid, me.supervisor_gid, PRIVATE_INPUT_MODE)
    for name in names:
        try:
            size, sha256 = copy_capped(
                entry_fd, name, tree.in_fd, name, max_input_bytes, owner
            )
        except FsError as exc:
            raise CustodyError("input_invalid", str(exc)) from None
        except OSError as exc:
            raise _storage_or("input_invalid", exc) from None
        digests.append(FileDigest(name=name, size_bytes=size, sha256=sha256))
    try:
        os.fsync(tree.in_fd)
    except OSError as exc:
        raise CustodyError("storage_exhausted", str(exc)) from None
    return tuple(digests)


def hand_over(tree: PrivateTree, uid: int, gid: int) -> None:
    """
    ``out/`` → attempt ``0700``; the invocation directory → ``supervisor:gid`` ``0710``.

    The invocation directory stays supervisor-owned: an owner may ``chmod``,
    so an attempt-owned one would let the child write beside ``out/``, where
    no watchdog or cap counts its bytes or inodes.
    """
    os.fchmod(tree.out_fd, EXEC_DIR_MODE)
    os.fchown(tree.out_fd, uid, gid)
    os.fchmod(tree.root_fd, EXEC_RUN_MODE)
    os.fchown(tree.root_fd, -1, gid)


def take_back(tree: PrivateTree, me: Identity) -> None:
    """Re-own both directories to the supervisor, then restore ``0700``."""
    for fd in (tree.root_fd, tree.out_fd):
        os.fchown(fd, me.supervisor_uid, me.supervisor_gid)
        os.fchmod(fd, EXEC_DIR_MODE)


@dataclass(frozen=True)
class Validation:
    """What survived validation, and why anything did not."""

    outputs: tuple[FileDigest, ...]
    problems: tuple[str, ...]


def _hash_regular(dir_fd: int, name: str, expected: os.stat_result, cap: int) -> str:
    fd = os.open(name, O_READ, dir_fd=dir_fd)
    try:
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) != (expected.st_dev, expected.st_ino):
            raise FsError("not_regular", f"{name} changed during validation")
        digest = hashlib.sha256()
        size = 0
        while piece := os.read(fd, min(_STEP, cap + 1 - size)):
            size += len(piece)
            if size > cap:
                raise FsError("too_large", f"{name} grew during validation")
            digest.update(piece)
        if size != expected.st_size:
            raise FsError("not_regular", f"{name} changed size during validation")
        return digest.hexdigest()
    finally:
        os.close(fd)


def _problem(
    name: str, info: os.stat_result, uid: int, allowed: frozenset[str]
) -> str | None:
    if name not in allowed:
        return f"{name}: name not allowlisted"
    if not stat.S_ISREG(info.st_mode):
        return f"{name}: not a regular file"
    if info.st_nlink != 1:
        return f"{name}: {info.st_nlink} links"
    if info.st_uid != uid:
        return f"{name}: owned by {info.st_uid}"
    return None


def _check_one(
    tree: PrivateTree, name: str, uid: int, allowed: frozenset[str], budget: int
) -> FileDigest | str:
    info = os.stat(name, dir_fd=tree.out_fd, follow_symlinks=False)
    problem = _problem(name, info, uid, allowed)
    if problem is not None:
        return problem
    if info.st_size > budget:
        return f"{name}: outputs exceed the byte cap"
    try:
        sha256 = _hash_regular(tree.out_fd, name, info, info.st_size)
    except OSError as exc:
        return f"{name}: {exc}"
    return FileDigest(name=name, size_bytes=info.st_size, sha256=sha256)


def validate_outputs(
    tree: PrivateTree,
    uid: int,
    allowed: frozenset[str],
    *,
    max_output_files: int,
    max_output_bytes: int,
    me: Identity,
) -> Validation:
    """
    Validate and hash ``out/`` after convergence; delete everything invalid.

    Any problem fails the whole set (the caller ends ``output_invalid`` and
    publishes nothing); then every entry is deleted, valid or not.
    """
    names = list_dir(tree.out_fd)
    problems: list[str] = []
    if len(names) > max_output_files:
        problems.append(f"{len(names)} entries > {max_output_files}")
    accepted: list[FileDigest] = []
    budget = max_output_bytes
    for name in sorted(names):
        result = _check_one(tree, name, uid, allowed, budget)
        if isinstance(result, str):
            problems.append(result)
        else:
            budget -= result.size_bytes
            accepted.append(result)
    if problems:
        for name in names:
            remove_entry(tree.out_fd, name, me.supervisor_uid, me.supervisor_gid)
        return Validation((), tuple(problems))
    return Validation(tuple(accepted), ())


def publish(
    outbox_fd: int,
    tree: PrivateTree,
    outputs: Iterable[FileDigest],
    broker_gid: int,
    me: Identity,
) -> None:
    """
    Publish copies of ``outputs`` into a fresh ``.out/<invocation_id>/``.

    Each copy is re-hashed while written and must equal the validated
    digest. Nothing is published on failure: a partial entry is removed.
    """
    entry = _make_dir(outbox_fd, tree.invocation_id, EXEC_DIR_MODE, me)
    try:
        owner = (me.supervisor_uid, broker_gid, RECORD_MODE)
        for output in outputs:
            size, sha256 = copy_capped(
                tree.out_fd, output.name, entry, output.name, output.size_bytes, owner
            )
            if (size, sha256) != (output.size_bytes, output.sha256):
                raise CustodyError(
                    "containment_failed", f"{output.name} changed after validation"
                )
        os.fchmod(entry, OUTBOX_DIR_MODE)
        os.fchown(entry, me.supervisor_uid, broker_gid)
        os.fsync(entry)
        os.fsync(outbox_fd)
    except BaseException as exc:
        os.close(entry)
        remove_entry(
            outbox_fd, tree.invocation_id, me.supervisor_uid, me.supervisor_gid
        )
        if isinstance(exc, CustodyError):
            raise
        if isinstance(exc, OSError):
            status: Status = (
                "storage_exhausted" if _is_storage(exc) else "containment_failed"
            )
            raise CustodyError(status, str(exc)) from None
        raise
    os.close(entry)


_STORAGE_ERRNOS: Final = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EIO})


def _is_storage(exc: OSError) -> bool:
    return isinstance(exc, StorageError) or exc.errno in _STORAGE_ERRNOS


def discard_tree(exec_fd: int, invocation_id: str, me: Identity) -> bool:
    """Delete ``.exec/<invocation_id>`` descriptor-relatively (chown-to-self first)."""
    return remove_entry(exec_fd, invocation_id, me.supervisor_uid, me.supervisor_gid)
