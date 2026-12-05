"""
The one canonical layout of §5.1 (C-19 as amended by A1).

Every sandbox path lives below one broker volume mounted at
``/work/<broker>``; nothing is ever created at the ``/work`` top level.
:data:`TREES` is the normative table of owners and modes; provisioning
creates what is missing and corrects what drifted, descriptor-relatively,
before the first scan.

Owners are symbolic: ``supervisor`` is the supervisor's own uid/gid (``0:0``
in a deployment), ``broker`` the broker's ``uid:gid``, ``supervisor:broker``
the supervisor's uid with the broker's gid.
"""

from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from typing import Final, Literal

from doctools_m8.sandbox.fsutil import O_DIR, FsError, open_dir
from doctools_m8.sandbox.settings import BrokerConfig

__all__ = [
    "ADMISSION",
    "CLAIMS",
    "EXEC",
    "INBOX",
    "LOCK",
    "OUTBOX",
    "STATE",
    "STATUS",
    "TREES",
    "Identity",
    "LayoutError",
    "Tree",
    "provision",
    "volume_path",
]

Owner = Literal["supervisor", "broker", "supervisor:broker"]

INBOX: Final = "inbox"
ADMISSION: Final = ".admission"
CLAIMS: Final = ".claims"
STATUS: Final = ".status"
OUTBOX: Final = ".out"
EXEC: Final = ".exec"
LOCK: Final = "lock"
STATE: Final = "state.json"


@dataclass(frozen=True)
class Tree:
    """One directory below a broker volume root."""

    name: str
    owner: Owner
    mode: int


TREES: Final = (
    Tree(INBOX, "broker", 0o700),
    Tree(ADMISSION, "supervisor", 0o711),
    Tree(CLAIMS, "supervisor", 0o711),
    Tree(STATUS, "supervisor", 0o711),
    Tree(OUTBOX, "supervisor", 0o711),
    Tree(EXEC, "supervisor", 0o700),
)
"""§5.1: the trees of one broker volume, with their owners and modes."""

ROOT_MODE: Final = 0o711
LOCK_MODE: Final = 0o600
RECORD_MODE: Final = 0o440
"""Claim, status, ``state.json`` and outbox files: ``supervisor:broker``."""
OUTBOX_DIR_MODE: Final = 0o550
EXEC_DIR_MODE: Final = 0o700
EXEC_RUN_MODE: Final = 0o710
"""
The invocation directory's mode while its child runs: ``supervisor:<attempt
gid>``. The child only searches it to reach ``../in``; not owning it, it can
neither ``chmod`` it nor create anything beside ``out/``.
"""
EXEC_IN_MODE: Final = 0o755
PRIVATE_INPUT_MODE: Final = 0o444


class LayoutError(RuntimeError):
    """The volume cannot be brought to §5.1's layout; the supervisor exits."""


@dataclass(frozen=True)
class Identity:
    """The uid/gid pairs provisioning and publication use."""

    supervisor_uid: int
    supervisor_gid: int

    def owner(self, owner: Owner, broker: BrokerConfig) -> tuple[int, int]:
        """The numeric ``(uid, gid)`` of a symbolic owner for ``broker``."""
        if owner == "broker":
            return broker.uid, broker.gid
        if owner == "supervisor:broker":
            return self.supervisor_uid, broker.gid
        return self.supervisor_uid, self.supervisor_gid


def volume_path(work_root: str, broker: BrokerConfig) -> str:
    """``/work/<broker>``: the broker volume's mount point."""
    return os.path.join(work_root, broker.name)


def _ensure_dir(
    parent_fd: int, name: str, uid: int, gid: int, mode: int, me: Identity
) -> None:
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        pass
    fd = open_dir(parent_fd, name)
    try:
        _fix(fd, uid, gid, mode, me)
    finally:
        os.close(fd)


def _fix(fd: int, uid: int, gid: int, mode: int, me: Identity) -> None:
    """Bring ``fd`` to ``uid:gid`` ``mode``; chmod needs ownership, so own first."""
    info = os.fstat(fd)
    if (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) == (uid, gid, mode):
        return
    os.fchown(fd, me.supervisor_uid, me.supervisor_gid)
    os.fchmod(fd, mode)
    os.fchown(fd, uid, gid)


def _ensure_lock(admission_fd: int) -> None:
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    fd = os.open(LOCK, flags, LOCK_MODE, dir_fd=admission_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):  # pragma: no cover - O_RDWR on a
            raise LayoutError("the admission lock is not a regular file")  # dir fails
        os.fchmod(fd, LOCK_MODE)
    finally:
        os.close(fd)


def provision(work_root: str, broker: BrokerConfig, me: Identity) -> None:
    """
    Bring ``/work/<broker>`` to §5.1's layout; never create anything elsewhere.

    The volume root must already exist as a mount point (a directory, not a
    symlink). A component that is not a directory, or any other failure,
    raises :class:`LayoutError`.
    """
    try:
        root_fd = os.open(work_root, O_DIR)
    except OSError as exc:
        raise LayoutError(f"{work_root!r}: {exc.strerror}") from None
    try:
        volume_fd = open_dir(root_fd, broker.name)
    except FsError as exc:
        raise LayoutError(f"volume of broker {broker.name!r}: {exc}") from None
    finally:
        os.close(root_fd)
    try:
        _fix(volume_fd, me.supervisor_uid, me.supervisor_gid, ROOT_MODE, me)
        for tree in TREES:
            uid, gid = me.owner(tree.owner, broker)
            _ensure_dir(volume_fd, tree.name, uid, gid, tree.mode, me)
        admission_fd = open_dir(volume_fd, ADMISSION)
        try:
            _ensure_lock(admission_fd)
        finally:
            os.close(admission_fd)
    except FsError as exc:
        raise LayoutError(f"broker {broker.name!r}: {exc}") from None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise LayoutError(f"broker {broker.name!r}: not a directory") from None
        raise LayoutError(f"broker {broker.name!r}: {exc.strerror}") from None
    finally:
        os.close(volume_fd)
