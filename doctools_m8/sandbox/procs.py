"""
Processes and kernel objects of an attempt uid (media D-25, EXT-01).

**Kill-by-uid convergence**, never a process-group kill: enumerate
``/proc``, ``SIGSTOP`` every process holding the attempt uid (so it forks no
more), ``SIGKILL`` them, reap every exited child (the supervisor is the
subreaper), and rescan until two consecutive scans find none. A population
that does not converge within the configured rounds is
``containment_failed``.

The **containment audit** reads ``/proc/sysvipc/{shm,msg,sem}``: with the
per-child filter no attempt can create such an object, so finding one owned
by the attempt uid is ``containment_failed``.
"""

from __future__ import annotations

import os
import signal
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "SYSVIPC_TABLES",
    "Reaper",
    "converge",
    "pids_of_uid",
    "sysvipc_owned_by",
]

SYSVIPC_TABLES: Final = ("shm", "msg", "sem")
_UID_COLUMNS: Final = ("uid", "cuid")


def _uids(status: bytes) -> tuple[int, ...] | None:
    for line in status.splitlines():
        if line.startswith(b"Uid:"):
            return tuple(int(part) for part in line.split()[1:5])
    return None


def pids_of_uid(uid: int, proc: str = "/proc") -> list[int]:
    """
    Every process holding ``uid`` as real, effective, saved or filesystem uid.

    A process that exits during the scan is skipped; a kernel thread or a
    zombie reports its own uids, which is what convergence needs.
    """
    found: list[int] = []
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc, name, "status"), "rb") as handle:
                uids = _uids(handle.read())
        except (FileNotFoundError, ProcessLookupError):
            continue
        if uids is not None and uid in uids:
            found.append(int(name))
    return sorted(found)


@dataclass
class Reaper:
    """
    Reaps every exited child of the supervisor, recording the watched ones.

    As PID 1 and subreaper, the supervisor inherits every orphan; ``reap``
    collects all of them without blocking, so no zombie of an earlier
    attempt survives into a later one.
    """

    statuses: dict[int, int] = field(default_factory=dict)

    def reap(self) -> None:
        """Collect every exited child without blocking."""
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            self.statuses[pid] = status


def _signal_all(pids: Iterable[int], signum: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, signum)
        except ProcessLookupError:
            continue


def converge(
    uid: int,
    *,
    rounds: int,
    reaper: Reaper,
    pause: float = 0.01,
    scan: Callable[[int], list[int]] = pids_of_uid,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """
    Kill every process of ``uid`` until two consecutive scans find none.

    A round that signals waits ``pause`` seconds before reaping, so a killed
    process has time to exit: ``rounds`` × ``pause`` bounds how long a
    population may take to die. Returns ``False`` when ``rounds`` scans pass
    without convergence; the caller then ends the invocation
    ``containment_failed`` and exits.
    """
    empty_scans = 0
    for _ in range(rounds):
        reaper.reap()
        pids = scan(uid)
        if not pids:
            empty_scans += 1
            if empty_scans == 2:
                return True
            continue
        empty_scans = 0
        _signal_all(pids, signal.SIGSTOP)
        _signal_all(pids, signal.SIGKILL)
        sleep(pause)
        reaper.reap()
    return False


def sysvipc_owned_by(uid: int, root: str = "/proc/sysvipc") -> list[str]:
    """
    The System V IPC objects owned or created by ``uid``.

    Each finding is ``"<table>:<key>"``. A table the kernel does not expose
    (no System V IPC configured) holds nothing.
    """
    findings: list[str] = []
    for table in SYSVIPC_TABLES:
        try:
            with open(os.path.join(root, table), "rb") as handle:
                lines = handle.read().decode("ascii", "replace").splitlines()
        except FileNotFoundError:
            continue
        if not lines:
            continue
        header = lines[0].split()
        columns = [header.index(name) for name in _UID_COLUMNS if name in header]
        if not columns:
            findings.append(f"{table}:unreadable-header")
            continue
        for line in lines[1:]:
            values = line.split()
            if any(int(values[column]) == uid for column in columns):
                findings.append(f"{table}:{values[0]}")
    return findings
