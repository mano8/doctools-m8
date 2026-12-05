"""
Run one child under its attempt uid and watch it until convergence (D-25).

The child gets ``setgroups([])``, its attempt gid and uid, ``umask 077``, its
own session, cwd ``out/`` (entered through the supervisor's descriptor
before the uid change), ``close_fds``, a sanitized environment, stdin
``/dev/null`` and stdout/stderr on supervisor-owned pipes. Between ``fork``
and ``exec`` it lowers its rlimits (``AS``, ``CPU``, ``FSIZE`` =
``max_output_bytes``, ``NOFILE``, ``NPROC``, ``CORE = 1``), sets
``NO_NEW_PRIVS`` and installs the pinned seccomp program.

The supervisor then drains both streams (counted up to ``max_stream_bytes``
and discarded; never logged), polls ``out/`` every watch interval (bytes and
entry count, walked through the held descriptor), and kills at the lease or
on a cap breach. A child the kernel ended with ``SIGXFSZ`` (``RLIMIT_FSIZE``:
a native binary such as ``ffprobe`` does not survive it) breached the
output cap too, and one it ended with ``SIGXCPU`` (``RLIMIT_CPU``'s soft
limit, one second below its hard one) the CPU cap. Whatever ends the run,
:func:`~procs.converge` kills every process of the uid before this function
returns, so the outputs never change afterwards.
"""

from __future__ import annotations

import contextlib
import os
import resource
import selectors
import signal
import stat
import subprocess  # nosec B404 - the child launcher; argv never comes from the inbox
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import IO, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from doctools_m8.sandbox.fsutil import list_dir, open_dir
from doctools_m8.sandbox.procs import Reaper, converge
from doctools_m8.sandbox.settings import Caps

__all__ = [
    "CHILD_ENV",
    "CHILD_CORE_LIMIT",
    "CHILD_NOFILE",
    "ChildRun",
    "ChildSpec",
    "KillReason",
    "LaunchError",
    "Streams",
    "cpu_limits",
    "measure_outputs",
    "run_child",
]

CHILD_NOFILE: Final = 256
"""``RLIMIT_NOFILE`` of every child: enough for the interpreter and a parser."""

CHILD_CORE_LIMIT: Final = 1
"""
``RLIMIT_CORE`` of every child: exactly 1, never 0. Its memory holds the
document it was given, and ``SIGXCPU``, ``SIGXFSZ`` or a parser crash would
dump it. At 0 the kernel still hands the dump to a piped ``core_pattern``
handler on the host (``systemd-coredump`` keeps it); at exactly 1 it abandons
a piped dump, and one byte is below any file dump's minimum.
"""

CHILD_ENV: Final = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LC_ALL": "C.UTF-8",
    "HOME": "/nonexistent",
}
"""The whole child environment; nothing of the supervisor's is inherited."""

_READ_BYTES: Final = 64 * 1024

KillReason = Literal["lease", "output_bytes", "output_files", "cpu"]
"""
Why a child ended ``killed``: its lease, the watchdog or ``SIGXFSZ`` (output
bytes), the watchdog (output files), or ``SIGXCPU`` (CPU).
"""

_SIGNALLED: Final[dict[int | None, KillReason]] = {
    -signal.SIGXFSZ: "output_bytes",  # the kernel enforced the cap a write reached
    -signal.SIGXCPU: "cpu",  # RLIMIT_CPU's soft limit
}
"""The deaths by a cap the kernel enforces, by the child's negative exit code."""


class LaunchError(RuntimeError):
    """The child could not be started; nothing of the attempt uid ran."""


class Streams(BaseModel):
    """Counts only: the bytes themselves are discarded, never logged."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    stdout_bytes: int = Field(ge=0)
    stderr_bytes: int = Field(ge=0)
    truncated: bool


@dataclass(frozen=True)
class ChildSpec:
    """Everything one child run needs; built by the supervisor."""

    argv: Sequence[str]
    uid: int
    gid: int
    out_fd: int
    caps: Caps
    deadline: float
    """``time.monotonic()`` value of the lease end."""
    install_filter: Callable[[], None]
    watch_interval: float
    kill_rounds: int
    drop_groups: bool = True
    """``setgroups([])``; only an unprivileged test turns it off."""


Converge = Callable[..., bool]


@dataclass(frozen=True)
class ChildRun:
    """How the run ended, after convergence."""

    returncode: int | None
    """The direct child's exit code (negative: its signal); ``None`` if lost."""
    killed: KillReason | None
    converged: bool
    streams: Streams


def _lowered(which: int, value: int) -> tuple[int, int]:
    """
    ``(soft, hard)`` both at ``min(value, current hard limit)``.

    Only lowering is possible without ``CAP_SYS_RESOURCE`` (which the
    supervisor never holds), so a cap above the container's own hard limit
    runs at that limit instead of failing the launch.
    """
    _, hard = resource.getrlimit(which)
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    return value, value


def cpu_limits(seconds: int, current_hard: int) -> tuple[int, int]:
    """
    ``RLIMIT_CPU``'s ``(soft, hard)``: the cap, then one second more.

    The kernel signals ``SIGXCPU`` at the soft limit, which ends an ordinary
    child and tells the supervisor why; ``SIGKILL`` at the hard limit ends
    one that ignores the signal. With soft equal to hard the kernel sends
    ``SIGKILL`` at once, which no one can tell from any other kill. Never
    above ``current_hard``: below it, the soft limit stays a second under.
    """
    hard = seconds + 1
    if current_hard != resource.RLIM_INFINITY:
        hard = min(hard, current_hard)
    return max(min(seconds, hard - 1), min(hard, 1)), hard


def _limits(caps: Caps) -> tuple[tuple[int, int, int], ...]:
    """``(resource, soft, hard)`` of every child rlimit, computed before ``fork``."""
    lowered = [
        (which, *_lowered(which, value))
        for which, value in (
            (resource.RLIMIT_AS, caps.memory_bytes),
            (resource.RLIMIT_FSIZE, caps.max_output_bytes),
            (resource.RLIMIT_NOFILE, CHILD_NOFILE),
            (resource.RLIMIT_NPROC, caps.nproc),
            (resource.RLIMIT_CORE, CHILD_CORE_LIMIT),
        )
    ]
    _, cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)
    lowered.append((resource.RLIMIT_CPU, *cpu_limits(caps.cpu_seconds, cpu_hard)))
    return tuple(lowered)


def _preexec(spec: ChildSpec) -> Callable[[], None]:
    limits = _limits(spec.caps)

    def setup() -> None:  # pragma: no cover - runs between fork and exec
        for which, soft, hard in limits:
            resource.setrlimit(which, (soft, hard))
        spec.install_filter()

    return setup


@dataclass
class _Tally:
    entries: int = 0
    bytes: int = 0


def _tally_dir(fd: int, tally: _Tally, max_entries: int, stack: list[int]) -> None:
    """Count one directory into ``tally``; queue its subdirectories on ``stack``."""
    for name in list_dir(fd):
        try:
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        tally.entries += 1
        if not stat.S_ISDIR(info.st_mode):
            tally.bytes += info.st_size
        if tally.entries > max_entries:
            return
        if stat.S_ISDIR(info.st_mode):
            with contextlib.suppress(OSError):
                stack.append(open_dir(fd, name))


def measure_outputs(out_fd: int, max_entries: int) -> tuple[int, int]:
    """
    ``(entries, bytes)`` below ``out/``, walked through its descriptor.

    Subdirectories are walked too (an invalid output still consumes the
    volume); the walk stops once it has seen more than ``max_entries``.
    Entries that vanish during the walk are skipped.
    """
    tally = _Tally()
    stack = [os.dup(out_fd)]
    while stack and tally.entries <= max_entries:
        fd = stack.pop()
        try:
            _tally_dir(fd, tally, max_entries, stack)
        finally:
            os.close(fd)
    for remaining in stack:
        os.close(remaining)
    return tally.entries, tally.bytes


@dataclass
class _Drain:
    cap: int
    counts: dict[str, int]
    truncated: bool = False

    def add(self, stream: str, data: bytes) -> None:
        kept = min(len(data), self.cap - self.counts[stream])
        self.counts[stream] += kept
        if kept < len(data):
            self.truncated = True


def _read_ready(
    selector: selectors.BaseSelector, drain: _Drain, timeout: float
) -> None:
    for key, _ in selector.select(timeout):
        try:
            data = os.read(key.fd, _READ_BYTES)
        except BlockingIOError:  # pragma: no cover - select said readable
            continue
        if data:
            drain.add(key.data, data)
        else:
            selector.unregister(key.fd)
            os.close(key.fd)


def _breach(spec: ChildSpec) -> KillReason | None:
    entries, total = measure_outputs(spec.out_fd, spec.caps.max_output_files)
    if entries > spec.caps.max_output_files:
        return "output_files"
    if total > spec.caps.max_output_bytes:
        return "output_bytes"
    return None


def _start(spec: ChildSpec) -> subprocess.Popen[bytes]:
    try:
        return subprocess.Popen(  # noqa: S603  # nosec B603 - argv is built by the supervisor
            list(spec.argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=f"/proc/self/fd/{spec.out_fd}",
            env=dict(CHILD_ENV),
            close_fds=True,
            start_new_session=True,
            user=spec.uid,
            group=spec.gid,
            extra_groups=[] if spec.drop_groups else None,
            umask=0o077,
            preexec_fn=_preexec(spec),  # noqa: PLW1509 - the supervisor is single-threaded
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LaunchError(f"cannot start the child: {exc}") from None


def _pipes(process: subprocess.Popen[bytes]) -> selectors.DefaultSelector:
    """The child's two streams, non-blocking, on a selector of their own."""
    selector = selectors.DefaultSelector()
    for name, maybe in (("stdout", process.stdout), ("stderr", process.stderr)):
        pipe = cast("IO[bytes]", maybe)  # PIPE was requested, so never None
        fd = os.dup(pipe.fileno())
        pipe.close()
        os.set_blocking(fd, False)
        selector.register(fd, selectors.EVENT_READ, name)
    return selector


def _watch(
    pid: int,
    spec: ChildSpec,
    reaper: Reaper,
    selector: selectors.BaseSelector,
    drain: _Drain,
    clock: Callable[[], float],
) -> KillReason | None:
    """Drain and poll until the child exits, its lease ends or it breaches a cap."""
    while pid not in reaper.statuses:
        remaining = spec.deadline - clock()
        if remaining <= 0:
            return "lease"
        _read_ready(selector, drain, min(spec.watch_interval, remaining))
        reaper.reap()
        killed = _breach(spec)
        if killed is not None:
            return killed
    return None


def run_child(
    spec: ChildSpec,
    reaper: Reaper,
    *,
    clock: Callable[[], float] = time.monotonic,
    converge_fn: Converge = converge,
) -> ChildRun:
    """Run ``spec``'s child to its end, kill every process of its uid, report."""
    process = _start(spec)
    drain = _Drain(spec.caps.max_stream_bytes, {"stdout": 0, "stderr": 0})
    selector = _pipes(process)
    killed = _watch(process.pid, spec, reaper, selector, drain, clock)
    converged = converge_fn(
        spec.uid, rounds=spec.kill_rounds, reaper=reaper, pause=spec.watch_interval
    )
    if converged:
        while selector.get_map():
            _read_ready(selector, drain, spec.watch_interval)
    for key in list(selector.get_map().values()):
        selector.unregister(key.fd)
        os.close(key.fd)
    selector.close()
    status = reaper.statuses.pop(process.pid, None)
    process.returncode = None if status is None else os.waitstatus_to_exitcode(status)
    if killed is None:
        killed = _SIGNALLED.get(process.returncode)
    return ChildRun(
        returncode=process.returncode,
        killed=killed,
        converged=converged,
        streams=Streams(
            stdout_bytes=drain.counts["stdout"],
            stderr_bytes=drain.counts["stderr"],
            truncated=drain.truncated,
        ),
    )
