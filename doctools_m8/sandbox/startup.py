"""
Start-up assertions of the sandbox supervisor (media D-25, C-19 §5.1).

Each check raises :class:`StartupError`; the supervisor then exits before
its first scan. None of them is skipped in production; tests inject the
``/proc`` paths and the system calls.

* :func:`assert_capabilities` — the effective and permitted sets are exactly
  ``{CHOWN, DAC_READ_SEARCH, SETUID, SETGID, KILL}``, nothing inheritable or
  ambient;
* :func:`assert_mounts` — the mount table equals the declared allowlist:
  ``/`` read-only; the configured broker volumes the only writable data
  mounts; no ``/dev/shm`` and no ``mqueue`` filesystem; every other writable
  mount either a pseudo filesystem that stores nothing (``proc``,
  ``devpts``) or a ``tmpfs`` whose root is a ``root:root`` directory without
  group/other write bits, or a bind of ``/dev/null``;
* :func:`assert_volumes` — each broker volume is ``ext4`` or ``xfs``, its
  ``statvfs`` totals do not exceed the declared size, and every pair is on
  different filesystems or, on one XFS filesystem, under distinct non-zero
  inheriting project ids;
* :func:`lock_self_test` — a child holding ``LOCK_EX`` on the admission lock
  makes a ``LOCK_NB`` attempt fail (D-45);
* :func:`hold_attempt_ids` — no live supervisor holds attempt uids that
  overlap this one's on the volume; this one's range is then held for its
  lifetime;
* :func:`check_ffprobe` — when enabled, the pinned binary is a root-owned
  regular file without group/other write whose SHA-256 equals the pin;
* :func:`seccomp_self_test` — the exported program installs in a child and
  denies ``shmget``;
* :func:`prepare_process` — PID 1, ``PR_SET_CHILD_SUBREAPER``,
  ``PR_SET_DUMPABLE=0``, ``umask 077``, and a hard ``RLIMIT_CORE`` that lets
  every child be held at :data:`~launch.CHILD_CORE_LIMIT`.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import itertools
import os
import re
import resource
import select
import stat
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Final

from doctools_m8.sandbox.fsutil import O_DIR, list_dir
from doctools_m8.sandbox.launch import CHILD_CORE_LIMIT
from doctools_m8.sandbox.layout import LOCK, LOCK_MODE
from doctools_m8.sandbox.settings import BrokerConfig, SandboxSettings

__all__ = [
    "D25_CAPABILITIES",
    "Mount",
    "StartupError",
    "assert_capabilities",
    "assert_mounts",
    "assert_volumes",
    "check_ffprobe",
    "hold_attempt_ids",
    "lock_self_test",
    "parse_mountinfo",
    "prepare_process",
    "seccomp_self_test",
]

D25_CAPABILITIES: Final = {
    "CHOWN": 0,
    "DAC_READ_SEARCH": 2,
    "KILL": 5,
    "SETGID": 6,
    "SETUID": 7,
}
_D25_MASK: Final = sum(1 << bit for bit in D25_CAPABILITIES.values())

EXT4_MAGIC: Final = 0xEF53
XFS_MAGIC: Final = 0x58465342
_SHM: Final = "/dev/shm"  # nosec B108 - a mount point refused, never written
_VOLUME_TYPES: Final = {EXT4_MAGIC: "ext4", XFS_MAGIC: "xfs"}
_STORELESS: Final = frozenset({"proc", "devpts"})
_FS_IOC_FSGETXATTR: Final = 0x801C581F
_FS_XFLAG_PROJINHERIT: Final = 0x00000200
_FSXATTR: Final = struct.Struct("=IIIII8x")
_PR_SET_DUMPABLE: Final = 4
_PR_SET_CHILD_SUBREAPER: Final = 36
_SHMGET_NR: Final = {"x86_64": 29, "aarch64": 194}


class StartupError(RuntimeError):
    """A start-up assertion failed; the supervisor exits."""


# -- capabilities ------------------------------------------------------------


def assert_capabilities(status_path: str = "/proc/self/status") -> None:
    """Effective = permitted = the D-25 set; inheritable and ambient empty."""
    with open(status_path, "rb") as handle:
        fields = {
            line.split(b":")[0].decode(): int(line.split()[1], 16)
            for line in handle.read().splitlines()
            if line.startswith((b"CapInh", b"CapPrm", b"CapEff", b"CapAmb"))
        }
    expected = {"CapEff": _D25_MASK, "CapPrm": _D25_MASK, "CapInh": 0, "CapAmb": 0}
    for name, mask in expected.items():
        if fields.get(name) != mask:
            raise StartupError(
                f"{name} is {fields.get(name, 0):#x}, the D-25 set needs {mask:#x}"
            )


# -- mounts ------------------------------------------------------------------


@dataclass(frozen=True)
class Mount:
    """One ``/proc/self/mountinfo`` line, the fields the allowlist reads."""

    root: str
    mount_point: str
    options: frozenset[str]
    fstype: str
    super_options: frozenset[str]

    @property
    def writable(self) -> bool:
        """Neither the mount nor its superblock is read-only."""
        return "ro" not in self.options and "ro" not in self.super_options


def _unescape(field: str) -> str:
    return (
        field.encode()
        .decode("unicode_escape")
        .encode("latin-1")
        .decode("utf-8", "surrogateescape")
    )


def parse_mountinfo(text: str) -> list[Mount]:
    """Parse ``/proc/self/mountinfo`` (proc(5))."""
    mounts: list[Mount] = []
    for line in text.splitlines():
        left, _, right = line.partition(" - ")
        fields = left.split()
        tail = right.split()
        if len(fields) < 6 or len(tail) < 3:
            raise StartupError(f"unreadable mountinfo line: {line!r}")
        mounts.append(
            Mount(
                root=_unescape(fields[3]),
                mount_point=_unescape(fields[4]),
                options=frozenset(fields[5].split(",")),
                fstype=tail[0],
                super_options=frozenset(tail[2].split(",")),
            )
        )
    return mounts


def _tmpfs_ok(mount: Mount, lstat: Callable[[str], os.stat_result]) -> bool:
    info = lstat(mount.mount_point)
    if stat.S_ISCHR(info.st_mode):
        return info.st_rdev == os.makedev(1, 3)  # a bind of /dev/null
    return (
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == 0
        and info.st_gid == 0
        and not info.st_mode & 0o022
    )


def _holds_nothing(mount: Mount, lstat: Callable[[str], os.stat_result]) -> bool:
    """A mount no child can leave anything on: read-only, storeless, or a root tmpfs."""
    if not mount.writable or mount.fstype in _STORELESS:
        return True
    return mount.fstype == "tmpfs" and _tmpfs_ok(mount, lstat)


def _admitted(
    mount: Mount, volumes: set[str], lstat: Callable[[str], os.stat_result]
) -> bool:
    """Refuse a mount the allowlist does not admit; whether it is a broker volume."""
    point = mount.mount_point
    if mount.fstype == "mqueue" or point == _SHM:
        raise StartupError(f"{point}: no /dev/shm and no mqueue mount may exist")
    if point == "/":
        if mount.writable:
            raise StartupError("/ must be mounted read-only")
        return False
    if point in volumes:
        if not mount.writable:
            raise StartupError(f"{point}: a broker volume must be writable")
        return True
    if _holds_nothing(mount, lstat):
        return False
    raise StartupError(f"{point}: writable {mount.fstype} mount not allowlisted")


def assert_mounts(
    settings: SandboxSettings,
    work_root: str = "/work",
    mountinfo_path: str = "/proc/self/mountinfo",
    lstat: Callable[[str], os.stat_result] = os.lstat,
) -> None:
    """The mount table equals the declared allowlist, or :class:`StartupError`."""
    with open(mountinfo_path, encoding="utf-8", errors="surrogateescape") as handle:
        mounts = parse_mountinfo(handle.read())
    volumes = {os.path.join(work_root, broker.name) for broker in settings.brokers}
    seen = {m.mount_point for m in mounts if _admitted(m, volumes, lstat)}
    missing = sorted(volumes - seen)
    if missing:
        raise StartupError(f"broker volumes are not mounts: {', '.join(missing)}")


# -- volumes -----------------------------------------------------------------


def _statfs_type(path: str) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    buffer = ctypes.create_string_buffer(256)
    if libc.statfs(path.encode(), buffer) != 0:
        error = ctypes.get_errno()
        raise StartupError(f"{path}: statfs failed: {os.strerror(error)}")
    return int(ctypes.c_long.from_buffer(buffer).value)


def _project(path: str) -> tuple[int, bool]:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        raw = fcntl.ioctl(fd, _FS_IOC_FSGETXATTR, bytes(_FSXATTR.size))
    except OSError as exc:
        raise StartupError(f"{path}: no XFS project attributes: {exc}") from None
    finally:
        os.close(fd)
    xflags, _, _, projid, _ = _FSXATTR.unpack(raw)
    return projid, bool(xflags & _FS_XFLAG_PROJINHERIT)


@dataclass(frozen=True)
class _Volume:
    broker: BrokerConfig
    path: str
    fstype: str
    device: int


def _device(path: str) -> int:
    return os.stat(path).st_dev


def _measure(
    broker: BrokerConfig,
    work_root: str,
    statfs_type: Callable[[str], int],
    device: Callable[[str], int],
) -> _Volume:
    path = os.path.join(work_root, broker.name)
    magic = statfs_type(path)
    if magic not in _VOLUME_TYPES:
        raise StartupError(f"{path}: filesystem {magic:#x} is not ext4 or xfs")
    vfs = os.statvfs(path)
    if vfs.f_blocks * vfs.f_frsize > broker.volume_bytes:
        raise StartupError(f"{path}: larger than the declared volume_bytes")
    if vfs.f_files > broker.volume_inodes:
        raise StartupError(f"{path}: more inodes than the declared volume_inodes")
    return _Volume(broker, path, _VOLUME_TYPES[magic], device(path))


def assert_volumes(
    settings: SandboxSettings,
    work_root: str = "/work",
    *,
    statfs_type: Callable[[str], int] = _statfs_type,
    project: Callable[[str], tuple[int, bool]] = _project,
    device: Callable[[str], int] = _device,
) -> None:
    """Type, size and pairwise isolation of every broker volume (§5.1)."""
    volumes = [_measure(b, work_root, statfs_type, device) for b in settings.brokers]
    for first, second in itertools.combinations(volumes, 2):
        if first.device == second.device:
            _assert_projects(first, second, project)


def _assert_projects(
    first: _Volume, second: _Volume, project: Callable[[str], tuple[int, bool]]
) -> None:
    """Two volumes on one filesystem: XFS with distinct, inheriting project ids."""
    if first.fstype != "xfs":
        raise StartupError(
            f"{first.path} and {second.path} share one {first.fstype} filesystem"
        )
    (one, inherit_one), (two, inherit_two) = (project(first.path), project(second.path))
    if not (one and two and one != two and inherit_one and inherit_two):
        raise StartupError(
            f"{first.path} and {second.path} share one XFS filesystem "
            "without distinct inheriting project ids"
        )


# -- lock self-test ------------------------------------------------------------


_UID_RANGE: Final = re.compile(r"^uids-([0-9]{1,10})-([0-9]{1,10})$")
_HELD_FLAGS: Final = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK


def _range_name(ids: range) -> str:
    return f"uids-{ids.start}-{len(ids)}"


def _overlapping(names: Iterable[str], ids: range) -> list[str]:
    """The range files among ``names`` whose uids meet ``ids``."""
    found = []
    for name in names:
        match = _UID_RANGE.match(name)
        if match is not None:
            base, count = int(match[1]), int(match[2])
            if base < ids.stop and ids.start < base + count:
                found.append(name)
    return found


def _refuse_live_overlaps(directory: int, where: str, ids: range) -> None:
    """A held overlapping file refuses the start; a stale one is removed."""
    mine = _range_name(ids)
    for name in _overlapping(list_dir(directory), ids):
        fd = os.open(name, _HELD_FLAGS, dir_fd=directory)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise StartupError(
                    f"{where}/{name}: a running supervisor holds attempt uids "
                    f"overlapping {ids.start}..{ids.stop - 1}"
                ) from None
            if name != mine:
                os.unlink(name, dir_fd=directory)  # its holder has exited
        finally:
            os.close(fd)


def _hold(directory: int, where: str, ids: range) -> int:
    name = _range_name(ids)
    fd = os.open(name, _HELD_FLAGS | os.O_CREAT, LOCK_MODE, dir_fd=directory)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):  # pragma: no cover - O_RDWR
            raise StartupError(f"{where}/{name} is not a regular file")  # on a dir
        os.fchmod(fd, LOCK_MODE)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


def hold_attempt_ids(admission_path: str, ids: range) -> int:
    """
    Hold ``.admission/uids-<base>-<count>`` for this supervisor's lifetime.

    Two supervisors running attempts under one uid would share its
    ``RLIMIT_NPROC`` and every other per-uid kernel count across their PID
    namespaces, where neither can see nor kill the other's processes. Under
    the volume's admission lock, so starting supervisors take turns, every
    range file overlapping ``ids`` is probed with ``LOCK_NB``: a held one
    refuses the start, a stale one is removed. Then this supervisor's own
    file is created or reopened and locked. The descriptor returned keeps the
    lock until it is closed or the process exits. Every sandbox service of a
    deployment mounts every broker volume (media D-25), so each pair of them
    meets on one.
    """
    directory = os.open(admission_path, O_DIR)
    try:
        lock = os.open(LOCK, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _refuse_live_overlaps(directory, admission_path, ids)
            return _hold(directory, admission_path, ids)
        finally:
            os.close(lock)
    finally:
        os.close(directory)


def lock_self_test(lock_path: str, timeout: float = 30.0) -> None:
    """A child holding ``LOCK_EX`` must make a ``LOCK_NB`` attempt fail (D-45)."""
    ready_r, ready_w = os.pipe()
    done_r, done_w = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the forked holder
        try:
            os.close(ready_r)
            os.close(done_w)
            fd = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.write(ready_w, b"1")
            os.read(done_r, 1)
        finally:
            os._exit(0)
    os.close(ready_w)
    os.close(done_r)
    try:
        readable, _, _ = select.select([ready_r], [], [], timeout)
        if not readable or os.read(ready_r, 1) != b"1":
            raise StartupError(f"{lock_path}: the lock holder never took the lock")
        fd = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise StartupError(f"{lock_path}: flock does not exclude")
        finally:
            os.close(fd)
    finally:
        os.close(done_w)
        os.close(ready_r)
        os.waitpid(pid, 0)


# -- ffprobe -------------------------------------------------------------------


def check_ffprobe(path: str, sha256: str) -> None:
    """The pinned binary: root-owned regular file, no g/o write, digest equal."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise StartupError(f"{path}: {exc.strerror}") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise StartupError(f"{path}: not a root-owned, non-writable regular file")
        digest = hashlib.sha256()
        while piece := os.read(fd, 1024 * 1024):
            digest.update(piece)
    finally:
        os.close(fd)
    if digest.hexdigest() != sha256:
        raise StartupError(f"{path}: SHA-256 differs from the pin")


# -- seccomp and process -------------------------------------------------------


def seccomp_self_test(install: Callable[[], None], architecture: str) -> None:
    """Install the program in a child; ``shmget`` must fail with ``EPERM``."""
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the forked probe
        code = 1
        try:
            install()
            libc = ctypes.CDLL(None, use_errno=True)
            result = libc.syscall(_SHMGET_NR[architecture], 0, 4096, 0o1600)
            code = 0 if result == -1 and ctypes.get_errno() == errno.EPERM else 2
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    if os.waitstatus_to_exitcode(status) != 0:
        raise StartupError("the seccomp program does not deny shmget")


def prepare_process(*, require_pid1: bool = True) -> None:
    """PID 1, subreaper, not dumpable, ``umask 077``, children held at core 1."""
    if require_pid1 and os.getpid() != 1:
        raise StartupError("the supervisor must run as PID 1 (no init:)")
    _, core_hard = resource.getrlimit(resource.RLIMIT_CORE)
    if core_hard != resource.RLIM_INFINITY and core_hard < CHILD_CORE_LIMIT:
        raise StartupError(
            f"RLIMIT_CORE's hard limit is {core_hard}: no child could be held at "
            f"{CHILD_CORE_LIMIT}, the limit that stops a piped core dump"
        )
    libc = ctypes.CDLL(None, use_errno=True)
    for option, value in ((_PR_SET_CHILD_SUBREAPER, 1), (_PR_SET_DUMPABLE, 0)):
        if libc.prctl(option, value, 0, 0, 0) != 0:
            raise StartupError(
                f"prctl({option}) failed: {os.strerror(ctypes.get_errno())}"
            )
    os.umask(0o077)
