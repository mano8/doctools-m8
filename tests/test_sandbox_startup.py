"""Start-up assertions: capabilities, mount allowlist, volume isolation, self-tests."""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import stat
from pathlib import Path
from typing import Any

import pytest

from doctools_m8.sandbox import startup
from doctools_m8.sandbox.seccomp import install, load_program, native_architecture
from doctools_m8.sandbox.startup import (
    EXT4_MAGIC,
    XFS_MAGIC,
    StartupError,
    assert_capabilities,
    assert_mounts,
    assert_volumes,
    check_ffprobe,
    hold_attempt_ids,
    lock_self_test,
    parse_mountinfo,
    prepare_process,
    seccomp_self_test,
)
from tests.sandbox_support import broker, settings

D25 = "00000000000000e5"


def caps_file(tmp_path: Path, **fields: str) -> str:
    values = {
        "CapInh": "0" * 16,
        "CapPrm": D25,
        "CapEff": D25,
        "CapBnd": D25,
        "CapAmb": "0" * 16,
    }
    values.update(fields)
    path = tmp_path / "status"
    path.write_text("Name:\tx\n" + "".join(f"{k}:\t{v}\n" for k, v in values.items()))
    return str(path)


def test_exactly_the_d25_capabilities(tmp_path: Path) -> None:
    assert_capabilities(caps_file(tmp_path))


@pytest.mark.parametrize(
    "fields",
    [
        {"CapEff": "00000000000000e7"},  # + DAC_OVERRIDE
        {"CapPrm": "00000000002000e5"},  # + SYS_ADMIN
        {"CapEff": "00000000000000e4"},  # - CHOWN
        {"CapAmb": "0000000000000001"},
        {"CapInh": "0000000000000080"},
    ],
)
def test_any_other_capability_set_refuses(
    tmp_path: Path, fields: dict[str, str]
) -> None:
    with pytest.raises(StartupError):
        assert_capabilities(caps_file(tmp_path, **fields))


# The measured table of a D-25 container (Docker 29, --read-only, --ipc none),
# with /dev/mqueue masked by a root 0755 tmpfs and the two broker volumes.
DEPLOYED = """\
1046 1009 0:77 / / ro,relatime - overlay overlay rw,lowerdir=/l,upperdir=/u,workdir=/w
1048 1046 0:100 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw
1049 1046 0:101 / /dev rw,nosuid - tmpfs tmpfs rw,size=65536k,mode=755,inode64
1050 1049 0:102 / /dev/pts rw,nosuid,noexec,relatime - devpts devpts rw,gid=5,mode=620,ptmxmode=666
1051 1046 0:103 / /sys ro,nosuid,nodev,noexec,relatime - sysfs sysfs ro
1052 1051 0:30 / /sys/fs/cgroup ro,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw
1053 1049 0:104 / /dev/mqueue rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs rw,mode=755,inode64
1054 1046 8:3 /c/hostname /etc/hostname ro,relatime - ext4 /dev/sda3 rw
1055 1046 8:3 /c/hosts /etc/hosts ro,relatime - ext4 /dev/sda3 rw
1056 1046 8:16 / /work/alpha rw,relatime - ext4 /dev/sdb rw
1057 1046 8:32 / /work/beta rw,relatime - xfs /dev/sdc rw,prjquota
1017 1048 0:101 /null /proc/interrupts rw,nosuid - tmpfs tmpfs rw,size=65536k,mode=755
1015 1048 0:105 / /proc/acpi ro,relatime - tmpfs tmpfs ro,size=4k
1058 1046 0:106 / /run/secrets ro,relatime - tmpfs tmpfs ro
"""

TWO = settings(broker("alpha"), broker("beta", uid=7, gid=7, parent_types=("other",)))


def fake_lstat(overrides: dict[str, Any] | None = None) -> Any:
    def lstat(path: str) -> os.stat_result:
        if path == "/proc/interrupts":
            mode, rdev = stat.S_IFCHR | 0o666, os.makedev(1, 3)
        else:
            mode, rdev = stat.S_IFDIR | 0o755, 0
        values: dict[str, Any] = {"mode": mode, "uid": 0, "gid": 0, "rdev": rdev}
        values.update((overrides or {}).get(path, {}))
        result = os.stat_result(
            (values["mode"], 0, 0, 1, values["uid"], values["gid"], 0, 0, 0, 0)
        )
        return _with_rdev(result, values["rdev"])

    return lstat


class _Stat:
    def __init__(self, base: os.stat_result, rdev: int) -> None:
        self._base = base
        self.st_rdev = rdev

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _with_rdev(base: os.stat_result, rdev: int) -> os.stat_result:
    return _Stat(base, rdev)  # type: ignore[return-value]


def mounts(tmp_path: Path, text: str) -> str:
    path = tmp_path / "mountinfo"
    path.write_text(text)
    return str(path)


def test_the_deployed_table_is_accepted(tmp_path: Path) -> None:
    assert_mounts(TWO, "/work", mounts(tmp_path, DEPLOYED), fake_lstat())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.replace("/ / ro,relatime", "/ / rw,relatime"), "read-only"),
        (lambda t: t + "1060 1049 0:110 / /dev/shm rw - tmpfs shm rw\n", "/dev/shm"),
        (
            lambda t: t.replace(
                "/dev/mqueue rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs",
                "/dev/mqueue rw,nosuid,nodev,noexec,relatime - mqueue mqueue",
            ),
            "mqueue",
        ),
        (
            lambda t: t + "1061 1046 8:3 /x /data rw - ext4 /dev/sda3 rw\n",
            "not allowlisted",
        ),
        (
            lambda t: t.replace("/work/beta rw,relatime", "/work/beta ro,relatime"),
            "writable",
        ),
        (
            lambda t: t.replace(
                "1057 1046 8:32 / /work/beta rw,relatime - xfs /dev/sdc rw,prjquota\n",
                "",
            ),
            "not mounts",
        ),
        (
            lambda t: t + "1062 1046 0:111 / /work rw - tmpfs tmpfs rw\n",
            "not allowlisted",
        ),
    ],
)
def test_the_table_must_equal_the_allowlist(
    tmp_path: Path, change: Any, message: str
) -> None:
    lstat = fake_lstat({"/work": {"mode": stat.S_IFDIR | 0o1777}})
    with pytest.raises(StartupError, match=message):
        assert_mounts(TWO, "/work", mounts(tmp_path, change(DEPLOYED)), lstat)


@pytest.mark.parametrize(
    "override",
    [
        {"mode": stat.S_IFDIR | 0o775},  # group write
        {"uid": 1000},
        {"gid": 5},
        {"mode": stat.S_IFREG | 0o644},
    ],
)
def test_a_writable_tmpfs_root_must_be_root_only(tmp_path: Path, override: Any) -> None:
    with pytest.raises(StartupError, match="^/dev:"):
        assert_mounts(
            TWO, "/work", mounts(tmp_path, DEPLOYED), fake_lstat({"/dev": override})
        )


def test_a_tmpfs_char_device_other_than_null_refuses(tmp_path: Path) -> None:
    lstat = fake_lstat({"/proc/interrupts": {"rdev": os.makedev(1, 5)}})
    with pytest.raises(StartupError, match="interrupts"):
        assert_mounts(TWO, "/work", mounts(tmp_path, DEPLOYED), lstat)


def test_mountinfo_escapes_and_malformed_lines() -> None:
    (mount,) = parse_mountinfo("1 0 0:1 / /a\\040b rw - ext4 /dev/x rw")
    assert mount.mount_point == "/a b" and mount.writable
    with pytest.raises(StartupError, match="unreadable"):
        parse_mountinfo("garbage")


def test_the_real_table_parses() -> None:
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as f:
        assert any(m.mount_point == "/" for m in parse_mountinfo(f.read()))


# -- volumes -------------------------------------------------------------------


@pytest.fixture
def work(tmp_path: Path) -> Path:
    for name in ("alpha", "beta"):
        (tmp_path / name).mkdir()
    return tmp_path


def isolated(**overrides: Any) -> dict[str, Any]:
    devices = {"alpha": 1, "beta": 2}
    values: dict[str, Any] = {
        "statfs_type": lambda path: EXT4_MAGIC,
        "device": lambda path: devices[os.path.basename(path)],
        "project": lambda path: (0, False),
    }
    values.update(overrides)
    return values


def test_two_filesystems_are_isolated(work: Path) -> None:
    assert_volumes(TWO, str(work), **isolated())


def test_two_brokers_on_one_ext4_refuse(work: Path) -> None:
    with pytest.raises(StartupError, match="share one ext4"):
        assert_volumes(TWO, str(work), **isolated(device=lambda path: 9))


@pytest.mark.parametrize(
    ("projects", "accepted"),
    [
        ({"alpha": (11, True), "beta": (12, True)}, True),
        ({"alpha": (11, True), "beta": (11, True)}, False),
        ({"alpha": (0, True), "beta": (12, True)}, False),
        ({"alpha": (11, False), "beta": (12, True)}, False),
    ],
)
def test_one_xfs_needs_distinct_inheriting_projects(
    work: Path, projects: dict[str, tuple[int, bool]], accepted: bool
) -> None:
    kwargs = isolated(
        statfs_type=lambda path: XFS_MAGIC,
        device=lambda path: 9,
        project=lambda path: projects[os.path.basename(path)],
    )
    if accepted:
        assert_volumes(TWO, str(work), **kwargs)
    else:
        with pytest.raises(StartupError, match="project"):
            assert_volumes(TWO, str(work), **kwargs)


@pytest.mark.parametrize("magic", [0x9123683E, 0x01021994, 0x6969, 0x794C7630])
def test_btrfs_tmpfs_nfs_and_overlay_refuse(work: Path, magic: int) -> None:
    with pytest.raises(StartupError, match="not ext4 or xfs"):
        assert_volumes(TWO, str(work), **isolated(statfs_type=lambda path: magic))


def test_a_volume_larger_than_declared_refuses(work: Path) -> None:
    small = settings(broker("alpha", volume_bytes=1))
    with pytest.raises(StartupError, match="volume_bytes"):
        assert_volumes(small, str(work), **isolated())
    few = settings(broker("alpha", volume_inodes=1))
    with pytest.raises(StartupError, match="volume_inodes"):
        assert_volumes(few, str(work), **isolated())


def test_the_real_statfs_and_xattr_probes(work: Path) -> None:
    assert isinstance(startup._statfs_type(str(work)), int)
    with pytest.raises(StartupError, match="statfs failed"):
        startup._statfs_type(str(work / "missing"))
    projid, inherit = startup._project(str(work))  # ext4 answers it too
    assert isinstance(projid, int) and isinstance(inherit, bool)
    assert startup._device(str(work)) == os.stat(work).st_dev


def test_the_xattr_probe_decodes(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def ioctl(fd: int, request: int, buffer: bytes) -> bytes:
        return startup._FSXATTR.pack(0x200, 0, 0, 42, 0)

    monkeypatch.setattr(startup.fcntl, "ioctl", ioctl)
    assert startup._project(str(work)) == (42, True)


def test_a_filesystem_without_the_xattr_refuses(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ioctl(fd: int, request: int, buffer: bytes) -> bytes:
        raise OSError(25, "Inappropriate ioctl for device")

    monkeypatch.setattr(startup.fcntl, "ioctl", ioctl)
    with pytest.raises(StartupError, match="no XFS project"):
        startup._project(str(work))


# -- self-tests ------------------------------------------------------------------


def test_the_lock_self_test_passes_on_a_local_filesystem(tmp_path: Path) -> None:
    (tmp_path / "lock").write_bytes(b"")
    lock_self_test(str(tmp_path / "lock"))


def test_a_lock_that_never_excludes_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "lock").write_bytes(b"")
    monkeypatch.setattr(startup.fcntl, "flock", lambda fd, op: None)
    with pytest.raises(StartupError, match="does not exclude"):
        lock_self_test(str(tmp_path / "lock"))


def test_a_holder_that_cannot_lock_refuses(tmp_path: Path) -> None:
    with pytest.raises(StartupError, match="never took"):
        lock_self_test(str(tmp_path / "missing"), timeout=5)


def test_the_ffprobe_pin(tmp_path: Path) -> None:
    binary = shutil.which("true") or "/bin/true"
    real = os.path.realpath(binary)
    digest = hashlib.sha256(Path(real).read_bytes()).hexdigest()
    check_ffprobe(real, digest)
    with pytest.raises(StartupError, match="differs"):
        check_ffprobe(real, "0" * 64)
    with pytest.raises(StartupError):
        check_ffprobe(str(tmp_path / "missing"), digest)
    (tmp_path / "mine").write_bytes(b"x")
    if os.getuid() != 0:
        with pytest.raises(StartupError, match="root-owned"):
            check_ffprobe(str(tmp_path / "mine"), digest)
    (tmp_path / "link").symlink_to(real)
    with pytest.raises(StartupError):
        check_ffprobe(str(tmp_path / "link"), digest)


def test_the_seccomp_self_test() -> None:
    seccomp_self_test(install(load_program()), native_architecture())

    def broken() -> None:
        raise OSError("no filter")

    with pytest.raises(StartupError, match="does not deny"):
        seccomp_self_test(broken, native_architecture())


def _in_child(function: Any) -> int:
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the forked child reports by exit code
        code = 1
        try:
            code = function()
        except StartupError:
            code = 9
        finally:
            os._exit(code)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def test_prepare_process_in_a_real_child() -> None:
    import ctypes

    assert _in_child(lambda: prepare_process()) == 9  # pytest is not PID 1

    def prepared() -> int:
        prepare_process(require_pid1=False)
        libc = ctypes.CDLL(None, use_errno=True)
        reaper = ctypes.c_int(0)
        libc.prctl(37, ctypes.byref(reaper), 0, 0, 0)  # PR_GET_CHILD_SUBREAPER
        dumpable = libc.prctl(3, 0, 0, 0, 0)  # PR_GET_DUMPABLE
        return 0 if (os.umask(0), reaper.value, dumpable) == (0o077, 1, 0) else 1

    assert _in_child(prepared) == 0


class FakeLibc:
    def __init__(self, result: int = 0) -> None:
        self.result = result
        self.calls: list[tuple[object, ...]] = []

    def prctl(self, *args: object) -> int:
        self.calls.append(args)
        return self.result


def test_prepare_process_sets_the_three_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    libc = FakeLibc()
    masks: list[int] = []
    monkeypatch.setattr(startup.ctypes, "CDLL", lambda *a, **k: libc)
    monkeypatch.setattr(startup.os, "getpid", lambda: 1)
    monkeypatch.setattr(startup.os, "umask", lambda mask: masks.append(mask) or 0o022)
    prepare_process()
    assert [call[:2] for call in libc.calls] == [(36, 1), (4, 0)]
    assert masks == [0o077]


def test_a_supervisor_that_is_not_pid1_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(startup.os, "getpid", lambda: 2)
    with pytest.raises(StartupError, match="PID 1"):
        prepare_process()


def test_a_zero_hard_core_limit_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    # A child could then not be held at 1, and a piped dump would leave.
    libc = FakeLibc()
    monkeypatch.setattr(startup.ctypes, "CDLL", lambda *a, **k: libc)
    monkeypatch.setattr(startup.resource, "getrlimit", lambda which: (0, 0))
    with pytest.raises(StartupError, match="RLIMIT_CORE's hard limit is 0"):
        prepare_process(require_pid1=False)
    assert libc.calls == []  # refused before the process was changed


@pytest.mark.parametrize("limits", [(0, 1), (0, 5), (-1, -1)])
def test_a_hard_core_limit_of_one_or_more_passes(
    monkeypatch: pytest.MonkeyPatch, limits: tuple[int, int]
) -> None:
    libc = FakeLibc()
    monkeypatch.setattr(startup.ctypes, "CDLL", lambda *a, **k: libc)
    monkeypatch.setattr(startup.resource, "getrlimit", lambda which: limits)
    monkeypatch.setattr(startup.os, "umask", lambda mask: 0o022)
    prepare_process(require_pid1=False)
    assert [call[:2] for call in libc.calls] == [(36, 1), (4, 0)]


def test_a_failing_prctl_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(startup.ctypes, "CDLL", lambda *a, **k: FakeLibc(-1))
    with pytest.raises(StartupError, match="prctl"):
        prepare_process(require_pid1=False)


# -- the attempt-uid range -------------------------------------------------------


@pytest.fixture
def admission(tmp_path: Path) -> str:
    path = tmp_path / ".admission"
    path.mkdir(mode=0o711)
    (path / "lock").touch(mode=0o600)
    return str(path)


def held_elsewhere(path: str) -> bool:
    """Whether another open file description cannot take ``path``'s lock."""
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def test_a_range_is_held_until_its_descriptor_closes(admission: str) -> None:
    fd = hold_attempt_ids(admission, range(100, 110))
    path = os.path.join(admission, "uids-100-10")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert held_elsewhere(path)
    os.close(fd)
    assert not held_elsewhere(path)


@pytest.mark.parametrize(
    "other",
    [range(100, 110), range(105, 120), range(90, 101), range(109, 110), range(0, 1000)],
    ids=["same", "overlapping-above", "overlapping-below", "last-uid", "covering"],
)
def test_an_overlapping_live_range_refuses_the_start(
    admission: str, other: range
) -> None:
    fd = hold_attempt_ids(admission, range(100, 110))
    try:
        with pytest.raises(StartupError, match="running supervisor holds attempt uids"):
            hold_attempt_ids(admission, other)
    finally:
        os.close(fd)


def test_disjoint_ranges_coexist(admission: str) -> None:
    first = hold_attempt_ids(admission, range(100, 110))
    second = hold_attempt_ids(admission, range(110, 120))
    third = hold_attempt_ids(admission, range(0, 100))
    for fd in (first, second, third):
        os.close(fd)
    assert sorted(os.listdir(admission)) == [
        "lock",
        "uids-0-100",
        "uids-100-10",
        "uids-110-10",
    ]


def test_stale_ranges_are_removed_or_reused(admission: str) -> None:
    for name in ("uids-95-10", "uids-100-10", "uids-200-5", "uids-x", "state.json"):
        Path(admission, name).touch(mode=0o600)
    fd = hold_attempt_ids(admission, range(100, 110))
    os.close(fd)
    # The stale overlapping range went, this range's own file was reused,
    # and nothing else was touched.
    assert sorted(os.listdir(admission)) == [
        "lock",
        "state.json",
        "uids-100-10",
        "uids-200-5",
        "uids-x",
    ]


def test_a_failed_hold_closes_its_descriptor(
    admission: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A holder the probe did not see (the probe is bypassed here) still makes
    # the hold fail, without leaking the descriptor it opened.
    fd = hold_attempt_ids(admission, range(100, 110))
    monkeypatch.setattr(startup, "_refuse_live_overlaps", lambda *_: None)
    before = set(os.listdir("/proc/self/fd"))
    try:
        with pytest.raises(BlockingIOError):
            hold_attempt_ids(admission, range(100, 110))
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        os.close(fd)
