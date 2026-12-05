"""
The child launcher, run unprivileged against the test's own uid.

These tests converge on the child's process group
(:func:`tests.sandbox_support.group_launch`); the privileged suite runs the
real kill-by-uid convergence under attempt uids.
"""

from __future__ import annotations

import json
import os
import resource
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from doctools_m8.sandbox import launch
from doctools_m8.sandbox.fsutil import O_DIR
from doctools_m8.sandbox.launch import (
    CHILD_CORE_LIMIT,
    ChildSpec,
    LaunchError,
    cpu_limits,
    measure_outputs,
    run_child,
)
from doctools_m8.sandbox.procs import Reaper
from doctools_m8.sandbox.seccomp import install, load_program
from doctools_m8.sandbox.settings import Caps
from tests.sandbox_support import SMALL_CAPS, group_launch

INSTALL = install(load_program())


@pytest.fixture
def out_fd(tmp_path: Path) -> Iterator[int]:
    (tmp_path / "out").mkdir()
    fd = os.open(tmp_path / "out", O_DIR)
    yield fd
    os.close(fd)


def spec(out_fd: int, code: str, *, lease: float = 30.0, **caps: int) -> ChildSpec:
    values = dict(SMALL_CAPS, nproc=1 << 20, memory_bytes=1 << 31)
    values.update(caps)
    return ChildSpec(
        argv=[sys.executable, "-I", "-c", code],
        uid=os.getuid(),
        gid=os.getgid(),
        out_fd=out_fd,
        caps=Caps(**values),
        deadline=time.monotonic() + lease,
        install_filter=INSTALL,
        watch_interval=0.02,
        kill_rounds=200,
        drop_groups=False,
    )


def run(child: ChildSpec) -> launch.ChildRun:
    return group_launch(child, Reaper())


def test_a_normal_exit_counts_its_streams(tmp_path: Path, out_fd: int) -> None:
    code = (
        "import os, sys\n"
        "sys.stdout.write('o' * 10); sys.stderr.write('e' * 3)\n"
        "open('result.json', 'w').write(os.getcwd())\n"
    )
    result = run(spec(out_fd, code))
    assert result.returncode == 0 and result.killed is None and result.converged
    assert (result.streams.stdout_bytes, result.streams.stderr_bytes) == (10, 3)
    assert not result.streams.truncated
    assert (tmp_path / "out" / "result.json").read_text() == str(tmp_path / "out")


def test_the_environment_is_sanitized(tmp_path: Path, out_fd: int) -> None:
    os.environ["DOCTOOLS_TEST_SECRET"] = "canary"
    try:
        code = "import os, json; open('env', 'w').write(json.dumps(dict(os.environ)))"
        run(spec(out_fd, code))
    finally:
        del os.environ["DOCTOOLS_TEST_SECRET"]
    assert "canary" not in (tmp_path / "out" / "env").read_text()


def test_a_flood_is_bounded_and_flagged(out_fd: int) -> None:
    code = "import sys\nfor _ in range(64): sys.stdout.write('x' * 65536)\n"
    result = run(spec(out_fd, code, max_stream_bytes=1000))
    assert result.streams.stdout_bytes == 1000 and result.streams.truncated
    assert result.returncode == 0


def test_the_lease_kills(out_fd: int) -> None:
    started = time.monotonic()
    result = run(spec(out_fd, "import time; time.sleep(60)", lease=0.3))
    assert result.killed == "lease" and result.converged
    assert time.monotonic() - started < 10


def test_an_expired_lease_never_waits(out_fd: int) -> None:
    result = run(spec(out_fd, "import time; time.sleep(60)", lease=-1))
    assert result.killed == "lease"


def test_too_many_files_trip_the_watchdog(out_fd: int) -> None:
    code = (
        "import time\nfor i in range(10000): open(f'f{i}', 'w').close()\ntime.sleep(60)"
    )
    result = run(spec(out_fd, code, lease=10, max_output_files=50))
    assert result.killed == "output_files"


def test_too_many_bytes_trip_the_watchdog(out_fd: int) -> None:
    code = "import time\nfor i in range(3): open(f'b{i}', 'wb').write(b'x' * 60000)\ntime.sleep(60)"
    result = run(spec(out_fd, code, lease=10, max_output_bytes=100000))
    assert result.killed == "output_bytes"


def test_outputs_within_the_caps_run_to_the_lease(out_fd: int) -> None:
    code = "import time\nopen('big', 'wb').write(b'x' * 50000)\ntime.sleep(60)"
    result = run(spec(out_fd, code, lease=1.0, max_output_bytes=100000))
    assert result.killed == "lease"


# CPython ignores SIGXFSZ, so the cap surfaces as EFBIG (27) on the write.
FSIZE_CHILD = """
import os
fd = os.open("big", os.O_WRONLY | os.O_CREAT, 0o600)
try:
    while True:
        os.write(fd, b"x" * 65536)
except OSError as exc:
    raise SystemExit(7 if exc.errno == 27 else 1)
"""


def test_rlimit_fsize_stops_a_single_file(tmp_path: Path, out_fd: int) -> None:
    result = run(spec(out_fd, FSIZE_CHILD, max_output_bytes=100000))
    assert result.returncode == 7
    assert (tmp_path / "out" / "big").stat().st_size == 100000


def test_death_by_sigxfsz_is_an_output_breach(tmp_path: Path, out_fd: int) -> None:
    # A native binary keeps SIGXFSZ's default action: the write at the cap
    # kills it, and the file stops at exactly the cap the watchdog allows.
    code = (
        "import signal\nsignal.signal(signal.SIGXFSZ, signal.SIG_DFL)\n" + FSIZE_CHILD
    )
    result = run(spec(out_fd, code, max_output_bytes=100000))
    assert result.returncode == -signal.SIGXFSZ
    assert result.killed == "output_bytes"
    assert (tmp_path / "out" / "big").stat().st_size == 100000


BUSY = "while True:\n    pass\n"


def test_the_child_runs_at_core_one_and_the_cpu_pair(
    tmp_path: Path, out_fd: int
) -> None:
    # Core 1, never 0: a piped core_pattern handler would get the dump at 0.
    _, core_hard = resource.getrlimit(resource.RLIMIT_CORE)
    if core_hard == 0:
        pytest.skip("this runner's hard RLIMIT_CORE is 0")
    code = (
        "import json, resource\n"
        "limits = [resource.getrlimit(resource.RLIMIT_CORE),\n"
        "          resource.getrlimit(resource.RLIMIT_CPU)]\n"
        "open('result.json', 'w').write(json.dumps(limits))\n"
    )
    assert run(spec(out_fd, code, cpu_seconds=7)).returncode == 0
    core, cpu = json.loads((tmp_path / "out" / "result.json").read_text())
    _, cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)
    assert core == [CHILD_CORE_LIMIT, CHILD_CORE_LIMIT] == [1, 1]
    assert cpu == list(cpu_limits(7, cpu_hard))


def test_the_cpu_cap_ends_the_child_with_sigxcpu(out_fd: int) -> None:
    # Soft limit at the cap: the kernel's SIGXCPU says why the child died.
    started = time.monotonic()
    result = run(spec(out_fd, BUSY, lease=30, cpu_seconds=1))
    assert result.returncode == -signal.SIGXCPU
    assert result.killed == "cpu" and result.converged
    assert time.monotonic() - started < 15


def test_a_child_that_ignores_sigxcpu_dies_at_the_hard_limit(out_fd: int) -> None:
    # One second later SIGKILL ends it: an ordinary failure, not a cap breach.
    code = "import signal\nsignal.signal(signal.SIGXCPU, signal.SIG_IGN)\n" + BUSY
    result = run(spec(out_fd, code, lease=30, cpu_seconds=1))
    assert result.returncode == -signal.SIGKILL
    assert result.killed is None


@pytest.mark.parametrize(
    ("seconds", "current_hard", "expected"),
    [
        (30, resource.RLIM_INFINITY, (30, 31)),
        (30, 100, (30, 31)),
        (30, 31, (30, 31)),
        (30, 20, (19, 20)),
        (30, 1, (1, 1)),
        (1, resource.RLIM_INFINITY, (1, 2)),
    ],
)
def test_cpu_limits_keep_a_second_between_soft_and_hard(
    seconds: int, current_hard: int, expected: tuple[int, int]
) -> None:
    assert cpu_limits(seconds, current_hard) == expected


def test_the_filter_applies_to_the_child(out_fd: int) -> None:
    code = "import os, sys\ntry:\n    os.setsid()\nexcept PermissionError:\n    sys.exit(5)\n"
    assert run(spec(out_fd, code)).returncode == 5


def test_a_missing_program_is_a_launch_error(out_fd: int) -> None:
    child = spec(out_fd, "")
    broken = ChildSpec(**{**child.__dict__, "argv": ["/nonexistent/program"]})
    with pytest.raises(LaunchError):
        run_child(broken, Reaper())


def test_a_lost_child_reports_no_returncode(out_fd: int) -> None:
    child = spec(out_fd, "pass")
    groups: list[int] = []

    def converge(uid: int, *, rounds: int, reaper: Reaper, pause: float) -> bool:
        reaper.statuses.clear()  # someone else collected it
        return True

    real_start = launch._start

    def start(s: ChildSpec):  # type: ignore[no-untyped-def]
        process = real_start(s)
        groups.append(process.pid)
        return process

    launch._start = start  # type: ignore[assignment]
    try:
        result = run_child(child, Reaper(), converge_fn=converge)
    finally:
        launch._start = real_start  # type: ignore[assignment]
    assert result.returncode is None


def test_a_failed_convergence_is_reported(out_fd: int) -> None:
    child = spec(out_fd, "import time; time.sleep(60)", lease=0.1)
    groups: list[int] = []
    real_start = launch._start

    def start(s: ChildSpec):  # type: ignore[no-untyped-def]
        process = real_start(s)
        groups.append(process.pid)
        return process

    launch._start = start  # type: ignore[assignment]
    try:
        result = run_child(child, Reaper(), converge_fn=lambda uid, **kw: False)
    finally:
        launch._start = real_start  # type: ignore[assignment]
        os.killpg(groups[0], signal.SIGKILL)
        os.waitpid(groups[0], 0)
    assert not result.converged and result.killed == "lease"


def test_measure_walks_subdirectories_and_stops_early(
    tmp_path: Path, out_fd: int
) -> None:
    root = tmp_path / "out"
    (root / "a").write_bytes(b"12345")
    (root / "d").mkdir()
    (root / "d" / "b").write_bytes(b"123")
    (root / "d" / "e").mkdir()
    assert measure_outputs(out_fd, 100) == (4, 8)
    for i in range(10):
        (root / "d" / "e" / f"f{i}").write_bytes(b"")
    entries, _ = measure_outputs(out_fd, 5)
    assert entries == 6


def test_measure_skips_vanishing_and_unopenable_entries(
    tmp_path: Path, out_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "out"
    (root / "gone").write_bytes(b"")
    (root / "locked").mkdir()
    real_stat = os.stat

    def stat(name: object, *args: object, **kwargs: object) -> os.stat_result:
        if name == "gone":
            raise FileNotFoundError(name)
        return real_stat(name, *args, **kwargs)  # type: ignore[arg-type]

    def open_dir(fd: int, name: str) -> int:
        raise PermissionError(13, "denied")

    monkeypatch.setattr(launch.os, "stat", stat)
    monkeypatch.setattr(launch, "open_dir", open_dir)
    assert measure_outputs(out_fd, 100) == (1, 0)


def test_limits_are_only_ever_lowered() -> None:
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert launch._lowered(resource.RLIMIT_NOFILE, hard + 1) == (hard, hard)
    assert launch._lowered(resource.RLIMIT_NOFILE, 3) == (3, 3)
    _, hard_as = resource.getrlimit(resource.RLIMIT_AS)
    if hard_as == resource.RLIM_INFINITY:
        assert launch._lowered(resource.RLIMIT_AS, 1 << 40) == (1 << 40, 1 << 40)


def test_an_early_stop_closes_the_pending_directories(
    tmp_path: Path, out_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("a", "b", "c"):
        (tmp_path / "out" / name).mkdir()
    opened: list[int] = []
    real_open_dir = launch.open_dir

    def open_dir(fd: int, name: str) -> int:
        opened.append(real_open_dir(fd, name))
        return opened[-1]

    monkeypatch.setattr(launch, "open_dir", open_dir)
    assert measure_outputs(out_fd, 1)[0] == 2
    assert opened
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)
