"""Kill-by-uid convergence, reaping and the System V IPC audit."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from doctools_m8.sandbox.procs import Reaper, converge, pids_of_uid, sysvipc_owned_by


def fake_proc(tmp_path: Path, entries: dict[str, str | None]) -> str:
    for name, status in entries.items():
        (tmp_path / name).mkdir()
        if status is not None:
            (tmp_path / name / "status").write_text(status)
    return str(tmp_path)


def status(*uids: int) -> str:
    return "Name:\tx\nUid:\t" + "\t".join(map(str, uids)) + "\nGid:\t0\t0\t0\t0\n"


def test_pids_of_uid_matches_any_of_the_four_uids(tmp_path: Path) -> None:
    proc = fake_proc(
        tmp_path,
        {
            "10": status(7, 7, 7, 7),
            "11": status(0, 0, 7, 0),  # saved uid
            "12": status(0, 0, 0, 0),
            "13": None,  # exited during the scan
            "14": "Name:\tkthread\n",  # no Uid line
            "self": status(7, 7, 7, 7),
        },
    )
    assert pids_of_uid(7, proc) == [10, 11]


def test_pids_of_uid_reads_the_real_proc() -> None:
    assert os.getpid() in pids_of_uid(os.getuid())


def _sleeper() -> subprocess.Popen[bytes]:
    return subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )


def test_converge_kills_and_reaps_until_two_empty_scans() -> None:
    first, second = _sleeper(), _sleeper()
    alive = {first.pid, second.pid}
    reaper = Reaper()

    def scan(uid: int) -> list[int]:
        reaper.reap()
        for pid in list(alive):
            if pid in reaper.statuses:
                alive.discard(pid)
        return sorted(alive)

    assert converge(os.getuid(), rounds=50, reaper=reaper, scan=scan)
    for process in (first, second):
        assert os.WIFSIGNALED(reaper.statuses[process.pid])
        assert os.WTERMSIG(reaper.statuses[process.pid]) == signal.SIGKILL
        process.returncode = -9


def test_converge_gives_up_after_its_rounds() -> None:
    gone = 2**22 + 12345  # never a live pid: every signal finds no process
    calls: list[int] = []

    def scan(uid: int) -> list[int]:
        calls.append(uid)
        return [gone]

    pauses: list[float] = []
    assert not converge(
        99, rounds=5, reaper=Reaper(), scan=scan, pause=0.25, sleep=pauses.append
    )
    assert len(calls) == 5
    assert pauses == [0.25] * 5  # every signalling round gives the kill time


def test_a_reappearing_process_restarts_the_empty_count() -> None:
    answers = iter([[], [2**22 + 1], [], []])
    assert converge(99, rounds=10, reaper=Reaper(), scan=lambda uid: next(answers))


def test_the_reaper_without_children_returns() -> None:
    reaper = Reaper()
    reaper.reap()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the forked child
        os._exit(3)
    while pid not in reaper.statuses:
        reaper.reap()
    assert os.waitstatus_to_exitcode(reaper.statuses[pid]) == 3


SHM = (
    "       key      shmid perms                  size  cpid  lpid nattch   uid   gid  cuid  cgid      atime      dtime      ctime                   rss                  swap\n"
    "         0          5   600                  4096   100   100      0  1000  1000  1000  1000          0          0 1700000000                     0                     0\n"
    "         0          6   600                  4096   100   100      0  2000  2000  7777  2000          0          0 1700000000                     0                     0\n"
)
MSG = "       key      msqid perms      cbytes       qnum lspid lrpid   uid   gid  cuid  cgid      stime      rtime      ctime\n"


def test_sysvipc_findings_by_owner_or_creator(tmp_path: Path) -> None:
    (tmp_path / "shm").write_text(SHM)
    (tmp_path / "msg").write_text(MSG)
    (tmp_path / "sem").write_text("")
    assert sysvipc_owned_by(1000, str(tmp_path)) == ["shm:0"]
    assert sysvipc_owned_by(7777, str(tmp_path)) == ["shm:0"]
    assert sysvipc_owned_by(4242, str(tmp_path)) == []


def test_sysvipc_missing_tables_and_odd_headers(tmp_path: Path) -> None:
    assert sysvipc_owned_by(1, str(tmp_path)) == []
    (tmp_path / "sem").write_text("key semid\n1 2\n")
    assert sysvipc_owned_by(1, str(tmp_path)) == ["sem:unreadable-header"]


@pytest.mark.skipif(not os.path.exists("/proc/sysvipc/shm"), reason="no SysV IPC")
def test_sysvipc_reads_the_real_tables() -> None:
    assert isinstance(sysvipc_owned_by(2**31 - 2), list)
