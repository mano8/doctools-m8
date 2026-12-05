"""
A supervisor killed at every step of a publication (§5.1, C-19).

Each test forks a process that runs one publication and is killed with
``SIGKILL`` at its *k*-th file-system call, for every *k* until the
publication completes. After each kill, the volume holds either no record
under the final name or a complete one, only sweepable temporaries
otherwise, and no lock: the next admission is never ``Contended``, and the
invocation is claimed exactly once.
"""

from __future__ import annotations

import json
import os
import signal
from collections.abc import Callable
from pathlib import Path

from doctools_m8.sandbox.admission import (
    Admitted,
    Admitter,
    Consumed,
    Request,
    Reservation,
    admit,
    read_claims,
)
from doctools_m8.sandbox.fsutil import O_DIR, TEMP_PREFIX, open_dir
from doctools_m8.sandbox.manifest import Keyed, decode_manifest
from doctools_m8.sandbox.status import write_status
from tests.sandbox_support import ME, manifest, settings, volume

HOOKED = (
    "open",
    "write",
    "fsync",
    "fchown",
    "fchmod",
    "link",
    "rename",
    "replace",
    "unlink",
    "close",
)
NOW = 1_800_000_000


def finished_unless_killed_at(step: int, action: Callable[[], object]) -> bool:
    """
    Run ``action`` in a fork that ``SIGKILL``s itself at its ``step``-th call.

    Returns whether the action finished before that call.
    """
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the killed publisher reports by its end
        calls = 0

        def hook(real: Callable[..., object]) -> Callable[..., object]:
            def counted(*args: object, **kwargs: object) -> object:
                nonlocal calls
                calls += 1
                if calls == step:
                    os.kill(os.getpid(), signal.SIGKILL)
                return real(*args, **kwargs)

            return counted

        for name in HOOKED:
            setattr(os, name, hook(getattr(os, name)))
        code = 1
        try:
            action()
            code = 0
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status):
        assert os.WTERMSIG(status) == signal.SIGKILL
        return False
    assert os.waitstatus_to_exitcode(status) == 0
    return True


def _keyed() -> Keyed:
    body = manifest()
    entry = decode_manifest(json.dumps(body).encode(), "run-1", body["invocation_id"])
    assert isinstance(entry, Keyed) and entry.manifest is not None
    return entry


def _only_temporaries(directory: Path, *keep: str) -> None:
    for name in os.listdir(directory):
        assert name in keep or name.startswith(TEMP_PREFIX), name


def test_a_claim_killed_at_any_step_is_absent_or_whole(tmp_path: Path) -> None:
    config = settings()
    entry = _keyed()
    admitter = Admitter(config.brokers[0], config, ME, "c" * 32, lambda: NOW)
    request = Request(entry, Reservation(bytes=1, inodes=1), 60)
    step = 0
    finished = False
    while not finished:
        step += 1
        work = tmp_path / f"step-{step}"
        volume(work, config)
        root = work / "alpha"
        volume_fd = os.open(root, O_DIR)
        claims_fd = open_dir(volume_fd, ".claims")
        try:
            finished = finished_unless_killed_at(
                step, lambda: admit(volume_fd, admitter, request)
            )
            views = {view.invocation_id: view for view in read_claims(claims_fd)}
            claim = views.get(entry.invocation_id)
            assert claim is None or claim.record is not None  # never a partial claim
            _only_temporaries(root / ".claims", entry.invocation_id)
            _only_temporaries(root / ".admission", "lock", "state.json")
            if (root / ".admission" / "state.json").exists():
                json.loads((root / ".admission" / "state.json").read_bytes())
            # The kernel dropped the killed holder's flock: never Contended.
            again = admit(volume_fd, admitter, request)
            assert isinstance(again, Consumed if claim is not None else Admitted)
            (view,) = [v for v in read_claims(claims_fd) if v.record is not None]
            assert view.invocation_id == entry.invocation_id
        finally:
            os.close(claims_fd)
            os.close(volume_fd)
    assert step > 8  # the walk crossed the lock, the claim and state.json


def test_a_status_killed_at_any_step_is_absent_or_whole(tmp_path: Path) -> None:
    data = b'{"record": {"status": "done"}, "kid": "k", "sig": "s"}'
    step = 0
    finished = False
    while not finished:
        step += 1
        directory = tmp_path / f"step-{step}"
        directory.mkdir()
        status_fd = os.open(directory, O_DIR)
        try:
            finished = finished_unless_killed_at(
                step, lambda: write_status(status_fd, "inv", data, os.getgid(), ME)
            )
            if (directory / "inv").exists():
                assert (directory / "inv").read_bytes() == data
            _only_temporaries(directory, "inv")
        finally:
            os.close(status_fd)
    assert (directory / "inv").read_bytes() == data
    assert step > 4
