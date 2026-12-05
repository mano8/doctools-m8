"""§5.1 serialized admission: quotas, per-parent limit, capacity reservations."""

from __future__ import annotations

import errno
import fcntl
import json
import multiprocessing
import os
import stat
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from doctools_m8.sandbox import admission, fsutil
from doctools_m8.sandbox.admission import (
    Admitted,
    Admitter,
    ClaimRecord,
    Consumed,
    Contended,
    Refused,
    Request,
    Reservation,
    admit,
    ceiling_reservation,
    outstanding,
    read_claims,
    reservation_for,
)
from doctools_m8.sandbox.fsutil import O_DIR
from doctools_m8.sandbox.manifest import Keyed, decode_manifest
from doctools_m8.sandbox.settings import Caps, SandboxSettings
from doctools_m8.sandbox.statuses import LEASE_GRACE_SECONDS
from tests.sandbox_support import ME, SMALL_CAPS, manifest, settings, volume

NOW = 1_800_000_000
TINY = Reservation(bytes=1, inodes=1)


@pytest.fixture
def config() -> SandboxSettings:
    return settings(max_live_claims_per_broker=2, max_invocations_per_parent=3)


@pytest.fixture
def volume_fd(tmp_path: Path, config: SandboxSettings) -> Iterator[int]:
    volume(tmp_path, config)
    fd = os.open(tmp_path / "alpha", O_DIR)
    yield fd
    os.close(fd)


def keyed(parent_id: str = "run-1", ordinal: int = 1, **extra: Any) -> Keyed:
    body = manifest(parent_id=parent_id, ordinal=ordinal, **extra)
    result = decode_manifest(
        json.dumps(body).encode(), parent_id, body["invocation_id"]
    )
    assert isinstance(result, Keyed)
    return result


def run(
    volume_fd: int,
    config: SandboxSettings,
    entry: Keyed,
    *,
    reservation: Reservation = TINY,
    now: int = NOW,
    lease: int = 60,
) -> Admitted | Refused | Contended | Consumed:
    admitter = Admitter(config.brokers[0], config, ME, "a" * 32, lambda: now)
    return admit(volume_fd, admitter, Request(entry, reservation, lease))


def state(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "alpha" / ".admission" / "state.json").read_text())


def test_reservation_arithmetic(config: SandboxSettings) -> None:
    caps = Caps(**SMALL_CAPS)
    one = reservation_for(1, caps, config, 4096)
    assert one.inodes == 3 + 3 + 1 + 4 + config.output_overshoot_inodes + 1 + 4 + 3
    assert one.bytes == (
        2 * caps.max_input_bytes
        + 2 * caps.max_output_bytes
        + config.output_overshoot_bytes
        + admission.RECORD_BYTES
        + one.inodes * 4096  # a block for every entry, directories included
    )
    assert ceiling_reservation(config, 4096) == reservation_for(2, caps, config, 4096)


def test_admission_publishes_a_complete_root_owned_claim(
    tmp_path: Path, volume_fd: int, config: SandboxSettings
) -> None:
    entry = keyed()
    result = run(volume_fd, config, entry, lease=10_000)
    assert isinstance(result, Admitted)
    claim = result.claim
    assert claim.lease_until == NOW + config.max_lease_seconds  # the lease is clamped
    assert (claim.claimed_at, claim.ordinal, claim.kind) == (NOW, 1, "parse")
    path = tmp_path / "alpha" / ".claims" / entry.invocation_id
    info = path.stat()
    assert stat.S_IMODE(info.st_mode) == 0o440 and info.st_nlink == 1
    assert (info.st_uid, info.st_gid) == (ME.supervisor_uid, config.brokers[0].gid)
    assert ClaimRecord.model_validate(json.loads(path.read_bytes())) == claim
    current = state(tmp_path)
    assert current["refusing"] is None and current["live_claims"] == 1
    assert current["enabled_kinds"] == ["inspect", "parse", "merge"]
    assert (
        stat.S_IMODE((tmp_path / "alpha/.admission/state.json").stat().st_mode) == 0o440
    )
    assert isinstance(run(volume_fd, config, entry), Consumed)


def test_live_claim_quota(
    tmp_path: Path, volume_fd: int, config: SandboxSettings
) -> None:
    for parent in ("p1", "p2"):
        assert isinstance(run(volume_fd, config, keyed(parent)), Admitted)
    entry = keyed("p3")
    refused = run(volume_fd, config, entry)
    assert refused == Refused("quota_exceeded")
    assert not (tmp_path / "alpha" / ".claims" / entry.invocation_id).exists()
    assert state(tmp_path)["refusing"] == "quota_exceeded"
    # Once the first two leases expire, the third is admitted.
    later = NOW + config.max_lease_seconds + 1
    assert isinstance(run(volume_fd, config, entry, now=later), Admitted)


def test_a_finished_invocation_no_longer_counts_live(
    tmp_path: Path, volume_fd: int, config: SandboxSettings
) -> None:
    # Live means in flight: a written status ends it before its lease does.
    first = keyed("p1")
    for entry in (first, keyed("p2")):
        assert isinstance(run(volume_fd, config, entry), Admitted)
    third = keyed("p3")
    assert run(volume_fd, config, third) == Refused("quota_exceeded")
    (tmp_path / "alpha" / ".status" / first.invocation_id).write_bytes(b"{}")
    assert isinstance(run(volume_fd, config, third), Admitted)
    assert state(tmp_path)["live_claims"] == 2  # p2 and p3 are in flight


def test_tombstone_quota(tmp_path: Path, config: SandboxSettings) -> None:
    capped = settings(max_tombstones_per_broker=2, max_live_claims_per_broker=10)
    volume(tmp_path, capped)
    fd = os.open(tmp_path / "alpha", O_DIR)
    try:
        for parent in ("p1", "p2"):
            assert isinstance(run(fd, capped, keyed(parent)), Admitted)
        far = NOW + 10**6  # leases long expired: tombstones still count
        assert run(fd, capped, keyed("p3"), now=far) == Refused("quota_exceeded")
    finally:
        os.close(fd)


def test_per_parent_limit_and_ordinal_cap(volume_fd: int) -> None:
    config = settings(max_live_claims_per_broker=10, max_invocations_per_parent=2)
    for ordinal in (1, 2):
        assert isinstance(run(volume_fd, config, keyed("p", ordinal)), Admitted)
    assert run(volume_fd, config, keyed("p", 3)) == Refused(
        "quota_exceeded", per_parent=True
    )
    assert isinstance(run(volume_fd, config, keyed("other", 1)), Admitted)
    assert run(volume_fd, config, keyed("new", 3)) == Refused(
        "quota_exceeded", per_parent=True
    )


def fake_statvfs(available_bytes: int, available_inodes: int, frsize: int = 1):  # type: ignore[no-untyped-def]
    real = os.statvfs

    def statvfs(fd: int) -> Any:
        result = real(fd)
        values = list(result)
        values[1] = frsize  # f_frsize
        values[4] = available_bytes // frsize  # f_bavail
        values[7] = available_inodes  # f_favail
        return os.statvfs_result(values)

    return statvfs


def test_two_reservations_that_fit_once_are_never_both_admitted(
    volume_fd: int, config: SandboxSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admission.os, "statvfs", fake_statvfs(1_000_000, 1000))
    big = Reservation(bytes=600_000, inodes=10)
    assert isinstance(run(volume_fd, config, keyed("p1"), reservation=big), Admitted)
    assert run(volume_fd, config, keyed("p2"), reservation=big) == Refused(
        "capacity_exhausted"
    )


def test_the_reserve_is_kept(volume_fd: int, monkeypatch: pytest.MonkeyPatch) -> None:
    config = settings(volume_reserve_bytes=500_000, volume_reserve_inodes=0)
    monkeypatch.setattr(admission.os, "statvfs", fake_statvfs(1_000_000, 1000))
    assert run(
        volume_fd, config, keyed(), reservation=Reservation(bytes=500_001, inodes=1)
    ) == Refused("capacity_exhausted")
    assert isinstance(
        run(
            volume_fd, config, keyed(), reservation=Reservation(bytes=500_000, inodes=1)
        ),
        Admitted,
    )


def test_inode_exhaustion_refuses_without_a_partial_claim(
    tmp_path: Path,
    volume_fd: int,
    config: SandboxSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(admission.os, "statvfs", fake_statvfs(10**12, 5))
    entry = keyed()
    assert run(
        volume_fd, config, entry, reservation=Reservation(bytes=1, inodes=6)
    ) == Refused("capacity_exhausted")
    assert os.listdir(tmp_path / "alpha" / ".claims") == []


def test_a_reservation_is_held_until_its_entries_are_gone(
    tmp_path: Path,
    volume_fd: int,
    config: SandboxSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(admission.os, "statvfs", fake_statvfs(1_000_000, 1000))
    big = Reservation(bytes=600_000, inodes=10)
    first = run(volume_fd, config, keyed("p1"), reservation=big)
    assert isinstance(first, Admitted)
    expired = first.claim.lease_until + LEASE_GRACE_SECONDS + 1
    out = tmp_path / "alpha" / ".out" / first.claim.invocation_id
    out.mkdir()
    assert run(volume_fd, config, keyed("p2"), reservation=big, now=expired) == Refused(
        "capacity_exhausted"
    )
    out.rmdir()
    assert isinstance(
        run(volume_fd, config, keyed("p2"), reservation=big, now=expired), Admitted
    )


def test_unreadable_claims_count_live_with_the_ceiling_reservation(
    tmp_path: Path, volume_fd: int, config: SandboxSettings
) -> None:
    claims = tmp_path / "alpha" / ".claims"
    (claims / "garbage").write_bytes(b"not json")
    (claims / "wrong-id").write_bytes(
        json.dumps(
            {
                "v": 1,
                "replica_id": "b" * 32,
                "claim_token": "c" * 32,
                "broker": "alpha",
                "parent": None,
                "invocation_id": "another",
                "ordinal": None,
                "kind": None,
                "lease_until": 1,
                "claimed_at": 1,
                "reservation": {"bytes": 1, "inodes": 1},
            }
        ).encode()
    )
    (claims / ".tmp-123").write_bytes(b"ignored")
    os.mkfifo(claims / "fifo")
    claims_fd = os.open(claims, O_DIR)
    try:
        views = {view.invocation_id: view for view in read_claims(claims_fd)}
    finally:
        os.close(claims_fd)
    assert set(views) == {"garbage", "wrong-id", "fifo"}
    assert all(
        view.record is None and view.parent_key() is None for view in views.values()
    )
    garbage = views["garbage"]
    # Live until its retention: the supervisor cannot tell when it ends.
    assert (
        garbage.lease_until(config)
        == garbage.ctime + config.tombstone_retention_seconds
    )
    now = int(time.time())
    assert outstanding(volume_fd, garbage, config, now)
    assert run(volume_fd, config, keyed(), now=now) == Refused("quota_exceeded")


def test_a_claim_vanishing_during_the_scan_is_skipped(
    tmp_path: Path,
    volume_fd: int,
    config: SandboxSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "alpha" / ".claims" / "gone").write_bytes(b"{}")
    monkeypatch.setattr(
        admission, "read_capped", lambda *a: (_ for _ in ()).throw(FileNotFoundError())
    )
    claims_fd = os.open(tmp_path / "alpha" / ".claims", O_DIR)
    try:
        assert read_claims(claims_fd) == []
    finally:
        os.close(claims_fd)


def test_lock_contention_skips_the_broker(
    tmp_path: Path, volume_fd: int, config: SandboxSettings
) -> None:
    holder = os.open(tmp_path / "alpha" / ".admission" / "lock", os.O_RDWR)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        assert isinstance(run(volume_fd, config, keyed()), Contended)
    finally:
        os.close(holder)
    assert isinstance(run(volume_fd, config, keyed()), Admitted)


def test_an_advisory_state_write_failure_never_fails_admission(
    tmp_path: Path,
    volume_fd: int,
    config: SandboxSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def full(*args: object, **kwargs: object) -> None:
        raise fsutil.StorageError(errno.ENOSPC, "full")

    monkeypatch.setattr(admission, "replace_record", full)
    assert isinstance(run(volume_fd, config, keyed()), Admitted)


@pytest.mark.parametrize("way", ["tmpfile", "temporary"])
def test_a_claim_the_full_volume_cannot_hold_is_a_refusal(
    tmp_path: Path,
    volume_fd: int,
    config: SandboxSettings,
    monkeypatch: pytest.MonkeyPatch,
    way: str,
) -> None:
    # The broker filled its volume after the statvfs: the claim write fails.
    real_open = fsutil.os.open

    def opened(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & os.O_TMPFILE == os.O_TMPFILE and way == "temporary":
            raise OSError(errno.EOPNOTSUPP, "no O_TMPFILE")
        return int(real_open(path, flags, *args, **kwargs))

    def full(fd: int, data: bytes) -> None:
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(fsutil.os, "open", opened)
    monkeypatch.setattr(fsutil, "_write_all", full)
    entry = keyed()
    assert run(volume_fd, config, entry) == Refused("capacity_exhausted")
    assert os.listdir(tmp_path / "alpha" / ".claims") == []  # nothing left
    monkeypatch.undo()
    assert isinstance(run(volume_fd, config, entry), Admitted)  # pending, not lost


def test_ffprobe_is_listed_only_when_enabled(tmp_path: Path, volume_fd: int) -> None:
    config = settings(ffprobe_path="/usr/bin/ffprobe", ffprobe_sha256="d" * 64)
    assert isinstance(run(volume_fd, config, keyed()), Admitted)
    assert state(tmp_path)["enabled_kinds"] == ["inspect", "parse", "merge", "ffprobe"]


def test_an_invalid_keyed_manifest_is_still_claimable(
    tmp_path: Path, volume_fd: int, config: SandboxSettings
) -> None:
    entry = keyed(kind="exec")
    assert entry.manifest is None and entry.parent is not None
    result = run(volume_fd, config, entry)
    assert isinstance(result, Admitted)
    assert (result.claim.kind, result.claim.ordinal) == (None, None)


def _racer(work: str, ids: list[str], parent: str, results: Any) -> None:
    config = settings(max_live_claims_per_broker=3, max_invocations_per_parent=8)
    fd = os.open(os.path.join(work, "alpha"), O_DIR)
    for invocation_id in ids:
        body = manifest(parent_id=parent, invocation_id=invocation_id)
        entry = decode_manifest(json.dumps(body).encode(), parent, invocation_id)
        while True:
            admitter = Admitter(config.brokers[0], config, ME, "e" * 32, lambda: NOW)
            outcome = admit(fd, admitter, Request(entry, TINY, 60))
            if not isinstance(outcome, Contended):
                break
        results.put((invocation_id, type(outcome).__name__))
    os.close(fd)


@pytest.mark.parametrize("same_parent", [False, True])
def test_racing_supervisors_hold_the_limits_exactly(
    tmp_path: Path, same_parent: bool
) -> None:
    config = settings(max_live_claims_per_broker=3, max_invocations_per_parent=8)
    volume(tmp_path, config)
    context = multiprocessing.get_context("fork")
    results = context.Queue()
    workers = [
        context.Process(
            target=_racer,
            args=(
                str(tmp_path),
                [str(uuid.uuid4()) for _ in range(4)],
                "shared" if same_parent else f"p{index}",
                results,
            ),
        )
        for index in range(6)
    ]
    for worker in workers:
        worker.start()
    outcomes = [results.get(timeout=60) for _ in range(24)]
    for worker in workers:
        worker.join(timeout=60)
    admitted = [inv for inv, kind in outcomes if kind == "Admitted"]
    assert len(admitted) == 3
    assert sorted(os.listdir(tmp_path / "alpha" / ".claims")) == sorted(admitted)
    assert all(kind in ("Admitted", "Refused") for _, kind in outcomes)


def test_a_parent_that_does_not_validate_counts_for_no_parent(
    volume_fd: int, config: SandboxSettings
) -> None:
    body = manifest()
    body["parent"]["attempt"] = 0
    entry = decode_manifest(json.dumps(body).encode(), "run-1", body["invocation_id"])
    assert isinstance(entry, Keyed)
    assert entry.parent is None and entry.manifest is None
    assert isinstance(run(volume_fd, config, entry), Admitted)
