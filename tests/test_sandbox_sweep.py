"""The sweep: lease + grace, outbox TTL, tombstone retention, temporaries."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from doctools_m8._jcs import canonicalize
from doctools_m8.sandbox.admission import ClaimRecord, Reservation
from doctools_m8.sandbox.fsutil import publish_record
from doctools_m8.sandbox.settings import SandboxSettings
from doctools_m8.sandbox.statuses import LEASE_GRACE_SECONDS
from doctools_m8.sandbox.supervisor import open_volume
from doctools_m8.sandbox.sweep import VolumeFds, sweep
from tests.sandbox_support import ME, broker, settings, volume

T0 = int(time.time())
LEASE = 100


@pytest.fixture
def config() -> SandboxSettings:
    return settings(
        broker(),
        outbox_ttl_seconds=1000,
        tombstone_retention_seconds=10_000,
        max_lease_seconds=LEASE,
    )


@pytest.fixture
def fds(tmp_path: Path, config: SandboxSettings) -> Iterator[VolumeFds]:
    volume(tmp_path, config)
    opened = open_volume(str(tmp_path), config.brokers[0])
    yield opened
    opened.close()


def claim(fds: VolumeFds, name: str, claimed_at: int = T0) -> None:
    record = ClaimRecord(
        replica_id="a" * 32,
        claim_token="b" * 32,
        broker="alpha",
        parent=None,
        invocation_id=name,
        ordinal=None,
        kind=None,
        lease_until=claimed_at + LEASE,
        claimed_at=claimed_at,
        reservation=Reservation(bytes=1, inodes=1),
    )
    publish_record(
        fds.claims,
        name,
        canonicalize(record.model_dump(mode="json")),
        ME.supervisor_uid,
        ME.supervisor_gid,
        0o440,
    )


def entries(root: Path, name: str) -> None:
    (root / ".exec" / name / "out").mkdir(parents=True)
    os.chmod(root / ".exec" / name, 0o710)  # the shape while a child runs
    (root / ".status" / name).write_bytes(b"{}")
    (root / ".out" / name).mkdir()
    (root / ".out" / name / "result.json").write_bytes(b"{}")
    os.chmod(root / ".out" / name, 0o550)


def names(root: Path, tree: str) -> list[str]:
    return sorted(os.listdir(root / tree))


def test_nothing_goes_before_lease_plus_grace(
    tmp_path: Path, fds: VolumeFds, config: SandboxSettings
) -> None:
    root = tmp_path / "alpha"
    claim(fds, "live")
    entries(root, "live")
    report = sweep(fds, config, ME, T0 + LEASE + LEASE_GRACE_SECONDS - 1)
    assert not any(report.removed.values())
    assert (
        names(root, ".exec")
        == names(root, ".status")
        == names(root, ".out")
        == ["live"]
    )


def test_exec_and_status_go_then_the_outbox_after_its_ttl(
    tmp_path: Path, fds: VolumeFds, config: SandboxSettings
) -> None:
    root = tmp_path / "alpha"
    claim(fds, "done")
    entries(root, "done")
    ctime = (root / ".out" / "done").stat().st_ctime
    report = sweep(fds, config, ME, T0 + LEASE + LEASE_GRACE_SECONDS)
    assert report.removed["exec"] == ["done"] and report.removed["status"] == ["done"]
    assert names(root, ".out") == ["done"]  # the TTL runs from its publication
    report = sweep(fds, config, ME, ctime + config.outbox_ttl_seconds)
    assert report.removed["out"] == ["done"]
    assert names(root, ".claims") == ["done"]  # retention not reached yet


def test_a_tombstone_goes_after_retention_once_its_entries_are_gone(
    tmp_path: Path, fds: VolumeFds, config: SandboxSettings
) -> None:
    root = tmp_path / "alpha"
    claim(fds, "old")
    (root / ".status" / "old").write_bytes(b"{}")
    report = sweep(fds, config, ME, T0 + config.tombstone_retention_seconds)
    assert report.removed["status"] == ["old"] and report.removed["claims"] == ["old"]
    assert names(root, ".claims") == []


def test_a_tombstone_waits_for_its_outbox(
    tmp_path: Path, fds: VolumeFds, config: SandboxSettings
) -> None:
    root = tmp_path / "alpha"
    claim(fds, "held", claimed_at=T0 - config.tombstone_retention_seconds)
    (root / ".out" / "held").mkdir()  # published just now: its TTL runs
    report = sweep(fds, config, ME, T0)
    assert report.removed["claims"] == [] and names(root, ".claims") == ["held"]


def test_retention_does_not_wait_for_the_inbox(
    tmp_path: Path, fds: VolumeFds, config: SandboxSettings
) -> None:
    root = tmp_path / "alpha"
    claim(fds, "kept-inbox")
    (root / "inbox" / "run-1" / "kept-inbox").mkdir(parents=True)
    report = sweep(fds, config, ME, T0 + config.tombstone_retention_seconds)
    assert report.removed["claims"] == ["kept-inbox"]
    assert (root / "inbox" / "run-1" / "kept-inbox").is_dir()


def test_entries_without_a_claim_are_orphans(
    tmp_path: Path, fds: VolumeFds, config: SandboxSettings
) -> None:
    root = tmp_path / "alpha"
    (root / ".exec" / "orphan").mkdir()
    (root / ".status" / "orphan").write_bytes(b"{}")
    report = sweep(fds, config, ME, T0)
    assert report.removed["exec"] == ["orphan"] and report.removed["status"] == [
        "orphan"
    ]


def test_an_unreadable_claim_is_retained_from_its_ctime(
    tmp_path: Path, fds: VolumeFds, config: SandboxSettings
) -> None:
    root = tmp_path / "alpha"
    (root / ".claims" / "garbage").write_bytes(b"not json")
    ctime = (root / ".claims" / "garbage").stat().st_ctime
    assert sweep(fds, config, ME, ctime).removed["claims"] == []
    removed = sweep(fds, config, ME, ctime + config.tombstone_retention_seconds)
    assert removed.removed["claims"] == ["garbage"]


def test_old_temporaries_are_discarded(
    tmp_path: Path, fds: VolumeFds, config: SandboxSettings
) -> None:
    root = tmp_path / "alpha"
    trees = (".claims", ".status", ".out", ".exec", ".admission")
    for tree in trees:
        (root / tree / ".tmp-1").write_bytes(b"")
    now = max((root / tree / ".tmp-1").stat().st_ctime for tree in trees)
    assert sweep(fds, config, ME, now).removed["temporaries"] == []
    report = sweep(fds, config, ME, now + LEASE_GRACE_SECONDS)
    assert sorted(report.removed["temporaries"]) == [
        "admission/.tmp-1",
        "claims/.tmp-1",
        "exec/.tmp-1",
        "out/.tmp-1",
        "status/.tmp-1",
    ]
    assert (root / ".admission" / "lock").exists()


def test_a_vanished_temporary_is_skipped(
    tmp_path: Path,
    fds: VolumeFds,
    config: SandboxSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from doctools_m8.sandbox import sweep as sweep_module

    (tmp_path / "alpha" / ".exec" / ".tmp-2").write_bytes(b"")
    real = os.stat

    def stat(name: object, *args: object, **kwargs: object) -> os.stat_result:
        if name == ".tmp-2":
            raise FileNotFoundError(name)
        return real(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sweep_module.os, "stat", stat)
    assert sweep(fds, config, ME, T0 + 10**9).removed["temporaries"] == []


def test_a_claim_record_names_its_lease(fds: VolumeFds) -> None:
    claim(fds, "x")
    body = json.loads(os.read(os.open("x", os.O_RDONLY, dir_fd=fds.claims), 4096))
    assert body["lease_until"] == T0 + LEASE
