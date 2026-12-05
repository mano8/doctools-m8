"""``python -m doctools_m8.sandbox``: keygen, usage, refusals and start-up order."""

from __future__ import annotations

import fcntl
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from ai_sdk_m8.signed import generate_seed, write_seed_file

from doctools_m8.sandbox import __main__ as entry
from doctools_m8.sandbox import seccomp, startup
from doctools_m8.sandbox.status import Signer
from doctools_m8.sandbox.supervisor import Supervisor
from tests.sandbox_support import BROKER_GID, BROKER_UID


def test_keygen_writes_a_new_seed_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "seed"
    assert entry.main(["m", "keygen", str(path)], {}) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["kid"] == Signer.from_file(str(path)).kid
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert entry.main(["m", "keygen", str(path)], {}) == 1  # never overwritten
    assert json.loads(capsys.readouterr().err)["event"] == "refused"


@pytest.mark.parametrize("argv", [["m", "keygen"], ["m", "serve"], ["m", "run", "x"]])
def test_anything_else_prints_the_usage(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main(argv, {}) == 2
    assert capsys.readouterr().err.startswith("usage:")


def test_a_bad_configuration_refuses(capsys: pytest.CaptureFixture[str]) -> None:
    assert entry.main(["m"], {}) == 1
    assert json.loads(capsys.readouterr().err) == {
        "event": "refused",
        "detail": "SANDBOX_BROKERS is required",
    }


@pytest.mark.parametrize("argv", [["m"], ["m", "run"]])
def test_run_starts_the_supervisor(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(entry, "start", lambda env: 70)
    assert entry.main(argv, {}) == 70


def held_now(path: Path) -> bool:
    """Whether another open file description cannot take ``path``'s lock."""
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


@pytest.fixture
def deployment(tmp_path: Path) -> dict[str, str]:
    (tmp_path / "work" / "alpha").mkdir(parents=True)
    write_seed_file(tmp_path / "seed", generate_seed())
    (tmp_path / "build.json").write_bytes(b'{"lock":"x"}')
    broker = {
        "name": "alpha",
        "uid": BROKER_UID,
        "gid": BROKER_GID,
        "parent_types": ["run"],
        "volume_bytes": 1 << 50,
        "volume_inodes": 1 << 40,
    }
    return {
        "SANDBOX_BROKERS": json.dumps([broker]),
        "WORKER_SANDBOX_ATTESTATION_KEY_FILE": str(tmp_path / "seed"),
        "SANDBOX_BUILD_MANIFEST_FILE": str(tmp_path / "build.json"),
        "SANDBOX_VOLUME_RESERVE_BYTES": "0",
        "SANDBOX_VOLUME_RESERVE_INODES": "0",
    }


@pytest.mark.parametrize("pinned", [True, False], ids=["ffprobe", "no-ffprobe"])
def test_start_asserts_everything_then_serves(
    tmp_path: Path,
    deployment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pinned: bool,
) -> None:
    calls: list[str] = []

    def record(name: str) -> Any:
        return lambda *args, **kwargs: calls.append(name)

    for name in (
        "prepare_process",
        "assert_capabilities",
        "assert_mounts",
        "assert_volumes",
        "seccomp_self_test",
        "check_ffprobe",
    ):
        monkeypatch.setattr(startup, name, record(name))
    served: list[Supervisor] = []

    held: list[bool] = []

    def run_forever(self: Supervisor) -> int:
        served.append(self)
        ranges = Path(self.work_root, "alpha", ".admission", "uids-200000-1000")
        held.append(held_now(ranges))  # the range is held while it serves
        return 0

    monkeypatch.setattr(Supervisor, "run_forever", run_forever)
    env = dict(deployment)
    if pinned:
        env["SANDBOX_FFPROBE_PATH"] = "/usr/bin/ffprobe"
        env["SANDBOX_FFPROBE_SHA256"] = "f" * 64
        env["SANDBOX_DECLARED_IMAGE_REF"] = "registry/doctools@sha256:" + "a" * 64
    work = str(tmp_path / "work")
    assert entry.start(env, work_root=work) == 0
    expected = [
        "prepare_process",
        "assert_capabilities",
        "assert_mounts",
        "assert_volumes",
    ]
    expected += ["seccomp_self_test"] + (["check_ffprobe"] if pinned else [])
    assert calls == expected
    (supervisor,) = served
    assert supervisor.work_root == work
    runtime = supervisor.runtime
    assert ("ffprobe" in runtime.parser_versions) is pinned
    assert (runtime.declared_image_ref is not None) is pinned
    assert held == [True]
    assert not held_now(Path(work, "alpha", ".admission", "uids-200000-1000"))
    started = json.loads(capsys.readouterr().out)
    assert started["event"] == "started" and started["brokers"] == ["alpha"]
    native = seccomp.native_architecture()
    assert started["seccomp"] == f"sha256:{seccomp.PROGRAM_SHA256[native]}"
    assert (
        started["kid"]
        == Signer.from_file(env["WORKER_SANDBOX_ATTESTATION_KEY_FILE"]).kid
    )
    assert sorted(os.listdir(tmp_path / "work" / "alpha")) == [
        ".admission",
        ".claims",
        ".exec",
        ".out",
        ".status",
        "inbox",
    ]


def test_a_start_that_fails_after_holding_releases_the_range(
    tmp_path: Path, deployment: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "prepare_process",
        "assert_capabilities",
        "assert_mounts",
        "assert_volumes",
        "seccomp_self_test",
    ):
        monkeypatch.setattr(startup, name, lambda *args, **kwargs: None)
    env = dict(deployment, WORKER_SANDBOX_ATTESTATION_KEY_FILE=str(tmp_path / "none"))
    work = tmp_path / "work"
    with pytest.raises(OSError):
        entry.start(env, work_root=str(work))
    assert not held_now(work / "alpha" / ".admission" / "uids-200000-1000")
