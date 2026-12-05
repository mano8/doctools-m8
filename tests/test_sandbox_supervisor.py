"""
The supervisor loop, run unprivileged against the test's own uid.

The attempt uid is the runner's own, the child converges on its process
group (:func:`tests.sandbox_support.group_launch`) and the IPC audit is
injected; the privileged suite runs the same loop with attempt uids,
kill-by-uid convergence and ``/proc/sysvipc``.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import os
import re
import shutil
import stat
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from ai_sdk_m8.signed import Domain, generate_seed, verify_object
from pydantic import BaseModel, ConfigDict

from doctools_m8.sandbox import supervisor as supervisor_module
from doctools_m8.sandbox.admission import Consumed
from doctools_m8.sandbox.argv import child_argv
from doctools_m8.sandbox.launch import ChildRun, ChildSpec, LaunchError, Streams
from doctools_m8.sandbox.procs import Reaper
from doctools_m8.sandbox.seccomp import install, load_program
from doctools_m8.sandbox.settings import SandboxSettings
from doctools_m8.sandbox.status import Runtime, Signer
from doctools_m8.sandbox.supervisor import (
    CONTAINMENT_EXIT,
    ContainmentFailed,
    Hooks,
    Supervisor,
)
from tests.sandbox_support import (
    ME,
    SMALL_CAPS,
    group_launch,
    manifest,
    settings,
    submit,
    volume,
)

INSTALL = install(load_program())
SIGNER = Signer(generate_seed())
RUNTIME = Runtime(
    doctools_version="0.1.0",
    parser_versions={"pypdfium2": "5.15.2"},
    declared_image_ref=None,
    build_manifest_sha256="b" * 64,
)
STREAMS = Streams(stdout_bytes=0, stderr_bytes=0, truncated=False)
Launch = Callable[[ChildSpec, Reaper], ChildRun]


class Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


def own_gid(launch: Launch) -> Launch:
    """The attempt gid is the uid; unprivileged, the child keeps the runner's gid."""

    def run(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        return launch(dataclasses.replace(spec, gid=os.getgid()), reaper)

    return run


class Harness:
    def __init__(
        self,
        work: Path,
        config: SandboxSettings,
        monkeypatch: pytest.MonkeyPatch,
        *,
        launch: Launch = group_launch,
        audit: Callable[[int], list[str]] = lambda uid: [],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.work = work
        self.config = config
        self.events: list[dict[str, object]] = []
        volume(work, config)
        real_hand_over = supervisor_module.hand_over
        monkeypatch.setattr(
            supervisor_module,
            "hand_over",
            lambda tree, uid, gid: real_hand_over(tree, uid, os.getgid()),
        )
        self.sup = Supervisor(
            config,
            signer=SIGNER,
            runtime=RUNTIME,
            me=ME,
            install_filter=INSTALL,
            work_root=str(work),
            hooks=Hooks(
                clock=clock,
                launch=own_gid(launch),
                audit=audit,
                uid_busy=lambda uid: False,
                drop_groups=False,
                log=self.events.append,
            ),
        )
        monkeypatch.setattr(self.sup, "_allocate_uid", os.getuid)

    def submit(
        self, files: dict[str, bytes], *, broker_name: str = "alpha", **fields: Any
    ) -> str:
        body = manifest(**fields)
        submit(self.work, broker_name, body, files)
        return str(body["invocation_id"])

    def tree(self, name: str, broker_name: str = "alpha") -> list[str]:
        return sorted(os.listdir(self.work / broker_name / name))

    def status(self, invocation_id: str, broker_name: str = "alpha") -> dict[str, Any]:
        signed = json.loads(
            (self.work / broker_name / ".status" / invocation_id).read_bytes()
        )
        verify_object(
            signed,
            domain=Domain.SANDBOX_ATTESTATION,
            public_keys={SIGNER.kid: SIGNER.public_key},
            model=Payload,
        )
        return dict(signed["record"])


@pytest.fixture
def make(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., Harness]]:
    made: list[Harness] = []

    def factory(config: SandboxSettings | None = None, **kwargs: Any) -> Harness:
        harness = Harness(tmp_path, config or settings(), monkeypatch, **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        harness.sup.close()


def stub(
    returncode: int | None = 0,
    *,
    killed: str | None = None,
    converged: bool = True,
    write: Callable[[int], None] = lambda fd: None,
) -> Launch:
    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        write(spec.out_fd)
        return ChildRun(returncode, killed, converged, STREAMS)  # type: ignore[arg-type]

    return launch


def write_file(name: str, data: bytes = b"{}") -> Callable[[int], None]:
    def write(fd: int) -> None:
        with open(
            os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd), "wb"
        ) as handle:
            handle.write(data)

    return write


# -- one real invocation ---------------------------------------------------------


def test_a_parse_runs_to_a_signed_published_status(
    make: Callable[..., Harness],
) -> None:
    h = make()
    invocation_id = h.submit({"in.txt": b"hello\n"})
    assert h.sup.turn() is True
    record = h.status(invocation_id)
    assert record["status"] == "done" and record["kind"] == "parse"
    assert [o["name"] for o in record["outputs"]] == [
        "document.v1.json.gz",
        "result.json",
    ]
    assert (
        record["inputs"][0]["name"] == "in.txt"
        and record["inputs"][0]["size_bytes"] == 6
    )
    assert record["params"] == {"object_id": "obj-1", "ocr_enabled": True}
    assert "streams" in record and "kill_reason" not in record
    claim = json.loads((h.work / "alpha" / ".claims" / invocation_id).read_bytes())
    assert record["claim_token"] == claim["claim_token"]
    entry = h.work / "alpha" / ".out" / invocation_id
    assert stat.S_IMODE(entry.stat().st_mode) == 0o550
    assert sorted(os.listdir(entry)) == ["document.v1.json.gz", "result.json"]
    assert stat.S_IMODE((entry / "result.json").stat().st_mode) == 0o440
    assert h.tree(".exec") == []
    assert h.events[-1] == {
        "event": "completed",
        "broker": "alpha",
        "invocation_id": invocation_id,
        "status": "done",
    }
    assert h.sup.turn() is False  # its claim is the tombstone


@pytest.mark.parametrize(
    ("data", "caps", "status"),
    [
        (b"y" * 200, {"max_text_bytes": 100}, "failed"),
        (b"%PDF-1.7\n", {}, "input_invalid"),
    ],
)
def test_a_child_error_is_published_with_its_result(
    make: Callable[..., Harness], data: bytes, caps: dict[str, int], status: str
) -> None:
    h = make()
    invocation_id = h.submit({"in.txt": data}, caps=dict(SMALL_CAPS, **caps))
    assert h.sup.turn()
    record = h.status(invocation_id)
    assert record["status"] == status
    assert [o["name"] for o in record["outputs"]] == ["result.json"]
    result = json.loads(
        (h.work / "alpha" / ".out" / invocation_id / "result.json").read_bytes()
    )
    assert result["status"] == "error"


def test_ffprobe_runs_the_pinned_binary(make: Callable[..., Harness]) -> None:
    binary = os.path.realpath(shutil.which("true") or "/bin/true")
    h = make(settings(ffprobe_path=binary, ffprobe_sha256="0" * 64))
    invocation_id = h.submit({"in.mp4": b"x"}, kind="ffprobe", inputs=("in.mp4",))
    assert h.sup.turn()
    assert h.status(invocation_id)["status"] == "output_invalid"  # no ffprobe.json


def test_the_ffprobe_argv_pins_the_demuxer_and_protocol() -> None:
    config = settings(ffprobe_path="/usr/bin/ffprobe", ffprobe_sha256="0" * 64)
    from doctools_m8.sandbox.manifest import JobManifest, _tuples

    body = manifest(kind="ffprobe", inputs=("in.mp4",))
    parsed = JobManifest.model_validate(_tuples(body))
    argv = child_argv(parsed, config.ceilings, config)
    assert argv[0] == "/usr/bin/ffprobe" and argv[-1] == "file:../in/in.mp4"
    assert argv[argv.index("-protocol_whitelist") + 1] == "file"
    assert argv[argv.index("-f") + 1] == argv[argv.index("-format_whitelist") + 1]
    assert argv[argv.index("-o") + 1] == "ffprobe.json"
    with pytest.raises(LaunchError, match="pinned"):  # never reached: unavailable
        child_argv(parsed, config.ceilings, settings())


# -- ends without a child --------------------------------------------------------


def never(spec: ChildSpec, reaper: Reaper) -> ChildRun:
    raise AssertionError("no child may start")


def test_an_unkeyable_entry_is_never_claimed(make: Callable[..., Harness]) -> None:
    h = make(launch=never)
    body = manifest()
    submit(h.work, "alpha", body, {}, raw=b"not json")
    assert h.sup.turn() is False
    assert h.tree(".claims") == h.tree(".status") == []


def test_a_manifest_that_breaks_a_rule_ends_input_invalid(
    make: Callable[..., Harness],
) -> None:
    h = make(launch=never)
    invocation_id = h.submit({"in.txt": b"x"}, kind="bogus")
    assert h.sup.turn()
    record = h.status(invocation_id)
    assert record["status"] == "input_invalid"
    assert "kind" not in record and "caps" not in record
    assert record["parent"] == {"type": "run", "id": "run-1", "attempt": 1}


def test_a_parent_type_of_another_broker_ends_input_invalid(
    make: Callable[..., Harness],
) -> None:
    h = make(launch=never)
    body = manifest()
    body["parent"]["type"] = "document"
    submit(h.work, "alpha", body, {"in.txt": b"x"})
    assert h.sup.turn()
    record = h.status(str(body["invocation_id"]))
    assert record["status"] == "input_invalid" and record["caps"]


def test_ffprobe_without_a_pinned_binary_is_unavailable(
    make: Callable[..., Harness],
) -> None:
    h = make(launch=never)
    invocation_id = h.submit({"in.mp4": b"x"}, kind="ffprobe", inputs=("in.mp4",))
    assert h.sup.turn()
    assert h.status(invocation_id)["status"] == "unavailable"
    assert h.tree(".exec") == []


def test_a_missing_input_ends_input_invalid(make: Callable[..., Harness]) -> None:
    h = make(launch=never)
    invocation_id = h.submit({})
    assert h.sup.turn()
    assert h.status(invocation_id)["status"] == "input_invalid"
    assert h.tree(".exec") == []


def test_a_leftover_private_tree_is_containment_failed(
    make: Callable[..., Harness],
) -> None:
    h = make(launch=never)
    invocation_id = h.submit({"in.txt": b"x"})
    (h.work / "alpha" / ".exec" / invocation_id).mkdir()
    with pytest.raises(ContainmentFailed):
        h.sup.turn()
    assert h.status(invocation_id)["status"] == "containment_failed"


# -- how the child ended ---------------------------------------------------------


def test_a_launch_failure_ends_failed(make: Callable[..., Harness]) -> None:
    def broken(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        raise LaunchError("exec failed")

    h = make(launch=broken)
    invocation_id = h.submit({"in.txt": b"x"})
    assert h.sup.turn()
    assert h.status(invocation_id)["status"] == "failed"
    assert {"event": "launch_failed", "detail": "exec failed"} in h.events
    assert h.tree(".exec") == []


@pytest.mark.parametrize(
    ("launch", "audit"),
    [
        (stub(None, killed="lease", converged=False), lambda uid: []),
        (stub(0, write=write_file("result.json")), lambda uid: ["shm:7"]),
    ],
    ids=["not-converged", "ipc-left-behind"],
)
def test_an_uncontained_attempt_stops_the_supervisor(
    make: Callable[..., Harness], launch: Launch, audit: Callable[[int], list[str]]
) -> None:
    h = make(launch=launch, audit=audit)
    invocation_id = h.submit({"in.txt": b"x"})
    with pytest.raises(ContainmentFailed):
        h.sup.turn()
    record = h.status(invocation_id)
    assert record["status"] == "containment_failed" and record["outputs"] == []
    assert h.tree(".out") == [] and h.tree(".exec") == []


@pytest.mark.parametrize(
    ("launch", "status"),
    [
        (stub(None, killed="output_bytes", write=write_file("result.json")), "killed"),
        (
            stub(
                None,
                killed="output_files",
                write=lambda fd: os.mkdir("result.json", dir_fd=fd),
            ),
            "killed",
        ),
        (stub(1), "failed"),
        (
            stub(
                0, write=lambda fd: os.symlink("/etc/passwd", "result.json", dir_fd=fd)
            ),
            "output_invalid",
        ),
        (stub(0, write=write_file("result.json")), "output_invalid"),  # no document
        (stub(1, write=write_file("stray.txt")), "output_invalid"),
    ],
    ids=[
        "killed",
        "killed-with-invalid-output",
        "failed-without-output",
        "symlink",
        "missing-required",
        "not-allowlisted",
    ],
)
def test_nothing_is_published_unless_the_outputs_validate(
    make: Callable[..., Harness], launch: Launch, status: str
) -> None:
    h = make(launch=launch)
    invocation_id = h.submit({"in.txt": b"x"})
    assert h.sup.turn()
    record = h.status(invocation_id)
    assert record["status"] == status and record["outputs"] == []
    assert h.tree(".out") == [] and h.tree(".exec") == []


def writes(*names: str) -> Callable[[int], None]:
    def write(fd: int) -> None:
        for name in names:
            write_file(name)(fd)

    return write


PARTIAL = "document.partial.v1.json.gz"
FINAL = "document.v1.json.gz"


@pytest.mark.parametrize(
    ("ocr_enabled", "names", "status"),
    [
        (True, ("result.json", PARTIAL), "done"),
        (True, ("result.json", FINAL), "done"),
        (False, ("result.json", FINAL), "done"),
        (False, ("result.json", PARTIAL), "output_invalid"),
        (True, ("result.json", FINAL, PARTIAL), "output_invalid"),
        (True, (FINAL,), "output_invalid"),
    ],
    ids=[
        "partial-with-ocr",
        "final-with-ocr",
        "final-without-ocr",
        "partial-without-ocr",
        "both-envelopes",
        "no-result",
    ],
)
def test_a_done_parse_publishes_exactly_one_envelope(
    make: Callable[..., Harness], ocr_enabled: bool, names: tuple[str, ...], status: str
) -> None:
    h = make(launch=stub(0, write=writes(*names)))
    params = {"object_id": "obj-1", "ocr_enabled": ocr_enabled}
    invocation_id = h.submit(
        {"in.pdf": b"%PDF-1.7\n"}, inputs=("in.pdf",), params=params
    )
    assert h.sup.turn()
    record = h.status(invocation_id)
    assert record["status"] == status
    published = sorted(output["name"] for output in record["outputs"])
    assert published == (sorted(names) if status == "done" else [])


def test_a_done_merge_publishes_the_final_envelope_only(
    make: Callable[..., Harness],
) -> None:
    h = make(launch=stub(0, write=writes("result.json", FINAL)))
    files = {"in.document.partial.v1.json.gz": b"p", "in.ocr.json": b"{}"}
    invocation_id = h.submit(files, kind="merge", inputs=tuple(files))
    assert h.sup.turn()
    record = h.status(invocation_id)
    assert record["status"] == "done" and record["kind"] == "merge"
    assert record["params"]["ocr_execution"]["profile_key"] == "ocr-default"
    assert sorted(output["name"] for output in record["outputs"]) == [
        FINAL,
        "result.json",
    ]


@pytest.mark.parametrize("reason", ["lease", "output_bytes", "output_files", "cpu"])
def test_a_killed_child_s_status_says_why(
    make: Callable[..., Harness], reason: str
) -> None:
    h = make(launch=stub(None, killed=reason, write=write_file("result.json")))
    invocation_id = h.submit({"in.txt": b"x"})
    assert h.sup.turn()
    record = h.status(invocation_id)
    assert (record["status"], record["kill_reason"]) == ("killed", reason)
    assert record["outputs"] == [] and h.tree(".out") == []


def test_an_unwritable_status_withdraws_the_outbox_entry(
    make: Callable[..., Harness], monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make()
    invocation_id = h.submit({"in.txt": b"x"})

    def full(*args: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(supervisor_module, "write_status", full)
    assert h.sup.turn()
    assert h.tree(".out") == [] and h.tree(".status") == []
    assert h.events[-1]["event"] == "status_unwritten"
    assert h.tree(".claims") == [invocation_id]


# -- admission ---------------------------------------------------------------------


def test_another_supervisor_holding_the_lock_skips_the_broker(
    make: Callable[..., Harness],
) -> None:
    h = make(launch=never)
    h.submit({"in.txt": b"x"})
    with open(h.work / "alpha" / ".admission" / "lock", "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert h.sup.turn() is False
    assert h.tree(".claims") == []


def test_a_broker_wide_refusal_ends_the_turn_and_is_logged(
    make: Callable[..., Harness],
) -> None:
    h = make(settings(volume_reserve_bytes=1 << 62), launch=never)
    h.submit({"in.txt": b"x"})
    assert h.sup.turn() is False
    assert h.events == [
        {"event": "refused", "broker": "alpha", "reason": "capacity_exhausted"}
    ]


def test_a_per_parent_refusal_only_skips_its_entry(
    make: Callable[..., Harness],
) -> None:
    h = make(settings(max_invocations_per_parent=1))
    refused = h.submit({"in.txt": b"x"}, parent_id="run-1", ordinal=2)
    admitted = h.submit({"in.txt": b"x"}, parent_id="run-2")
    assert h.sup.turn() is True
    assert h.tree(".claims") == [admitted]
    assert refused not in h.tree(".status")
    assert h.events[0]["reason"] == "quota_exceeded"


def test_a_concurrently_consumed_entry_is_passed_over(
    make: Callable[..., Harness], monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make(launch=never)
    h.submit({"in.txt": b"x"})
    monkeypatch.setattr(supervisor_module, "admit", lambda *args: Consumed())
    assert h.sup.turn() is False


# -- scanning --------------------------------------------------------------------


def test_the_scan_ignores_foreign_names(make: Callable[..., Harness]) -> None:
    h = make()
    inbox = h.work / "alpha" / "inbox"
    (inbox / ".hidden" / str(uuid.uuid4())).mkdir(parents=True)
    (inbox / "run-9").write_bytes(b"a file, not a parent")
    (inbox / "run-1" / "not-a-uuid").mkdir(parents=True)
    invocation_id = h.submit({"in.txt": b"x"}, parent_id="run-2")
    assert h.sup.turn() is True
    assert h.tree(".claims") == [invocation_id]


def spy(h: Harness, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = h.sup._open_entry

    def open_entry(broker: Any, parent: str, name: str) -> int | None:
        seen.append(name)
        return real(broker, parent, name)

    monkeypatch.setattr(h.sup, "_open_entry", open_entry)
    return seen


def garbage(h: Harness, count: int) -> list[str]:
    names = sorted(str(uuid.uuid4()) for _ in range(count))
    for name in names:
        submit(
            h.work,
            "alpha",
            {"parent": {"id": "run-1"}, "invocation_id": name},
            {},
            raw=b"[]",
        )
    return names


def test_the_scan_is_bounded_and_resumes_after_its_cursor(
    make: Callable[..., Harness], monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make(settings(scan_max_entries=2), launch=never)
    names = garbage(h, 3)
    seen = spy(h, monkeypatch)
    for _ in range(3):
        assert h.sup.turn() is False
    assert seen == [names[0], names[1], names[2], names[0], names[1], names[2]]


def test_entries_that_cannot_be_claimed_are_skipped(
    make: Callable[..., Harness],
) -> None:
    h = make()
    invocation_id = h.submit({"in.txt": b"x"})
    alpha = h.config.brokers[0]
    entry = h.work / "alpha" / "inbox" / "run-1" / invocation_id
    os.unlink(entry / "job.json")
    assert h.sup._open_entry(alpha, "run-1", invocation_id) is None  # no job.json
    assert h.sup._open_entry(alpha, "run-1", "gone") is None
    assert h.sup._open_entry(alpha, "run-404", invocation_id) is None
    (h.work / "alpha" / ".claims" / invocation_id).write_bytes(b"{}")
    (entry / "job.json").write_bytes(b"{}")
    assert h.sup._open_entry(alpha, "run-1", invocation_id) is None  # consumed


def test_an_entry_older_than_the_retention_is_never_claimed(
    make: Callable[..., Harness],
) -> None:
    config = settings()
    later = time.time() + config.tombstone_retention_seconds + 1
    h = make(config, launch=never, clock=lambda: later)
    h.submit({"in.txt": b"x"})
    assert h.sup.turn() is False
    assert h.tree(".claims") == []


# -- attempt uids --------------------------------------------------------------------


def test_the_default_uid_probe_scans_proc() -> None:
    hooks = Hooks()
    assert hooks.uid_busy(os.getuid())  # this very process
    assert not hooks.uid_busy(2_000_000_000)


def test_attempt_uids_rotate_and_skip_busy_ones(tmp_path: Path) -> None:
    config = settings(uid_base=300_000, uid_count=3)
    volume(tmp_path, config)
    busy = {300_000}
    sup = Supervisor(
        config,
        signer=SIGNER,
        runtime=RUNTIME,
        me=ME,
        install_filter=INSTALL,
        work_root=str(tmp_path),
        hooks=Hooks(uid_busy=lambda uid: uid in busy),
    )
    try:
        assert sup._next_uid in config.attempt_ids
        sup._next_uid = 300_000
        assert [sup._allocate_uid() for _ in range(3)] == [300_001, 300_002, 300_001]
        busy.update(config.attempt_ids)
        with pytest.raises(ContainmentFailed, match="every attempt uid"):
            sup._allocate_uid()
    finally:
        sup.close()


# -- the loop ------------------------------------------------------------------------


def test_the_sweep_runs_once_per_interval(make: Callable[..., Harness]) -> None:
    h = make()
    (h.work / "alpha" / ".status" / "orphan").write_bytes(b"{}")
    h.sup.sweep_due()
    assert h.events == [{"event": "swept", "broker": "alpha", "removed": {"status": 1}}]
    (h.work / "alpha" / ".status" / "orphan").write_bytes(b"{}")
    h.sup.sweep_due()
    assert len(h.events) == 1 and h.tree(".status") == ["orphan"]


def test_turns_and_sweeps_hold_no_descriptor(make: Callable[..., Harness]) -> None:
    # Idle turns rescan the inbox every half second for the supervisor's life.
    h = make(launch=stub(0, write=write_file("result.json")))
    h.submit({"in.txt": b"x"}, kind="inspect")
    h.submit({"in.txt": b"x"}, kind="inspect", parent_id="run-2")
    assert h.sup.turn() and h.sup.turn()
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(50):
        assert not h.sup.turn()  # both entries are consumed: scanned, skipped
        h.sup._next_sweep = 0.0
        h.sup.sweep_due()
    assert len(os.listdir("/proc/self/fd")) == before


def test_a_stop_request_ends_the_turn(make: Callable[..., Harness]) -> None:
    h = make(launch=never)
    h.submit({"in.txt": b"x"})
    h.sup.request_stop()
    assert h.sup.turn() is False and h.tree(".claims") == []


def test_run_forever_serves_until_stopped(
    make: Callable[..., Harness], monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make()
    handlers: dict[int, Any] = {}
    monkeypatch.setattr(
        supervisor_module.signal,
        "signal",
        lambda sig, fn: handlers.__setitem__(sig, fn),
    )
    monkeypatch.setattr(supervisor_module.time, "sleep", lambda seconds: None)
    turns: list[bool] = []

    def turn() -> bool:
        turns.append(True)
        if len(turns) == 2:
            handlers[supervisor_module.signal.SIGTERM]()
        return len(turns) == 1

    monkeypatch.setattr(h.sup, "turn", turn)
    assert h.sup.run_forever() == 0
    assert len(turns) == 2
    assert set(handlers) == {
        supervisor_module.signal.SIGTERM,
        supervisor_module.signal.SIGINT,
    }


def test_run_forever_exits_on_containment_failure(
    make: Callable[..., Harness], monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make()
    monkeypatch.setattr(supervisor_module.signal, "signal", lambda sig, fn: None)

    def turn() -> bool:
        raise ContainmentFailed("uid 200001 did not converge")

    monkeypatch.setattr(h.sup, "turn", turn)
    assert h.sup.run_forever() == CONTAINMENT_EXIT
    assert h.events[-1] == {
        "event": "containment_failed",
        "detail": "uid 200001 did not converge",
    }


def test_events_are_json_lines_on_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = settings()
    volume(tmp_path, config)
    sup = Supervisor(
        config,
        signer=SIGNER,
        runtime=RUNTIME,
        me=ME,
        install_filter=INSTALL,
        work_root=str(tmp_path),
    )
    try:
        sup.log({"event": "x", "a": 1})
    finally:
        sup.close()
    assert capsys.readouterr().out == '{"a": 1, "event": "x"}\n'


# -- untrusted requests ----------------------------------------------------------------


def test_caps_and_lease_above_the_ceilings_run_and_attest_clamped(
    make: Callable[..., Harness],
) -> None:
    specs: list[ChildSpec] = []

    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        specs.append(spec)
        return stub(0, write=write_file("result.json"))(spec, reaper)

    config = settings(max_lease_seconds=30)
    h = make(config, launch=launch)
    greedy = {name: value * 1000 for name, value in SMALL_CAPS.items()}
    invocation_id = h.submit(
        {"in.txt": b"x"}, kind="inspect", caps=greedy, lease_seconds=10**6
    )
    assert h.sup.turn()
    ceilings = config.ceilings.model_dump()
    assert specs[0].caps.model_dump() == ceilings
    assert specs[0].deadline - time.monotonic() <= 30
    record = h.status(invocation_id)
    assert record["status"] == "done" and record["caps"] == ceilings
    claim = json.loads((h.work / "alpha" / ".claims" / invocation_id).read_bytes())
    assert claim["lease_until"] - claim["claimed_at"] == 30


def test_the_wheel_names_no_deployment() -> None:
    """Brokers are configuration: no broker name, parent type or global root."""
    package = Path(supervisor_module.__file__).parents[1]
    pattern = re.compile(
        r"document_run|core_job|[\"'](documents|core)[\"']"
        r"|/work/\.(claims|status|out|exec|admission)"
    )
    sources = sorted(package.rglob("*.py"))
    assert sources
    for source in sources:
        assert not pattern.search(source.read_text(encoding="utf-8")), source
