"""
The supervisor loop: scan, admit, execute, attest, sweep (C-19, media D-25).

One invocation runs at a time. The scanner serves the configured brokers
round-robin with at most one admission per broker per turn, and examines at
most ``SANDBOX_SCAN_MAX_ENTRIES`` inbox entries per broker per turn,
continuing from where the previous turn stopped. A broker-wide refusal or
another supervisor holding the broker's lock ends that broker's turn; a
per-parent refusal only skips the entry. An entry whose ``job.json``
``ctime`` is older than the tombstone retention is never claimed.

Execution of an admitted invocation, in order:

1. a keyed manifest that breaks a rule, or whose ``parent.type`` is not
   one of its broker's, ends ``input_invalid``; ``ffprobe`` without a
   pinned binary ends ``unavailable`` — both without a tree or a child;
2. the private tree is created and the inputs copied and hashed;
3. the tree is handed to a fresh attempt uid and the child runs
   (:func:`~launch.run_child`) until kill-by-uid convergence;
4. the tree is taken back and ``/proc/sysvipc`` audited; a killed child
   ends ``killed`` and its outputs are discarded unread, otherwise they are
   validated and published;
5. the signed status is written, the private tree deleted.

A failure to converge or an IPC finding is ``containment_failed``: the
status is written and the supervisor exits (as PID 1 its exit tears down
the sandbox's PID namespace).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Final

from doctools_m8.sandbox import _child
from doctools_m8.sandbox.admission import (
    Admitted,
    Contended,
    Refused,
    admit,
    ceiling_reservation,
    reservation_for,
)
from doctools_m8.sandbox.custody import (
    CustodyError,
    FileDigest,
    PrivateTree,
    copy_inputs,
    create_tree,
    discard_tree,
    hand_over,
    publish,
    take_back,
    validate_outputs,
)
from doctools_m8.sandbox.fsutil import list_dir, open_dir, remove_entry
from doctools_m8.sandbox.launch import (
    ChildRun,
    ChildSpec,
    LaunchError,
    Streams,
    run_child,
)
from doctools_m8.sandbox.layout import (
    ADMISSION,
    CLAIMS,
    EXEC,
    INBOX,
    OUTBOX,
    STATUS,
    Identity,
    volume_path,
)
from doctools_m8.sandbox.manifest import (
    FFPROBE_EXTENSIONS,
    ID_PATTERN,
    MANIFEST_NAME,
    UUID4,
    JobManifest,
    Keyed,
    read_manifest,
)
from doctools_m8.sandbox.procs import Reaper, pids_of_uid, sysvipc_owned_by
from doctools_m8.sandbox.settings import BrokerConfig, Caps, SandboxSettings
from doctools_m8.sandbox.status import (
    Runtime,
    Signer,
    StatusRecord,
    encode_status,
    write_status,
)
from doctools_m8.sandbox.statuses import OUTPUT_NAMES, REQUIRED_OUTPUTS, Status
from doctools_m8.sandbox.sweep import VolumeFds, sweep

__all__ = ["CONTAINMENT_EXIT", "ContainmentFailed", "Supervisor"]

CONTAINMENT_EXIT: Final = 70
_UUID4: Final = re.compile(UUID4)
_IDLE_SECONDS: Final = 0.5


class ContainmentFailed(RuntimeError):
    """An attempt could not be contained; the supervisor must exit."""


def open_volume(work_root: str, broker: BrokerConfig) -> VolumeFds:
    """Open every tree of a provisioned broker volume."""
    root = os.open(
        volume_path(work_root, broker),
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
    )
    fds = [
        open_dir(root, name)
        for name in (INBOX, ADMISSION, CLAIMS, STATUS, OUTBOX, EXEC)
    ]
    return VolumeFds(root, *fds)


@dataclass
class _Invocation:
    broker: BrokerConfig
    volume: VolumeFds
    keyed: Keyed
    claim_token: str
    claimed_at: int
    lease_until: int


def _child_argv(
    manifest: JobManifest, caps: Caps, settings: SandboxSettings
) -> list[str]:
    if manifest.kind == "ffprobe":
        if settings.ffprobe_path is None:  # the caller ended it ``unavailable``
            raise LaunchError("ffprobe has no pinned binary")
        name = manifest.inputs[0]
        demuxer = FFPROBE_EXTENSIONS[name.removeprefix("in.")]
        return [
            settings.ffprobe_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            demuxer,
            "-f",
            demuxer,
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-o",
            "ffprobe.json",
            f"file:../in/{name}",
        ]
    spec = _child.Spec(
        kind=manifest.kind,
        inputs=manifest.inputs,
        caps=caps,
        parent=manifest.parent,
        envelope=manifest.envelope,
        produced_at=manifest.produced_at,
    )
    return [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "doctools_m8.sandbox._child",
        spec.model_dump_json(),
    ]


def _classify(run: ChildRun) -> Status:
    if run.killed is not None:
        return "killed"
    if run.returncode == _child.EXIT_OK:
        return "done"
    if run.returncode == _child.EXIT_INPUT_INVALID:
        return "input_invalid"
    return "failed"


class Supervisor:
    """The sandbox supervisor's state: volumes, signer, attempt uids, reaper."""

    def __init__(
        self,
        settings: SandboxSettings,
        *,
        signer: Signer,
        runtime: Runtime,
        me: Identity,
        install_filter: Callable[[], None],
        work_root: str = "/work",
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        launch: Callable[[ChildSpec, Reaper], ChildRun] = run_child,
        audit: Callable[[int], list[str]] = sysvipc_owned_by,
        uid_busy: Callable[[int], bool] = lambda uid: bool(pids_of_uid(uid)),
        drop_groups: bool = True,
        log: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self.settings = settings
        self.signer = signer
        self.runtime = runtime
        self.me = me
        self.install_filter = install_filter
        self.work_root = work_root
        self.clock = clock
        self.monotonic = monotonic
        self.launch = launch
        self.audit = audit
        self.uid_busy = uid_busy
        self.drop_groups = drop_groups
        self.log = log or _log
        self.replica_id = secrets.token_hex(16)
        self.reaper = Reaper()
        self.stopping = False
        self.volumes = {b.name: open_volume(work_root, b) for b in settings.brokers}
        self._cursor: dict[str, tuple[str, str] | None] = {
            b.name: None for b in settings.brokers
        }
        ids = settings.attempt_ids
        self._next_uid = ids.start + secrets.randbelow(len(ids))
        self._next_sweep = 0.0

    # -- loop ---------------------------------------------------------------

    def close(self) -> None:
        """Close every volume descriptor."""
        for volume in self.volumes.values():
            volume.close()

    def request_stop(self, *_: object) -> None:
        """SIGTERM: finish the current invocation, then return."""
        self.stopping = True

    def run_forever(self) -> int:
        """Serve until a stop is requested; ``CONTAINMENT_EXIT`` on containment failure."""
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        try:
            while not self.stopping:
                self.reaper.reap()
                self.sweep_due()
                if not self.turn():
                    time.sleep(_IDLE_SECONDS)
        except ContainmentFailed as exc:
            self.log({"event": "containment_failed", "detail": str(exc)})
            return CONTAINMENT_EXIT
        return 0

    def sweep_due(self) -> None:
        """Sweep every volume when the GC interval has passed."""
        now = self.clock()
        if now < self._next_sweep:
            return
        for name, volume in self.volumes.items():
            report = sweep(volume, self.settings, self.me, now)
            removed = {
                tree: len(names) for tree, names in report.removed.items() if names
            }
            if removed:
                self.log({"event": "swept", "broker": name, "removed": removed})
        self._next_sweep = now + self.settings.gc_interval_seconds

    def turn(self) -> bool:
        """One round-robin turn over the brokers; whether anything ran."""
        worked = False
        for broker in self.settings.brokers:
            if self.stopping:
                break
            worked |= self.serve(broker)
        return worked

    # -- scan and admission ---------------------------------------------------

    def _entries(self, broker: BrokerConfig) -> Iterator[tuple[str, str]]:
        inbox = self.volumes[broker.name].inbox
        pairs: list[tuple[str, str]] = []
        for parent in sorted(list_dir(inbox)):
            if not ID_PATTERN.fullmatch(parent):
                continue
            try:
                parent_fd = open_dir(inbox, parent)
            except OSError:
                continue
            try:
                pairs.extend(
                    (parent, name)
                    for name in sorted(list_dir(parent_fd))
                    if _UUID4.fullmatch(name)
                )
            finally:
                os.close(parent_fd)
        cursor = self._cursor[broker.name]
        start = (
            0
            if cursor is None
            else next((i for i, pair in enumerate(pairs) if pair > cursor), 0)
        )
        yield from pairs[start:] + pairs[:start]

    def _open_entry(self, broker: BrokerConfig, parent: str, name: str) -> int | None:
        volume = self.volumes[broker.name]
        try:
            os.stat(name, dir_fd=volume.claims, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            return None  # consumed: the claim is its tombstone
        try:
            parent_fd = open_dir(volume.inbox, parent)
        except OSError:
            return None
        try:
            entry_fd = open_dir(parent_fd, name)
        except OSError:
            return None
        finally:
            os.close(parent_fd)
        try:
            info = os.stat(MANIFEST_NAME, dir_fd=entry_fd, follow_symlinks=False)
        except OSError:
            os.close(entry_fd)
            return None
        if self.clock() - info.st_ctime > self.settings.tombstone_retention_seconds:
            os.close(entry_fd)
            return None
        return entry_fd

    def serve(self, broker: BrokerConfig) -> bool:
        """Examine up to the scan bound of ``broker``'s entries; admit at most one."""
        for examined, (parent, name) in enumerate(self._entries(broker)):
            if examined >= self.settings.scan_max_entries:
                break
            self._cursor[broker.name] = (parent, name)
            entry_fd = self._open_entry(broker, parent, name)
            if entry_fd is None:
                continue
            try:
                outcome = self._admit(broker, entry_fd, parent, name)
                if isinstance(outcome, Refused) and outcome.per_parent:
                    continue  # this parent is at its quota; others may still run
                if isinstance(outcome, (Contended, Refused)):
                    return False
                if isinstance(outcome, _Invocation):
                    self.execute(outcome, entry_fd)
                    return True
            finally:
                os.close(entry_fd)
        return False

    def _admit(
        self, broker: BrokerConfig, entry_fd: int, parent: str, name: str
    ) -> _Invocation | Contended | Refused | None:
        keyed = read_manifest(entry_fd, parent, name, self.settings.max_manifest_bytes)
        if not isinstance(keyed, Keyed):
            return None  # never claimed; left to the broker's deadline
        volume = self.volumes[broker.name]
        block = os.statvfs(volume.root).f_frsize
        manifest = keyed.manifest
        if manifest is None:
            reservation = ceiling_reservation(self.settings, block)
            lease = self.settings.max_lease_seconds
        else:
            caps = manifest.requested_caps.clamp(self.settings.ceilings)
            reservation = reservation_for(
                len(manifest.inputs), caps, self.settings, block
            )
            lease = manifest.lease_seconds
        outcome = admit(
            volume.root,
            broker,
            keyed,
            reservation,
            lease,
            self.settings,
            self.me,
            self.replica_id,
            self.clock,
        )
        if isinstance(outcome, (Contended, Refused)):
            if isinstance(outcome, Refused):
                self.log(
                    {
                        "event": "refused",
                        "broker": broker.name,
                        "reason": outcome.reason,
                    }
                )
            return outcome
        if not isinstance(outcome, Admitted):
            return None
        claim = outcome.claim
        return _Invocation(
            broker,
            volume,
            keyed,
            claim.claim_token,
            claim.claimed_at,
            claim.lease_until,
        )

    # -- execution ------------------------------------------------------------

    def _allocate_uid(self) -> int:
        ids = self.settings.attempt_ids
        for _ in range(len(ids)):
            uid = self._next_uid
            self._next_uid = ids.start + (uid - ids.start + 1) % len(ids)
            if not self.uid_busy(uid):
                return uid
        raise ContainmentFailed("every attempt uid still has processes")

    def execute(self, invocation: _Invocation, entry_fd: int) -> Status:
        """Run one admitted invocation to its signed status."""
        keyed = invocation.keyed
        manifest = keyed.manifest
        if manifest is None:
            return self.finish(invocation, "input_invalid")
        caps = manifest.requested_caps.clamp(self.settings.ceilings)
        if manifest.parent.type not in invocation.broker.parent_types:
            return self.finish(invocation, "input_invalid", caps=caps)
        if manifest.kind == "ffprobe" and not self.settings.ffprobe_enabled:
            return self.finish(invocation, "unavailable", caps=caps)
        inputs: tuple[FileDigest, ...] = ()
        tree: PrivateTree | None = None
        try:
            tree = create_tree(invocation.volume.exec, keyed.invocation_id, self.me)
            inputs = copy_inputs(
                entry_fd, tree, manifest.inputs, caps.max_input_bytes, self.me
            )
            return self._run(invocation, manifest, caps, tree, inputs)
        except CustodyError as exc:
            status = self.finish(invocation, exc.status, caps=caps, inputs=inputs)
            if exc.status == "containment_failed":
                raise ContainmentFailed(exc.detail) from None
            return status
        finally:
            if tree is not None:
                tree.close()
                discard_tree(invocation.volume.exec, keyed.invocation_id, self.me)

    def _run(
        self,
        invocation: _Invocation,
        manifest: JobManifest,
        caps: Caps,
        tree: PrivateTree,
        inputs: tuple[FileDigest, ...],
    ) -> Status:
        uid = self._allocate_uid()
        hand_over(tree, uid, uid)
        remaining = invocation.lease_until - self.clock()
        spec = ChildSpec(
            argv=_child_argv(manifest, caps, self.settings),
            uid=uid,
            gid=uid,
            out_fd=tree.out_fd,
            caps=caps,
            deadline=self.monotonic() + max(remaining, 0.0),
            install_filter=self.install_filter,
            watch_interval=self.settings.watch_interval_ms / 1000,
            kill_rounds=self.settings.kill_rounds,
            drop_groups=self.drop_groups,
        )
        try:
            run = self.launch(spec, self.reaper)
        except LaunchError as exc:
            take_back(tree, self.me)
            self.log({"event": "launch_failed", "detail": str(exc)})
            return self.finish(invocation, "failed", caps=caps, inputs=inputs)
        if not run.converged:
            self.finish(
                invocation,
                "containment_failed",
                caps=caps,
                inputs=inputs,
                streams=run.streams,
            )
            raise ContainmentFailed(f"uid {uid} did not converge")
        take_back(tree, self.me)
        findings = self.audit(uid)
        if findings:
            self.finish(
                invocation,
                "containment_failed",
                caps=caps,
                inputs=inputs,
                streams=run.streams,
            )
            raise ContainmentFailed(f"uid {uid} left IPC objects: {findings}")
        status = _classify(run)
        if status == "killed":
            # Why it ended is the status; what it left is discarded unread.
            return self.finish(
                invocation, status, caps=caps, inputs=inputs, streams=run.streams
            )
        validation = validate_outputs(
            tree,
            uid,
            OUTPUT_NAMES[manifest.kind],
            max_output_files=caps.max_output_files,
            max_output_bytes=caps.max_output_bytes,
            me=self.me,
        )
        names = {output.name for output in validation.outputs}
        if validation.problems or (
            status == "done" and not REQUIRED_OUTPUTS[manifest.kind] <= names
        ):
            return self.finish(
                invocation,
                "output_invalid",
                caps=caps,
                inputs=inputs,
                streams=run.streams,
            )
        if not validation.outputs:
            return self.finish(
                invocation, status, caps=caps, inputs=inputs, streams=run.streams
            )
        publish(
            invocation.volume.out,
            tree,
            validation.outputs,
            invocation.broker.gid,
            self.me,
        )
        return self.finish(
            invocation,
            status,
            outputs=validation.outputs,
            caps=caps,
            inputs=inputs,
            streams=run.streams,
        )

    def finish(
        self,
        invocation: _Invocation,
        status: Status,
        *,
        caps: Caps | None = None,
        inputs: tuple[FileDigest, ...] = (),
        outputs: tuple[FileDigest, ...] = (),
        streams: Streams | None = None,
    ) -> Status:
        """Sign and write the status; on failure withdraw any published entry."""
        keyed = invocation.keyed
        manifest = keyed.manifest
        record = StatusRecord(
            kid=self.signer.kid,
            status=status,
            claim_token=invocation.claim_token,
            invocation_id=keyed.invocation_id,
            parent=keyed.parent,
            ordinal=manifest.ordinal if manifest else None,
            kind=manifest.kind if manifest else None,
            caps=caps,
            envelope=manifest.envelope if manifest else None,
            inputs=inputs,
            outputs=outputs,
            streams=streams,
            produced_at=manifest.produced_at if manifest else None,
            claimed_at=invocation.claimed_at,
            completed_at=int(self.clock()),
            runtime=self.runtime,
        )
        data = encode_status(self.signer.sign(record))
        broker = invocation.broker
        try:
            write_status(
                invocation.volume.status, keyed.invocation_id, data, broker.gid, self.me
            )
        except OSError as exc:
            # No status can reference an outbox entry: withdraw it (§5.1).
            remove_entry(
                invocation.volume.out,
                keyed.invocation_id,
                self.me.supervisor_uid,
                self.me.supervisor_gid,
            )
            self.log({"event": "status_unwritten", "detail": str(exc)})
            return "storage_exhausted"
        self.log(
            {
                "event": "completed",
                "broker": broker.name,
                "invocation_id": keyed.invocation_id,
                "status": status,
            }
        )
        return status


def _log(event: dict[str, object]) -> None:
    """One JSON line on stdout: supervisor events only, never child bytes."""
    print(json.dumps(event, sort_keys=True), flush=True)
