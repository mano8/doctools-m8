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
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Final, NoReturn

from doctools_m8.sandbox import _child
from doctools_m8.sandbox.admission import (
    Admitted,
    Admitter,
    Contended,
    Refused,
    Request,
    admit,
    ceiling_reservation,
    reservation_for,
)
from doctools_m8.sandbox.argv import child_argv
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
    KillReason,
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
    ID_PATTERN,
    MANIFEST_NAME,
    UUID4,
    JobManifest,
    Keyed,
    ParseParams,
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
from doctools_m8.sandbox.statuses import DONE_OUTPUTS, OUTPUT_NAMES, Status
from doctools_m8.sandbox.sweep import VolumeFds, sweep

__all__ = ["CONTAINMENT_EXIT", "ContainmentFailed", "Hooks", "Supervisor"]

CONTAINMENT_EXIT: Final = 70
_UUID4: Final = re.compile(UUID4)
_IDLE_SECONDS: Final = 0.5


class ContainmentFailed(RuntimeError):
    """An attempt could not be contained; the supervisor must exit."""


def _log(event: dict[str, object]) -> None:
    """One JSON line on stdout: supervisor events only, never child bytes."""
    print(json.dumps(event, sort_keys=True), flush=True)


def _uid_busy(uid: int) -> bool:
    return bool(pids_of_uid(uid))


@dataclass(frozen=True)
class Hooks:
    """The supervisor's seams onto the system; tests replace them."""

    clock: Callable[[], float] = time.time
    monotonic: Callable[[], float] = time.monotonic
    launch: Callable[[ChildSpec, Reaper], ChildRun] = run_child
    audit: Callable[[int], list[str]] = sysvipc_owned_by
    uid_busy: Callable[[int], bool] = _uid_busy
    drop_groups: bool = True
    log: Callable[[dict[str, object]], None] = _log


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


@dataclass
class _Facts:
    """What an invocation's status attests besides the invocation itself."""

    caps: Caps | None = None
    inputs: tuple[FileDigest, ...] = ()
    outputs: tuple[FileDigest, ...] = ()
    streams: Streams | None = None
    kill_reason: KillReason | None = None


def _done_outputs(manifest: JobManifest) -> tuple[frozenset[str], ...]:
    """
    The exact output sets a ``done`` invocation of ``manifest`` may publish.

    ``parse`` publishes the partial envelope only when its ``params`` enable
    OCR (amendment A2 as revised); without them it is a final envelope or
    nothing.
    """
    sets = DONE_OUTPUTS[manifest.kind]
    params = manifest.params
    if manifest.kind == "parse" and not (
        isinstance(params, ParseParams) and params.ocr_enabled
    ):
        return tuple(names for names in sets if _child.PARTIAL_FILENAME not in names)
    return sets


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
        hooks: Hooks | None = None,
    ) -> None:
        hooks = hooks or Hooks()
        self.settings = settings
        self.signer = signer
        self.runtime = runtime
        self.me = me
        self.install_filter = install_filter
        self.work_root = work_root
        self.clock = hooks.clock
        self.monotonic = hooks.monotonic
        self.launch = hooks.launch
        self.audit = hooks.audit
        self.uid_busy = hooks.uid_busy
        self.drop_groups = hooks.drop_groups
        self.log = hooks.log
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
        admitter = Admitter(broker, self.settings, self.me, self.replica_id, self.clock)
        outcome = admit(volume.root, admitter, Request(keyed, reservation, lease))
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
        facts = _Facts(caps=caps)
        if manifest.parent.type not in invocation.broker.parent_types:
            return self.finish(invocation, "input_invalid", facts)
        if manifest.kind == "ffprobe" and not self.settings.ffprobe_enabled:
            return self.finish(invocation, "unavailable", facts)
        tree: PrivateTree | None = None
        try:
            tree = create_tree(invocation.volume.exec, keyed.invocation_id, self.me)
            facts.inputs = copy_inputs(
                entry_fd, tree, manifest.inputs, caps.max_input_bytes, self.me
            )
            return self._run(invocation, manifest, caps, tree, facts)
        except CustodyError as exc:
            status = self.finish(invocation, exc.status, facts)
            if exc.status == "containment_failed":
                raise ContainmentFailed(exc.detail) from None
            return status
        finally:
            if tree is not None:
                tree.close()
                discard_tree(invocation.volume.exec, keyed.invocation_id, self.me)

    def _spec(
        self,
        invocation: _Invocation,
        manifest: JobManifest,
        caps: Caps,
        tree: PrivateTree,
        uid: int,
    ) -> ChildSpec:
        remaining = invocation.lease_until - self.clock()
        return ChildSpec(
            argv=child_argv(manifest, caps, self.settings),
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

    def _run(
        self,
        invocation: _Invocation,
        manifest: JobManifest,
        caps: Caps,
        tree: PrivateTree,
        facts: _Facts,
    ) -> Status:
        uid = self._allocate_uid()
        hand_over(tree, uid, uid)
        try:
            run = self.launch(
                self._spec(invocation, manifest, caps, tree, uid), self.reaper
            )
        except LaunchError as exc:
            take_back(tree, self.me)
            self.log({"event": "launch_failed", "detail": str(exc)})
            return self.finish(invocation, "failed", facts)
        facts.streams = run.streams
        if not run.converged:
            self._uncontained(invocation, facts, f"uid {uid} did not converge")
        take_back(tree, self.me)
        findings = self.audit(uid)
        if findings:
            self._uncontained(
                invocation, facts, f"uid {uid} left IPC objects: {findings}"
            )
        status = _classify(run)
        if status == "killed":
            # Why it ended is the status; what it left is discarded unread.
            facts.kill_reason = run.killed
            return self.finish(invocation, status, facts)
        return self._publish(invocation, manifest, caps, tree, uid, status, facts)

    def _uncontained(
        self, invocation: _Invocation, facts: _Facts, detail: str
    ) -> NoReturn:
        self.finish(invocation, "containment_failed", facts)
        raise ContainmentFailed(detail)

    def _publish(
        self,
        invocation: _Invocation,
        manifest: JobManifest,
        caps: Caps,
        tree: PrivateTree,
        uid: int,
        status: Status,
        facts: _Facts,
    ) -> Status:
        validation = validate_outputs(
            tree,
            uid,
            OUTPUT_NAMES[manifest.kind],
            max_output_files=caps.max_output_files,
            max_output_bytes=caps.max_output_bytes,
            me=self.me,
        )
        names = frozenset(output.name for output in validation.outputs)
        shapes = _done_outputs(manifest)
        if validation.problems or (status == "done" and names not in shapes):
            return self.finish(invocation, "output_invalid", facts)
        if validation.outputs:
            publish(
                invocation.volume.out,
                tree,
                validation.outputs,
                invocation.broker.gid,
                self.me,
            )
            facts.outputs = validation.outputs
        return self.finish(invocation, status, facts)

    def _record(
        self, invocation: _Invocation, status: Status, facts: _Facts
    ) -> StatusRecord:
        keyed = invocation.keyed
        manifest = keyed.manifest
        return StatusRecord(
            kid=self.signer.kid,
            status=status,
            claim_token=invocation.claim_token,
            invocation_id=keyed.invocation_id,
            parent=keyed.parent,
            ordinal=manifest.ordinal if manifest else None,
            kind=manifest.kind if manifest else None,
            caps=facts.caps,
            params=manifest.params if manifest else None,
            kill_reason=facts.kill_reason,
            inputs=facts.inputs,
            outputs=facts.outputs,
            streams=facts.streams,
            produced_at=manifest.produced_at if manifest else None,
            claimed_at=invocation.claimed_at,
            completed_at=int(self.clock()),
            runtime=self.runtime,
        )

    def finish(
        self, invocation: _Invocation, status: Status, facts: _Facts | None = None
    ) -> Status:
        """Sign and write the status; on failure withdraw any published entry."""
        record = self._record(invocation, status, facts or _Facts())
        data = encode_status(self.signer.sign(record))
        invocation_id = invocation.keyed.invocation_id
        broker = invocation.broker
        try:
            write_status(
                invocation.volume.status, invocation_id, data, broker.gid, self.me
            )
        except OSError as exc:
            # No status can reference an outbox entry: withdraw it (§5.1).
            me = self.me
            out = invocation.volume.out
            remove_entry(out, invocation_id, me.supervisor_uid, me.supervisor_gid)
            self.log({"event": "status_unwritten", "detail": str(exc)})
            return "storage_exhausted"
        self.log(
            {
                "event": "completed",
                "broker": broker.name,
                "invocation_id": invocation_id,
                "status": status,
            }
        )
        return status
