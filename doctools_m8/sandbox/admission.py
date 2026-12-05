"""
Serialized admission and capacity reservation (§5.1, amendment A1).

An invocation of broker ``b`` is admitted only while holding
``flock(LOCK_EX | LOCK_NB)`` on ``/work/<b>/.admission/lock``; contention
skips that broker for this turn. Under the lock, in this order:

1. read every claim record in ``.claims/`` and ``statvfs`` the volume;
2. check the live-claim quota (claims in flight: lease running, no status
   yet) and the tombstone quota;
3. check the per-parent limit and the ordinal cap;
4. check capacity against every outstanding reservation and the reserve;
5. publish the complete claim atomically (``EEXIST``: consumed);
6. update the advisory ``.admission/state.json``; release the lock.

A refusal at steps 2–4 creates no claim, no tombstone and no status; so
does a claim that cannot be written at step 5 (``ENOSPC``, ``EDQUOT``,
``EIO``: the volume filled since step 1), refused ``capacity_exhausted``. The
claim is immutable and root-owned: its ``lease_until`` and ``reservation``
survive any supervisor crash, so the quotas and the capacity rule hold
exactly across any number of supervisors sharing the volume.
"""

from __future__ import annotations

import fcntl
import os
import secrets
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from doctools_m8._jcs import canonicalize
from doctools_m8._jsonstream import DecoderLimits, JsonStreamDecoder, JsonStreamError
from doctools_m8.sandbox.fsutil import (
    TEMP_PREFIX,
    FsError,
    StorageError,
    list_dir,
    open_dir,
    publish_record,
    read_capped,
    replace_record,
)
from doctools_m8.sandbox.layout import (
    ADMISSION,
    CLAIMS,
    EXEC,
    LOCK,
    OUTBOX,
    RECORD_MODE,
    STATE,
    STATUS,
    Identity,
)
from doctools_m8.sandbox.manifest import Keyed, ParentRef
from doctools_m8.sandbox.settings import BrokerConfig, Caps, SandboxSettings
from doctools_m8.sandbox.statuses import LEASE_GRACE_SECONDS, MERGE_INPUTS

__all__ = [
    "MAX_CLAIM_BYTES",
    "RECORD_BYTES",
    "Admitted",
    "Admitter",
    "ClaimRecord",
    "ClaimView",
    "Consumed",
    "Contended",
    "Refused",
    "Request",
    "Reservation",
    "admit",
    "read_claims",
    "reservation_for",
]

MAX_CLAIM_BYTES: Final = 4096
RECORD_BYTES: Final = 3 * 32 * 1024
"""Claim, status and status temporary, each at most one 32 KiB record."""
_CLAIM_LIMITS: Final = DecoderLimits(
    max_depth=3,
    max_string_bytes=256,
    max_number_length=20,
    max_object_members=16,
    max_array_items=0,
    max_total_keys=32,
    max_text_bytes=2048,
)

Refusal = Literal["quota_exceeded", "capacity_exhausted"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Reservation(_Model):
    """An invocation's worst-case bytes and inodes on its broker's volume."""

    bytes: Annotated[int, Field(ge=0)]
    inodes: Annotated[int, Field(ge=0)]


class ClaimRecord(_Model):
    """The claim: written once, root-owned, the invocation's tombstone."""

    v: Literal[1] = 1
    replica_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
    claim_token: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
    broker: str
    parent: ParentRef | None
    invocation_id: str
    ordinal: int | None
    kind: str | None
    lease_until: int
    claimed_at: int
    reservation: Reservation


@dataclass(frozen=True)
class ClaimView:
    """What admission and the sweep know of one ``.claims`` entry."""

    invocation_id: str
    record: ClaimRecord | None
    """``None``: unparseable; it counts as live with the ceiling reservation."""
    ctime: int

    def lease_until(self, settings: SandboxSettings) -> int:
        """The lease end; an unreadable claim is live until its retention."""
        if self.record is None:
            return self.ctime + settings.tombstone_retention_seconds
        return self.record.lease_until

    def parent_key(self) -> tuple[str, str, int] | None:
        """The ``(type, id, attempt)`` this claim counts against."""
        if self.record is None or self.record.parent is None:
            return None
        parent = self.record.parent
        return parent.type, parent.id, parent.attempt


@dataclass(frozen=True)
class Admitted:
    """The claim is published; the child may start."""

    claim: ClaimRecord


@dataclass(frozen=True)
class Refused:
    """No claim: the entry stays pending and is re-evaluated on a later turn."""

    reason: Refusal
    per_parent: bool = False
    """The refusal concerns this parent only; other parents may still be admitted."""


@dataclass(frozen=True)
class Contended:
    """Another supervisor holds this broker's lock; skip the broker this turn."""


@dataclass(frozen=True)
class Consumed:
    """A claim already exists for this invocation (``EEXIST``)."""


def reservation_for(
    n_inputs: int, caps: Caps, settings: SandboxSettings, block_size: int
) -> Reservation:
    """
    §5.1's reservation, from the clamped caps of one invocation.

    Every inode it counts is also given one block, on top of the bytes: a
    file rounds up to a whole block, and on ext4 or xfs each directory it
    creates (``.exec/<id>``, ``in/``, ``out/``, ``.out/<id>``) takes one.
    """
    inodes = (
        (n_inputs + 2)  # its inbox entries: inputs, job.json, the directory
        + 3  # the .exec tree: invocation directory, in/, out/
        + n_inputs  # private copies
        + caps.max_output_files
        + settings.output_overshoot_inodes
        + 1  # the outbox directory
        + caps.max_output_files  # outbox copies
        + 3  # claim, status, status temporary
    )
    data = (
        2 * n_inputs * caps.max_input_bytes
        + 2 * caps.max_output_bytes
        + settings.output_overshoot_bytes
        + RECORD_BYTES
        + inodes * block_size
    )
    return Reservation(bytes=data, inodes=inodes)


def ceiling_reservation(settings: SandboxSettings, block_size: int) -> Reservation:
    """The largest reservation any invocation can have."""
    return reservation_for(len(MERGE_INPUTS), settings.ceilings, settings, block_size)


def _decode_claim(data: bytes) -> ClaimRecord | None:
    try:
        decoder = JsonStreamDecoder(_CLAIM_LIMITS)
        (value,) = decoder.feed(data) + decoder.close()
        return ClaimRecord.model_validate(value)
    except (JsonStreamError, ValidationError):
        return None


def read_claims(claims_fd: int) -> list[ClaimView]:
    """Every claim in ``.claims/`` (temporaries excluded), parsed or not."""
    views = []
    for name in list_dir(claims_fd):
        if name.startswith(TEMP_PREFIX):
            continue
        try:
            ctime = int(os.stat(name, dir_fd=claims_fd, follow_symlinks=False).st_ctime)
            data = read_capped(claims_fd, name, MAX_CLAIM_BYTES)
        except FileNotFoundError:
            continue  # removed by a concurrent sweep
        except (FsError, OSError):
            views.append(ClaimView(name, None, 0))
            continue
        record = _decode_claim(data)
        if record is not None and record.invocation_id != name:
            record = None
        views.append(ClaimView(name, record, ctime))
    return views


def _exists(volume_fd: int, tree: str, name: str) -> bool:
    try:
        os.stat(f"{tree}/{name}", dir_fd=volume_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def outstanding(
    volume_fd: int, view: ClaimView, settings: SandboxSettings, now: int
) -> bool:
    """A reservation is held until lease + grace and while any entry exists."""
    if now < view.lease_until(settings) + LEASE_GRACE_SECONDS:
        return True
    return any(
        _exists(volume_fd, tree, view.invocation_id) for tree in (EXEC, OUTBOX, STATUS)
    )


def _in_flight(
    volume_fd: int, view: ClaimView, settings: SandboxSettings, now: int
) -> bool:
    """
    A live claim: its lease is running and no status has ended it.

    A finished invocation stays bounded by the tombstone quota and by its
    reservation until its storage is reclaimed; only work in flight counts
    against ``SANDBOX_MAX_LIVE_CLAIMS_PER_BROKER``.
    """
    if now >= view.lease_until(settings):
        return False
    return not _exists(volume_fd, STATUS, view.invocation_id)


@dataclass(frozen=True)
class _State:
    live: int
    tombstones: int
    available_bytes: int
    available_inodes: int
    outstanding: Reservation


def _measure(
    volume_fd: int,
    views: Iterable[ClaimView],
    settings: SandboxSettings,
    now: int,
    ceiling: Reservation,
) -> _State:
    views = list(views)
    vfs = os.statvfs(volume_fd)
    held_bytes = held_inodes = live = 0
    for view in views:
        if _in_flight(volume_fd, view, settings, now):
            live += 1
        if outstanding(volume_fd, view, settings, now):
            reservation = view.record.reservation if view.record else ceiling
            held_bytes += reservation.bytes
            held_inodes += reservation.inodes
    return _State(
        live=live,
        tombstones=len(views),
        available_bytes=vfs.f_bavail * vfs.f_frsize,
        available_inodes=vfs.f_favail,
        outstanding=Reservation(bytes=held_bytes, inodes=held_inodes),
    )


def _parent_refusal(
    views: list[ClaimView], keyed: Keyed, settings: SandboxSettings
) -> Refused | None:
    if keyed.parent is None:
        return None
    key = (keyed.parent.type, keyed.parent.id, keyed.parent.attempt)
    same = sum(1 for view in views if view.parent_key() == key)
    ordinal = keyed.manifest.ordinal if keyed.manifest else 0
    limit = settings.max_invocations_per_parent
    if same + 1 > limit or ordinal > limit:
        return Refused("quota_exceeded", per_parent=True)
    return None


def _check(
    state: _State,
    views: list[ClaimView],
    keyed: Keyed,
    reservation: Reservation,
    settings: SandboxSettings,
) -> Refused | None:
    if (
        state.live >= settings.max_live_claims_per_broker
        or state.tombstones >= settings.max_tombstones_per_broker
    ):
        return Refused("quota_exceeded")
    per_parent = _parent_refusal(views, keyed, settings)
    if per_parent is not None:
        return per_parent
    free_bytes = state.available_bytes - state.outstanding.bytes - reservation.bytes
    free_inodes = state.available_inodes - state.outstanding.inodes - reservation.inodes
    if (
        free_bytes < settings.volume_reserve_bytes
        or free_inodes < settings.volume_reserve_inodes
    ):
        return Refused("capacity_exhausted")
    return None


def _write_state(
    admission_fd: int,
    broker: BrokerConfig,
    me: Identity,
    settings: SandboxSettings,
    state: _State,
    refusing: Refusal | None,
    now: int,
) -> None:
    enabled = ["inspect", "parse", "merge"] + (
        ["ffprobe"] if settings.ffprobe_enabled else []
    )
    body = {
        "refusing": refusing,
        "quota": {
            "live_claims": settings.max_live_claims_per_broker,
            "tombstones": settings.max_tombstones_per_broker,
            "invocations_per_parent": settings.max_invocations_per_parent,
        },
        "live_claims": state.live,
        "tombstones": state.tombstones,
        "available_bytes": state.available_bytes,
        "available_inodes": state.available_inodes,
        "outstanding_reservation": state.outstanding.model_dump(),
        "enabled_kinds": enabled,
        "lease_grace_seconds": LEASE_GRACE_SECONDS,
        "updated_at": now,
    }
    try:
        replace_record(
            admission_fd,
            STATE,
            canonicalize(body),
            me.supervisor_uid,
            broker.gid,
            RECORD_MODE,
        )
    except StorageError:
        pass  # advisory: nothing trusts it, and admission must not depend on it


def _lock(admission_fd: int) -> int | None:
    fd = os.open(LOCK, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=admission_fd)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


@dataclass(frozen=True)
class Admitter:
    """The supervisor replica admitting into one broker's volume."""

    broker: BrokerConfig
    settings: SandboxSettings
    me: Identity
    replica_id: str
    clock: Callable[[], float]


@dataclass(frozen=True)
class Request:
    """One keyed invocation asking for a claim."""

    keyed: Keyed
    reservation: Reservation
    lease_seconds: int


def admit(
    volume_fd: int, admitter: Admitter, request: Request
) -> Admitted | Refused | Contended | Consumed:
    """Run §5.1's six steps for one keyed invocation of ``admitter.broker``."""
    admission_fd = open_dir(volume_fd, ADMISSION)
    try:
        lock_fd = _lock(admission_fd)
        if lock_fd is None:
            return Contended()
        try:
            return _admit_locked(volume_fd, admission_fd, admitter, request)
        finally:
            os.close(lock_fd)  # releases the flock
    finally:
        os.close(admission_fd)


def _claim(admitter: Admitter, request: Request, now: int) -> ClaimRecord:
    keyed = request.keyed
    manifest = keyed.manifest
    lease = min(request.lease_seconds, admitter.settings.max_lease_seconds)
    return ClaimRecord(
        replica_id=admitter.replica_id,
        claim_token=secrets.token_hex(16),
        broker=admitter.broker.name,
        parent=keyed.parent,
        invocation_id=keyed.invocation_id,
        ordinal=manifest.ordinal if manifest else None,
        kind=manifest.kind if manifest else None,
        lease_until=now + lease,
        claimed_at=now,
        reservation=request.reservation,
    )


def _with(state: _State, reservation: Reservation) -> _State:
    """``state`` once one more claim holds ``reservation``."""
    return _State(
        live=state.live + 1,
        tombstones=state.tombstones + 1,
        available_bytes=state.available_bytes,
        available_inodes=state.available_inodes,
        outstanding=Reservation(
            bytes=state.outstanding.bytes + reservation.bytes,
            inodes=state.outstanding.inodes + reservation.inodes,
        ),
    )


def _admit_locked(
    volume_fd: int, admission_fd: int, admitter: Admitter, request: Request
) -> Admitted | Refused | Consumed:
    now = int(admitter.clock())
    broker, settings, me = admitter.broker, admitter.settings, admitter.me
    claims_fd = open_dir(volume_fd, CLAIMS)
    try:
        views = read_claims(claims_fd)
        block = os.statvfs(volume_fd).f_frsize
        state = _measure(
            volume_fd, views, settings, now, ceiling_reservation(settings, block)
        )
        refused = _check(state, views, request.keyed, request.reservation, settings)
        if refused is not None:
            _write_state(admission_fd, broker, me, settings, state, refused.reason, now)
            return refused
        claim = _claim(admitter, request, now)
        try:
            publish_record(
                claims_fd,
                claim.invocation_id,
                canonicalize(claim.model_dump(mode="json")),
                me.supervisor_uid,
                broker.gid,
                RECORD_MODE,
            )
        except FileExistsError:
            return Consumed()
        except StorageError:
            # The broker filled its volume since the statvfs: refuse, as if
            # step 4 had seen it; only a discarded temporary is left (§5.1).
            refused = Refused("capacity_exhausted")
            _write_state(admission_fd, broker, me, settings, state, refused.reason, now)
            return refused
        admitted = _with(state, request.reservation)
        _write_state(admission_fd, broker, me, settings, admitted, None, now)
        return Admitted(claim)
    finally:
        os.close(claims_fd)
