"""
The start-up and periodic sweep of one broker volume (C-19, §5.1).

The lease it compares is the one in the supervisor's own root-owned claim
file, so a crashed supervisor leaves no permanent orphan, and a live
sibling's entries (whose lease has not passed) are left alone.

* ``.exec`` and ``.status`` entries go once their claim's
  ``lease_until`` + grace has passed (an entry with no claim at all is
  removed: none can exist while its claim lives);
* ``.out`` entries go once that point **and** ``SANDBOX_OUTBOX_TTL_SECONDS``
  past the entry's own ``ctime`` (set at publication; root-owned, so no
  broker can refresh it) have passed;
* ``.claims`` tombstones go once ``SANDBOX_TOMBSTONE_RETENTION_SECONDS`` has
  passed since their ``claimed_at`` (an unreadable one: its ``ctime``) and
  their ``.exec``, ``.status`` and ``.out`` entries are gone, whether or not
  the broker removed its inbox entry;
* temporaries (``.tmp-*``) older than the lease grace are discarded.

The sweep takes no lock: it only removes, so a concurrent admission at
worst sees a conservative view. Removal is descriptor-relative, re-owning
attempt-owned trees to the supervisor first.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

from doctools_m8.sandbox.admission import ClaimView, read_claims
from doctools_m8.sandbox.fsutil import TEMP_PREFIX, list_dir, remove_entry
from doctools_m8.sandbox.layout import Identity
from doctools_m8.sandbox.settings import SandboxSettings
from doctools_m8.sandbox.statuses import LEASE_GRACE_SECONDS

__all__ = ["SweepReport", "VolumeFds", "sweep"]

_TREES: Final = ("exec", "status", "out")


@dataclass(frozen=True)
class VolumeFds:
    """Descriptors on one broker volume's supervisor trees."""

    root: int
    inbox: int
    admission: int
    claims: int
    status: int
    out: int
    exec: int

    def tree(self, name: str) -> int:
        """The descriptor of ``exec``, ``status`` or ``out``."""
        fd: int = getattr(self, name)
        return fd

    def close(self) -> None:
        """Close every descriptor."""
        for fd in (
            self.exec,
            self.out,
            self.status,
            self.claims,
            self.admission,
            self.inbox,
            self.root,
        ):
            os.close(fd)


@dataclass
class SweepReport:
    """What one sweep removed, per tree."""

    removed: dict[str, list[str]] = field(
        default_factory=lambda: {
            name: [] for name in (*_TREES, "claims", "temporaries")
        }
    )


def _age_ok(fd: int, name: str, seconds: int, now: float) -> bool:
    try:
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return now >= info.st_ctime + seconds


def _expired(view: ClaimView | None, settings: SandboxSettings, now: float) -> bool:
    return view is None or now >= view.lease_until(settings) + LEASE_GRACE_SECONDS


def _sweep_tree(
    fds: VolumeFds,
    tree: str,
    views: Mapping[str, ClaimView],
    settings: SandboxSettings,
    me: Identity,
    now: float,
    report: SweepReport,
) -> None:
    fd = fds.tree(tree)
    for name in list_dir(fd):
        if name.startswith(TEMP_PREFIX):
            if _age_ok(fd, name, LEASE_GRACE_SECONDS, now):
                remove_entry(fd, name, me.supervisor_uid, me.supervisor_gid)
                report.removed["temporaries"].append(f"{tree}/{name}")
            continue
        if not _expired(views.get(name), settings, now):
            continue
        if tree == "out" and not _age_ok(fd, name, settings.outbox_ttl_seconds, now):
            continue
        if remove_entry(fd, name, me.supervisor_uid, me.supervisor_gid):
            report.removed[tree].append(name)


def _present(fds: VolumeFds, name: str) -> bool:
    for tree in _TREES:
        try:
            os.stat(name, dir_fd=fds.tree(tree), follow_symlinks=False)
        except FileNotFoundError:
            continue
        return True
    return False


def _retained_until(view: ClaimView, settings: SandboxSettings) -> float:
    start = view.ctime if view.record is None else view.record.claimed_at
    return start + settings.tombstone_retention_seconds


def sweep(
    fds: VolumeFds, settings: SandboxSettings, me: Identity, now: float
) -> SweepReport:
    """Sweep one broker volume once; see the module docstring for the rules."""
    report = SweepReport()
    views = {view.invocation_id: view for view in read_claims(fds.claims)}
    for tree in _TREES:
        _sweep_tree(fds, tree, views, settings, me, now, report)
    _sweep_claims(fds, views, settings, me, now, report)
    for name in list_dir(fds.admission):
        if name.startswith(TEMP_PREFIX) and _age_ok(
            fds.admission, name, LEASE_GRACE_SECONDS, now
        ):
            remove_entry(fds.admission, name, me.supervisor_uid, me.supervisor_gid)
            report.removed["temporaries"].append(f"admission/{name}")
    return report


def _sweep_claims(  # one pass over .claims: temporaries, then tombstones
    fds: VolumeFds,
    views: dict[str, ClaimView],
    settings: SandboxSettings,
    me: Identity,
    now: float,
    report: SweepReport,
) -> None:
    for name in list_dir(fds.claims):
        if name.startswith(TEMP_PREFIX):
            if _age_ok(fds.claims, name, LEASE_GRACE_SECONDS, now):
                remove_entry(fds.claims, name, me.supervisor_uid, me.supervisor_gid)
                report.removed["temporaries"].append(f"claims/{name}")
            continue
        view = views.get(name)
        if view is None or now < _retained_until(view, settings):
            continue
        if _present(fds, name):
            continue
        if remove_entry(fds.claims, name, me.supervisor_uid, me.supervisor_gid):
            report.removed["claims"].append(name)
