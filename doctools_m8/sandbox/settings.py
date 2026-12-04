"""
Supervisor configuration (C-19 settings; the media plan's C-15 names them).

Everything is read once, at start, from the environment. A configuration
that breaks any C-19 rule refuses to start (:class:`SettingsError`): broker
names, uids, gids and parent types are validated, parent types are pairwise
disjoint, no broker uid or gid falls in the attempt range, the tombstone
retention exceeds the longest lease plus grace plus the outbox TTL, and
``ffprobe`` is configured completely or not at all.

The per-cap ceilings are ``SANDBOX_CEILING_<CAP>`` for each requested cap,
except ``max_stream_bytes``, whose ceiling is ``WORKER_SANDBOX_MAX_STREAM_BYTES``.
``WORKER_SANDBOX_WATCH_INTERVAL_MS`` paces both the output watchdog and the
kill-by-uid rounds: convergence may take ``WORKER_SANDBOX_KILL_ROUNDS`` ×
that interval before it ends ``containment_failed``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from itertools import combinations
from typing import Annotated, Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from doctools_m8.sandbox.statuses import LEASE_GRACE_SECONDS

__all__ = [
    "CAP_NAMES",
    "DEFAULT_BUILD_MANIFEST_FILE",
    "BrokerConfig",
    "Caps",
    "SandboxSettings",
    "SettingsError",
    "load_settings",
]

DEFAULT_BUILD_MANIFEST_FILE: Final = "/etc/doctools-m8/build-manifest.json"

BrokerName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,31}$")]
ParentType = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Id = Annotated[int, Field(ge=1, le=2**31 - 2)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
_ABSOLUTE = re.compile(r"^/[^\x00]*$")


class SettingsError(ValueError):
    """The configuration breaks a C-19 rule; the supervisor refuses to start."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Caps(_Model):
    """One value per C-19 cap: requested, ceiling or clamped."""

    max_pages: PositiveInt
    max_render_pixels: PositiveInt
    max_text_bytes: PositiveInt
    max_output_bytes: PositiveInt
    max_output_files: PositiveInt
    cpu_seconds: PositiveInt
    memory_bytes: PositiveInt
    nproc: PositiveInt
    max_stream_bytes: PositiveInt
    max_input_bytes: PositiveInt

    def clamp(self, ceilings: Caps) -> Caps:
        """``min(requested, ceiling)`` per cap; what runs and what is attested."""
        return Caps(
            **{
                name: min(getattr(self, name), getattr(ceilings, name))
                for name in CAP_NAMES
            }
        )


CAP_NAMES: Final = tuple(Caps.model_fields)

_DEFAULT_CEILINGS: Final = {
    "max_pages": 2000,
    "max_render_pixels": 4_000_000,
    "max_text_bytes": 64 * 1024 * 1024,
    "max_output_bytes": 256 * 1024 * 1024,
    "max_output_files": 4,
    "cpu_seconds": 300,
    "memory_bytes": 2 * 1024 * 1024 * 1024,
    "nproc": 16,
    "max_stream_bytes": 64 * 1024,
    "max_input_bytes": 256 * 1024 * 1024,
}


class BrokerConfig(_Model):
    """One ``SANDBOX_BROKERS`` entry; a deployment's values, never this package's."""

    name: BrokerName
    uid: Id
    gid: Id
    parent_types: Annotated[tuple[ParentType, ...], Field(min_length=1)]
    volume_bytes: PositiveInt
    volume_inodes: PositiveInt

    @model_validator(mode="after")
    def _distinct_types(self) -> Self:
        if len(set(self.parent_types)) != len(self.parent_types):
            raise ValueError(f"broker {self.name!r} repeats a parent type")
        return self


class SandboxSettings(_Model):
    """The validated supervisor configuration."""

    brokers: Annotated[tuple[BrokerConfig, ...], Field(min_length=1)]
    ceilings: Caps
    max_lease_seconds: PositiveInt = 900
    max_invocations_per_parent: PositiveInt = 8
    max_live_claims_per_broker: PositiveInt = 4
    max_tombstones_per_broker: PositiveInt = 10_000
    tombstone_retention_seconds: PositiveInt = 7 * 24 * 3600
    volume_reserve_bytes: Annotated[int, Field(ge=0)] = 64 * 1024 * 1024
    volume_reserve_inodes: Annotated[int, Field(ge=0)] = 1024
    gc_interval_seconds: PositiveInt = 60
    outbox_ttl_seconds: PositiveInt = 3600
    max_manifest_bytes: PositiveInt = 64 * 1024
    scan_max_entries: PositiveInt = 256
    output_overshoot_bytes: PositiveInt = 256 * 1024 * 1024
    output_overshoot_inodes: PositiveInt = 4096
    declared_image_ref: Annotated[str, StringConstraints(max_length=512)] = ""
    build_manifest_file: str = DEFAULT_BUILD_MANIFEST_FILE
    ffprobe_path: str | None = None
    ffprobe_sha256: Sha256 | None = None
    uid_base: Id = 200_000
    uid_count: Annotated[int, Field(ge=1, le=65_536)] = 1000
    watch_interval_ms: Annotated[int, Field(ge=10, le=10_000)] = 100
    kill_rounds: Annotated[int, Field(ge=2, le=10_000)] = 50
    attestation_key_file: str = "/run/secrets/sandbox_attestation_key"

    @property
    def ffprobe_enabled(self) -> bool:
        """``ffprobe`` is a kind only with a pinned binary (§5.1, media Q9)."""
        return self.ffprobe_path is not None

    @property
    def attempt_ids(self) -> range:
        """The attempt uid/gid range of this sandbox service."""
        return range(self.uid_base, self.uid_base + self.uid_count)

    @model_validator(mode="after")
    def _c19_rules(self) -> Self:
        self._check_brokers()
        if self.uid_base + self.uid_count > 2**31 - 1:
            raise ValueError("the attempt range overflows the uid space")
        longest = self.max_lease_seconds + LEASE_GRACE_SECONDS + self.outbox_ttl_seconds
        if self.tombstone_retention_seconds <= longest:
            raise ValueError(
                "SANDBOX_TOMBSTONE_RETENTION_SECONDS must exceed the longest lease "
                f"+ grace + SANDBOX_OUTBOX_TTL_SECONDS ({longest})"
            )
        if (self.ffprobe_path is None) != (self.ffprobe_sha256 is None):
            raise ValueError(
                "SANDBOX_FFPROBE_PATH and SANDBOX_FFPROBE_SHA256 are set together"
            )
        for path in (self.ffprobe_path, self.build_manifest_file):
            if path is not None and not _ABSOLUTE.match(path):
                raise ValueError(f"{path!r} is not an absolute path")
        return self

    def _check_brokers(self) -> None:
        brokers = self.brokers
        for field in ("name", "uid", "gid"):
            values = [getattr(broker, field) for broker in brokers]
            if len(set(values)) != len(values):
                raise ValueError(f"broker {field}s must be pairwise distinct")
        for left, right in combinations(brokers, 2):
            if set(left.parent_types) & set(right.parent_types):
                raise ValueError(
                    f"brokers {left.name!r} and {right.name!r} share a parent type"
                )
        attempt = self.attempt_ids
        for broker in brokers:
            if broker.uid in attempt or broker.gid in attempt:
                raise ValueError(
                    f"broker {broker.name!r} uid/gid lies in the attempt range"
                )

    def broker(self, name: str) -> BrokerConfig:
        """The configured broker named ``name``."""
        return next(broker for broker in self.brokers if broker.name == name)

    def broker_for_parent_type(self, parent_type: str) -> BrokerConfig | None:
        """The one broker whose ``parent_types`` contains ``parent_type``."""
        for broker in self.brokers:
            if parent_type in broker.parent_types:
                return broker
        return None


_SCALARS: Final = {
    "SANDBOX_MAX_LEASE_SECONDS": "max_lease_seconds",
    "SANDBOX_MAX_INVOCATIONS_PER_PARENT": "max_invocations_per_parent",
    "SANDBOX_MAX_LIVE_CLAIMS_PER_BROKER": "max_live_claims_per_broker",
    "SANDBOX_MAX_TOMBSTONES_PER_BROKER": "max_tombstones_per_broker",
    "SANDBOX_TOMBSTONE_RETENTION_SECONDS": "tombstone_retention_seconds",
    "SANDBOX_VOLUME_RESERVE_BYTES": "volume_reserve_bytes",
    "SANDBOX_VOLUME_RESERVE_INODES": "volume_reserve_inodes",
    "SANDBOX_GC_INTERVAL_SECONDS": "gc_interval_seconds",
    "SANDBOX_OUTBOX_TTL_SECONDS": "outbox_ttl_seconds",
    "SANDBOX_MAX_MANIFEST_BYTES": "max_manifest_bytes",
    "SANDBOX_SCAN_MAX_ENTRIES": "scan_max_entries",
    "SANDBOX_OUTPUT_OVERSHOOT_BYTES": "output_overshoot_bytes",
    "SANDBOX_OUTPUT_OVERSHOOT_INODES": "output_overshoot_inodes",
    "WORKER_SANDBOX_UID_BASE": "uid_base",
    "WORKER_SANDBOX_UID_COUNT": "uid_count",
    "WORKER_SANDBOX_WATCH_INTERVAL_MS": "watch_interval_ms",
    "WORKER_SANDBOX_KILL_ROUNDS": "kill_rounds",
}
_STRINGS: Final = {
    "SANDBOX_DECLARED_IMAGE_REF": "declared_image_ref",
    "SANDBOX_BUILD_MANIFEST_FILE": "build_manifest_file",
    "SANDBOX_FFPROBE_PATH": "ffprobe_path",
    "SANDBOX_FFPROBE_SHA256": "ffprobe_sha256",
    "WORKER_SANDBOX_ATTESTATION_KEY_FILE": "attestation_key_file",
}


def _integer(name: str, raw: str) -> int:
    if not re.fullmatch(r"[0-9]{1,19}", raw):
        raise SettingsError(f"{name} must be a non-negative integer")
    return int(raw)


def _ceilings(env: Mapping[str, str]) -> dict[str, int]:
    values = dict(_DEFAULT_CEILINGS)
    for cap in CAP_NAMES:
        name = (
            "WORKER_SANDBOX_MAX_STREAM_BYTES"
            if cap == "max_stream_bytes"
            else f"SANDBOX_CEILING_{cap.upper()}"
        )
        if name in env:
            values[cap] = _integer(name, env[name])
    return values


def load_settings(env: Mapping[str, str]) -> SandboxSettings:
    """Read and validate the configuration from ``env``; refuse on any error."""
    raw_brokers = env.get("SANDBOX_BROKERS")
    if raw_brokers is None:
        raise SettingsError("SANDBOX_BROKERS is required")
    try:
        brokers = json.loads(raw_brokers)  # operator configuration, not artifact bytes
    except ValueError:
        raise SettingsError("SANDBOX_BROKERS is not JSON") from None
    fields: dict[str, object] = {"brokers": brokers, "ceilings": _ceilings(env)}
    for name, field in _SCALARS.items():
        if name in env:
            fields[field] = _integer(name, env[name])
    for name, field in _STRINGS.items():
        if env.get(name):
            fields[field] = env[name]
    try:
        return SandboxSettings.model_validate(fields, strict=False)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, error['loc'])) or 'settings'}: {error['msg']}"
            for error in exc.errors(include_url=False, include_input=False)
        )
        raise SettingsError(problems) from None
