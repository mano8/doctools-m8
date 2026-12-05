"""
The status record and its attestation (C-19, media D-47).

The status file ``.status/<invocation_id>`` holds one C-03 signed object in
its structured form ``{record, kid, sig}`` (domain
``m8.doctools.sandbox-attestation.v1``), encoded as JCS. The record carries
the invocation identity, its parent, the clamped caps, the digests of the
private input copies and of the published outputs, stream counts, the
broker-declared ``produced_at`` and ``params`` (A2) as received, why a
``killed`` child was killed (``kill_reason``), the supervisor-clock
``claimed_at``/``completed_at`` (audit metadata only), and ``runtime``:
application-level provenance from the trusted supervisor, not remote
attestation of the running image.

Fields the invocation never had (no keyed manifest field, no child) are
omitted, never ``null``. The file is written atomically (temporary file
``fchown``ed to ``0:<broker_gid>`` ``0440`` then renamed), so the broker
sees either no status or a complete one.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from doctools_m8.sandbox.custody import FileDigest
from doctools_m8.sandbox.fsutil import FsError, read_capped, replace_record
from doctools_m8.sandbox.launch import KillReason, Streams
from doctools_m8.sandbox.layout import RECORD_MODE, Identity
from doctools_m8.sandbox.manifest import Params, ParentRef
from doctools_m8.sandbox.settings import Caps
from doctools_m8.sandbox.statuses import ATTESTATION_DOMAIN, Kind, Status

__all__ = [
    "BUILD_MANIFEST_MAX_BYTES",
    "Runtime",
    "Signer",
    "StatusRecord",
    "build_manifest_sha256",
    "encode_status",
    "write_status",
]

BUILD_MANIFEST_MAX_BYTES: Final = 1024 * 1024


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Runtime(_Model):
    """The supervisor's own provenance, fixed at start."""

    doctools_version: str = Field(min_length=1, max_length=64)
    parser_versions: dict[str, str]
    declared_image_ref: str | None = Field(default=None, max_length=512)
    build_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class StatusRecord(_Model):
    """The signed payload of a status file."""

    v: int = 1
    typ: str = ATTESTATION_DOMAIN
    kid: str
    status: Status
    claim_token: str = Field(pattern=r"^[0-9a-f]{32}$")
    invocation_id: str
    parent: ParentRef | None = None
    ordinal: int | None = None
    kind: Kind | None = None
    caps: Caps | None = None
    params: Params | None = None
    kill_reason: KillReason | None = None
    inputs: tuple[FileDigest, ...] = ()
    outputs: tuple[FileDigest, ...] = ()
    streams: Streams | None = None
    produced_at: str | None = None
    claimed_at: int = Field(ge=0)
    completed_at: int = Field(ge=0)
    runtime: Runtime


class Signer:
    """Holds the attestation seed; the supervisor's one secret."""

    def __init__(self, seed: bytes) -> None:
        from ai_sdk_m8.signed import derive_kid, public_key_from_seed

        self._seed = seed
        self.public_key = public_key_from_seed(seed)
        self.kid: str = derive_kid(self.public_key)

    @classmethod
    def from_file(cls, path: str) -> Signer:
        """Read the seed once, before any child exists."""
        from pathlib import Path

        from ai_sdk_m8.signed import load_seed_file

        return cls(load_seed_file(Path(path)))

    def sign(self, record: StatusRecord) -> dict[str, object]:
        """The structured signed object ``{record, kid, sig}``."""
        from ai_sdk_m8.signed import Domain, sign_record

        if record.kid != self.kid:
            raise ValueError("the record names another kid")
        return sign_record(record, domain=Domain.SANDBOX_ATTESTATION, seed=self._seed)


def encode_status(signed: Mapping[str, object]) -> bytes:
    """The status file's bytes: the JCS encoding of the signed object."""
    from ai_sdk_m8.signed import canonicalize

    return canonicalize(dict(signed))


def write_status(
    status_fd: int,
    invocation_id: str,
    data: bytes,
    broker_gid: int,
    me: Identity,
) -> None:
    """Write the status file atomically, ``0:<broker_gid>`` ``0440``."""
    replace_record(
        status_fd, invocation_id, data, me.supervisor_uid, broker_gid, RECORD_MODE
    )


def build_manifest_sha256(path: str) -> str:
    """SHA-256 of the image's build manifest, read once at start."""
    directory, name = os.path.split(path)
    fd = os.open(directory or ".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        data = read_capped(fd, name, BUILD_MANIFEST_MAX_BYTES)
    except FsError as exc:
        raise ValueError(f"build manifest {path}: {exc}") from None
    finally:
        os.close(fd)
    return hashlib.sha256(data).hexdigest()
