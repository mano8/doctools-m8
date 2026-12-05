"""
The untrusted invocation manifest ``job.json`` (C-19, §5.1, amendment A2).

``params`` (A2 as revised) is the only way a broker-declared value reaches a
child: a closed object whose schema depends on ``kind``, non-authoritative
like ``produced_at``, attested as received and checked by ``T42a`` and the
readers, never by the child.

Every byte, name and field a broker writes is untrusted. The manifest is
opened ``O_NOFOLLOW | O_NONBLOCK``, must be a regular file of at most
``SANDBOX_MAX_MANIFEST_BYTES``, is read once and decoded by the bounded
incremental decoder (never ``json.loads``). Then:

* an entry whose manifest is unreadable, oversized or undecodable, or whose
  ``parent.id``/``invocation_id`` differ from its directory names, cannot be
  keyed safely: it is never claimed (:class:`Unkeyable`);
* a keyed manifest that breaks any other rule is claimed and completed
  ``input_invalid`` (:class:`Keyed` with ``problem`` set).

Requested caps are clamped by the caller to the configured ceilings; this
module never trusts a requested value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from doctools_m8._jsonstream import DecoderLimits, JsonStreamDecoder, JsonStreamError
from doctools_m8.artifact import OcrExecution
from doctools_m8.models import Identifier
from doctools_m8.sandbox.fsutil import FsError, read_capped
from doctools_m8.sandbox.settings import Caps
from doctools_m8.sandbox.statuses import MERGE_INPUTS, Kind

__all__ = [
    "DOCUMENT_EXTENSIONS",
    "FFPROBE_EXTENSIONS",
    "ID_PATTERN",
    "MANIFEST_NAME",
    "JobManifest",
    "Keyed",
    "MergeParams",
    "Params",
    "ParentRef",
    "ParseParams",
    "Unkeyable",
    "decode_manifest",
    "media_type_of",
    "read_manifest",
]

MANIFEST_NAME: Final = "job.json"
ID_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
"""A parent id: also the name of a broker-created directory."""
UUID4: Final = r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
TIMESTAMP: Final = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$"

DOCUMENT_EXTENSIONS: Final = {
    "pdf": "application/pdf",
    "txt": "text/plain",
    "csv": "text/csv",
    "json": "application/json",
}
"""``in.<ext>`` for ``inspect``/``parse``: exactly D-12's V1 formats."""

FFPROBE_EXTENSIONS: Final = {
    "mp4": "mov,mp4,m4a,3gp,3g2,mj2",
    "m4a": "mov,mp4,m4a,3gp,3g2,mj2",
    "mov": "mov,mp4,m4a,3gp,3g2,mj2",
    "mkv": "matroska,webm",
    "webm": "matroska,webm",
    "mp3": "mp3",
    "wav": "wav",
    "ogg": "ogg",
    "flac": "flac",
}
"""``in.<ext>`` for ``ffprobe``: the demuxer allowlist, one demuxer per extension."""

_MANIFEST_LIMITS: Final = DecoderLimits(
    max_depth=4,
    max_string_bytes=512,
    max_number_length=20,
    max_object_members=16,
    max_array_items=8,
    max_total_keys=64,
    max_text_bytes=8192,
)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class ParentRef(_Model):
    """The deploying service's unit of claim and lease authority, opaque here."""

    type: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
    id: Annotated[str, StringConstraints(pattern=ID_PATTERN.pattern)]
    attempt: PositiveInt


class ParseParams(_Model):
    """``parse``'s params: the envelope's ``object_id`` and the run's OCR setting."""

    object_id: Identifier
    ocr_enabled: bool


class MergeParams(_Model):
    """``merge``'s params: the verified gateway receipt's four fields (C-16)."""

    ocr_execution: OcrExecution


Params = ParseParams | MergeParams
"""Disjoint closed schemas: a value validates as at most one of them."""

_PARAMS: Final[dict[str, type[_Model] | None]] = {
    "inspect": None,
    "parse": ParseParams,
    "merge": MergeParams,
    "ffprobe": None,
}


class JobManifest(_Model):
    """The closed ``job.json`` schema (C-19 with A2's ``params``)."""

    v: Literal[1]
    parent: ParentRef
    invocation_id: Annotated[str, StringConstraints(pattern=UUID4)]
    ordinal: PositiveInt
    kind: Kind
    inputs: Annotated[tuple[str, ...], Field(min_length=1, max_length=2)]
    requested_caps: Caps
    lease_seconds: PositiveInt
    produced_at: Annotated[str, StringConstraints(pattern=TIMESTAMP)]
    params: Params | None = None

    @model_validator(mode="after")
    def _kind_rules(self) -> Self:
        _check_inputs(self.kind, self.inputs)
        _check_params(self.kind, self.params)
        return self


def _check_inputs(kind: Kind, inputs: tuple[str, ...]) -> None:
    """``merge`` takes D-47's two inputs; every other kind one allowlisted file."""
    if kind == "merge":
        if sorted(inputs) != sorted(MERGE_INPUTS):
            raise ValueError(f"merge takes exactly {list(MERGE_INPUTS)}")
        return
    if len(inputs) != 1:
        raise ValueError(f"{kind} takes exactly one input")
    allowed = FFPROBE_EXTENSIONS if kind == "ffprobe" else DOCUMENT_EXTENSIONS
    name = inputs[0]
    if not name.startswith("in.") or name[3:] not in allowed:
        raise ValueError(f"{name!r} is not an allowlisted {kind} input")


def _check_params(kind: Kind, params: Params | None) -> None:
    """Each kind takes its own closed params schema, or none."""
    expected = _PARAMS[kind]
    if expected is None:
        if params is not None:
            raise ValueError(f"{kind} takes no params")
    elif not isinstance(params, expected):
        raise ValueError(f"{kind} takes {expected.__name__}")


def media_type_of(input_name: str) -> str:
    """The media type ``in.<ext>`` selects for ``inspect``/``parse``."""
    return DOCUMENT_EXTENSIONS[input_name.removeprefix("in.")]


@dataclass(frozen=True)
class Unkeyable:
    """An entry that cannot be keyed safely; never claimed (§5.1)."""

    reason: str


@dataclass(frozen=True)
class Keyed:
    """
    A manifest keyed to its directory names.

    ``manifest`` is set when every rule holds; otherwise ``problem`` says why
    the claimed invocation ends ``input_invalid``. ``parent`` is the decoded
    parent triple when it validates, for the per-parent count.
    """

    invocation_id: str
    parent: ParentRef | None
    manifest: JobManifest | None
    problem: str | None


def _key_of(
    value: dict[str, object], parent_dir: str, invocation_dir: str
) -> str | None:
    """The reason ``value`` cannot be keyed, or ``None``."""
    parent = value.get("parent")
    if not isinstance(parent, dict) or parent.get("id") != parent_dir:
        return "parent.id differs from its directory name"
    if value.get("invocation_id") != invocation_dir:
        return "invocation_id differs from its directory name"
    return None


def _tuples(value: object) -> object:
    """JSON arrays as tuples, so strict validation never coerces a scalar."""
    if isinstance(value, list):
        return tuple(_tuples(item) for item in value)
    if isinstance(value, dict):
        return {key: _tuples(item) for key, item in value.items()}
    return value


def decode_manifest(
    data: bytes, parent_dir: str, invocation_dir: str
) -> Keyed | Unkeyable:
    """Decode manifest bytes and classify them as keyed or unkeyable."""
    try:
        decoder = JsonStreamDecoder(_MANIFEST_LIMITS)
        (value,) = decoder.feed(data) + decoder.close()
    except JsonStreamError as exc:
        return Unkeyable(f"undecodable: {exc.code}")
    if not isinstance(value, dict):
        return Unkeyable("manifest is not an object")
    reason = _key_of(value, parent_dir, invocation_dir)
    if reason is not None:
        return Unkeyable(reason)
    try:
        parent: ParentRef | None = ParentRef.model_validate(value["parent"])
    except ValidationError:
        parent = None
    try:
        manifest = JobManifest.model_validate(_tuples(value))
    except ValidationError as exc:
        first = exc.errors(include_url=False, include_input=False)[0]
        where = ".".join(map(str, first["loc"])) or "manifest"
        return Keyed(invocation_dir, parent, None, f"{where}: {first['msg']}")
    return Keyed(invocation_dir, manifest.parent, manifest, None)


def read_manifest(
    invocation_fd: int, parent_dir: str, invocation_dir: str, max_bytes: int
) -> Keyed | Unkeyable:
    """Read ``job.json`` below ``invocation_fd`` once, bounded, and decode it."""
    try:
        data = read_capped(invocation_fd, MANIFEST_NAME, max_bytes)
    except FsError as exc:
        return Unkeyable(f"unreadable: {exc.code}")
    except OSError as exc:
        return Unkeyable(f"unreadable: {exc.strerror}")
    return decode_manifest(data, parent_dir, invocation_dir)
