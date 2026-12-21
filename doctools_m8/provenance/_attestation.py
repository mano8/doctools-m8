"""
One sandbox attestation (C-19 status record, media D-47) and the ``parse`` plan.

A status file holds one C-03 signed object in its structured form
``{record, kid, sig}``, domain ``m8.doctools.sandbox-attestation.v1``. It is
verified with :func:`ai_sdk_m8.signed.verify_object` (size cap, strict JSON,
canonical form, ``kid``, signature, ``typ``) and only then decoded into the
supervisor's own closed :class:`StatusRecord`, so the signer and the
verifier share one schema.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
)

from doctools_m8._jsonstream import DecoderLimits, JsonStreamDecoder, JsonStreamError
from doctools_m8.provenance._errors import ProvenanceError, Reason
from doctools_m8.sandbox.custody import FileDigest
from doctools_m8.sandbox.manifest import Params, ParentRef
from doctools_m8.sandbox.status import Runtime, StatusRecord
from doctools_m8.sandbox.statuses import Kind, Status

__all__ = [
    "RESULT_NAME",
    "Attestation",
    "ParsePlan",
    "read_parse_plan",
    "verify_attestation",
    "verify_record",
]

RESULT_NAME: Final = "result.json"


def signed_reason(exc: Exception) -> Reason:
    """The reason for an ``ai_sdk_m8.signed`` refusal, by its C-03 stage."""
    from ai_sdk_m8.signed import (
        PayloadInvalidError,
        SignatureInvalidError,
        UnknownKeyError,
    )

    stages: tuple[tuple[type[Exception], Reason], ...] = (
        (UnknownKeyError, "unknown_key"),
        (SignatureInvalidError, "signature_invalid"),
        (PayloadInvalidError, "payload_invalid"),
    )
    return next((r for cls, r in stages if isinstance(exc, cls)), "malformed")


@dataclass(frozen=True)
class Attestation:
    """A sandbox status record whose signature and parent have been verified."""

    record: StatusRecord

    @property
    def kid(self) -> str:
        """The sandbox key that signed it."""
        return self.record.kid

    @property
    def status(self) -> Status:
        """The invocation's end; only ``done`` is ever linked into a chain."""
        return self.record.status

    @property
    def invocation_id(self) -> str:
        """The invocation, unique and never reused."""
        return self.record.invocation_id

    @property
    def ordinal(self) -> int | None:
        """The 1-based ordinal within the parent."""
        return self.record.ordinal

    @property
    def kind(self) -> Kind | None:
        """``inspect``, ``parse``, ``merge`` or ``ffprobe``."""
        return self.record.kind

    @property
    def params(self) -> Params | None:
        """The broker-declared ``params``, attested as received (A2)."""
        return self.record.params

    @property
    def runtime(self) -> Runtime:
        """The supervisor's application-level provenance."""
        return self.record.runtime

    def output(self, name: str) -> FileDigest | None:
        """The attested digest of the published output ``name``, if any."""
        return next((item for item in self.record.outputs if item.name == name), None)

    @property
    def output_names(self) -> frozenset[str]:
        """The names of every published output."""
        return frozenset(item.name for item in self.record.outputs)


class _Passthrough(BaseModel):
    """Accepts any verified payload; the closed model is applied afterwards."""

    model_config = ConfigDict(extra="allow")


def _signed_object(record: Mapping[str, object] | bytes) -> Mapping[str, object]:
    """
    The structured signed object, parsed strictly from bytes if need be.

    Only bytes pass the size cap and ``parse_strict`` (duplicate keys,
    floats and non-finite constants refused): a mapping the caller decoded
    itself has already lost a duplicate key, so it is accepted only for a
    record the caller has verified before (``T42b``).
    """
    from ai_sdk_m8.signed import (
        MAX_ENCODED_BYTES,
        Domain,
        SignedObjectError,
        parse_strict,
    )

    if isinstance(record, bytes | bytearray):
        if len(record) > MAX_ENCODED_BYTES[Domain.SANDBOX_ATTESTATION]:
            raise ProvenanceError("malformed", "the attestation exceeds its size cap")
        try:
            record = parse_strict(bytes(record))  # type: ignore[assignment]
        except SignedObjectError as exc:
            raise ProvenanceError(signed_reason(exc), "undecodable") from None
    if not isinstance(record, Mapping):
        raise ProvenanceError("malformed", "an attestation is a {record, kid, sig}")
    return record


def _verified_record(
    record: Mapping[str, object] | bytes, public_keys: Mapping[str, bytes]
) -> StatusRecord:
    """Verify the signature over the sandbox domain, then the closed model."""
    from ai_sdk_m8.signed import (
        Domain,
        SignedObjectError,
        canonicalize,
        verify_object,
    )

    signed = _signed_object(record)
    try:
        verify_object(
            signed,
            domain=Domain.SANDBOX_ATTESTATION,
            public_keys=public_keys,
            model=_Passthrough,
        )
    except SignedObjectError as exc:
        raise ProvenanceError(signed_reason(exc), "not a valid attestation") from None
    try:
        return StatusRecord.model_validate_json(
            canonicalize(dict(signed["record"]))  # type: ignore[call-overload]
        )
    except ValidationError:
        raise ProvenanceError(
            "payload_invalid", "the record is not a status record"
        ) from None


def verify_record(
    record: Mapping[str, object] | bytes,
    *,
    public_keys: Mapping[str, bytes],
    expected_parent: ParentRef,
) -> Attestation:
    """
    Verify one attestation of ``expected_parent`` whatever its status.

    The chain verifier uses it so that a killed or failed record is still
    checked, then ignored; :func:`verify_attestation` is the entry point.
    ``record`` is the status file's bytes for an untrusted file, as there.
    """
    status = _verified_record(record, public_keys)
    if status.parent != expected_parent:
        raise ProvenanceError("foreign_parent", "the record names another parent")
    return Attestation(status)


def verify_attestation(
    record: Mapping[str, object] | bytes,
    *,
    public_keys: Mapping[str, bytes],
    expected_parent: ParentRef,
) -> Attestation:
    """
    Verify a sandbox attestation for use (C-03, domain ``m8.doctools.sandbox-attestation.v1``).

    ``record`` is the status file's **bytes**, read as published: only
    bytes pass the size cap and the strict parse (a duplicate key, a float
    or a non-finite constant is refused ``malformed``). The decoded
    structured form is for a record the caller already verified; an
    untrusted file decoded by ``json.loads`` keeps the last of two equal
    keys and could pass. ``public_keys`` maps ``kid`` to a raw Ed25519
    public key. The record must
    name ``expected_parent`` and end ``done``. Times are never compared:
    ``produced_at`` is broker-declared and ``claimed_at``/``completed_at`` are
    audit metadata. Raises :class:`ProvenanceError`.
    """
    attestation = verify_record(
        record, public_keys=public_keys, expected_parent=expected_parent
    )
    if attestation.status != "done":
        raise ProvenanceError("not_done", "only a done record can be used")
    return attestation


class _ParseResult(BaseModel):
    """The ``result.json`` a ``done`` ``parse`` child writes (closed)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    v: Literal[1]
    kind: Literal["parse"]
    status: Literal["ok"]
    format: str = Field(max_length=16)
    parser: str = Field(max_length=128)
    parser_version: str = Field(max_length=128)
    parse_revision: str = Field(max_length=128)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pages: NonNegativeInt
    ocr_pages: tuple[PositiveInt, ...]


@dataclass(frozen=True)
class ParsePlan:
    """
    A ``parse``'s attested OCR plan: the 1-based pages sent to OCR (every page, A3).

    ``format`` is the attested input format (``pdf``, ``txt``, …), which
    :func:`~doctools_m8.provenance.verify_document_chain` needs to require a
    whole-document plan (``T50b``).
    """

    pages: int
    ocr_pages: tuple[int, ...]
    format: str = ""


def _result_limits(max_pages: int) -> DecoderLimits:
    return DecoderLimits(
        max_depth=2,
        max_string_bytes=256,
        max_number_length=20,
        max_object_members=16,
        max_array_items=max_pages,
        max_total_keys=16,
        max_text_bytes=4096,
    )


def _decode_result(result: bytes, max_pages: int) -> _ParseResult:
    try:
        decoder = JsonStreamDecoder(_result_limits(max_pages))
        (value,) = decoder.feed(result) + decoder.close()
        if isinstance(value, dict) and isinstance(value.get("ocr_pages"), list):
            value["ocr_pages"] = tuple(value["ocr_pages"])
        return _ParseResult.model_validate(value)
    except (JsonStreamError, ValidationError):
        raise ProvenanceError(
            "result_invalid", "result.json is not a parse result"
        ) from None


def read_parse_plan(parse: Attestation, result: bytes) -> ParsePlan:
    """
    The OCR plan of a verified ``done`` ``parse``, from its ``result.json`` bytes.

    The bytes are checked against the attested size and SHA-256 before they
    are read, then decoded by the bounded incremental decoder (never
    ``json.loads``). The caller recomputes ``ocr_options_hash`` from the plan
    (``OcrOptions.pages`` = each page minus one) before it calls
    :func:`~doctools_m8.provenance.verify_document_chain`, which reads the
    plan again the same way.
    """
    if parse.kind != "parse" or parse.status != "done" or parse.record.caps is None:
        raise ProvenanceError("not_done", "a plan comes from a done parse only")
    _check_attested(parse, result)
    body = _decode_result(result, parse.record.caps.max_pages)
    inputs = parse.record.inputs
    if len(inputs) != 1 or body.source_sha256 != inputs[0].sha256:
        raise ProvenanceError("result_invalid", "result.json names another source")
    _check_plan(body.ocr_pages, body.pages)
    return ParsePlan(pages=body.pages, ocr_pages=body.ocr_pages, format=body.format)


def _check_attested(parse: Attestation, result: bytes) -> None:
    """``result`` must be the attested ``result.json``, size and SHA-256."""
    digest = parse.output(RESULT_NAME)
    if digest is None:
        raise ProvenanceError("outputs_invalid", "the parse published no result.json")
    if (
        len(result) != digest.size_bytes
        or hashlib.sha256(result).hexdigest() != digest.sha256
    ):
        raise ProvenanceError("link_mismatch", "result.json is not the attested one")


def _check_plan(ocr_pages: tuple[int, ...], pages: int) -> None:
    """The plan names strictly increasing pages of the document."""
    ordered = all(a < b for a, b in zip(ocr_pages, ocr_pages[1:], strict=False))
    if not ordered or (ocr_pages and ocr_pages[-1] > pages):
        raise ProvenanceError("result_invalid", "the OCR plan is not ordered pages")
