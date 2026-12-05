"""
The sandbox child: ``python -I -B -m doctools_m8.sandbox._child <spec>``.

It runs as the attempt uid under the D-25 rlimits and seccomp filter, with
cwd its private ``out/``; inputs are ``../in/<name>``, outputs are created
in the cwd with ``O_EXCL``. The spec (argv 1) is built by the supervisor.
Every input byte is untrusted.

Exit codes: ``0`` done, ``3`` ``input_invalid`` (the inputs break the
protocol: the extension disagrees with the content, the merge inputs do not
link), ``1`` failed (the content cannot be processed within the caps). On a
failure ``result.json`` carries ``{"status": "error", "error": <code>}``
from a closed set; nothing else ever describes a failure (the streams are
discarded).

Kinds:

* ``inspect`` — the format detection and, for a PDF, :func:`pdf.inspect`;
* ``parse`` — the parser selected by the extension; always writes the final
  no-OCR ``document.v1.json.gz``; when PDF pages carry no text it also
  writes ``document.partial.v1.json.gz`` (``partial``, no
  ``normalization_revision``) and lists them in ``result.json``'s
  ``ocr_pages``, so the broker takes the partial envelope only when OCR is
  enabled for the run;
* ``merge`` (amendment A2) — ``in.ocr-receipt.txt`` decoded strictly under
  the C-03 parsing rules without its signature (the sandbox has no gateway
  key and trusts nothing in it), ``in.ocr.json`` whose SHA-256 must equal
  the receipt's ``result_sha256`` and which must be ``JCS(OcrResult)``, and
  the partial envelope read and fully verified with the identity rebuilt
  from the manifest and the receipt; the OCR text fills the pages without a
  text layer, ``ocr_execution`` is copied from the receipt and
  ``normalization_revision`` uses ``ocr_config = ocr_options_hash``.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from doctools_m8 import __version__
from doctools_m8._jcs import canonicalize
from doctools_m8._jsonstream import (
    DecoderLimits,
    JsonStreamDecoder,
    JsonStreamError,
)
from doctools_m8.artifact import (
    DOCUMENT_FILENAME,
    ArtifactIdentity,
    ArtifactReadError,
    Envelope,
    EnvelopeHeader,
    OcrExecution,
    Producer,
    ReaderLimits,
    read_envelope,
    write_envelope,
)
from doctools_m8.models import Page, ParsedDocument
from doctools_m8.protocols import DocumentParser
from doctools_m8.revisions import (
    config_hash,
    document_sha256,
    normalization_revision,
    parse_revision,
)
from doctools_m8.sandbox.manifest import EnvelopeParams, ParentRef, media_type_of
from doctools_m8.sandbox.settings import Caps
from doctools_m8.sandbox.statuses import MERGE_INPUTS

if TYPE_CHECKING:  # pragma: no cover - the sandbox extra provides them
    from ai_sdk_m8.jobcontext import OcrReceiptPayload
    from ai_sdk_m8.schemas.ocr import OcrResult

__all__ = [
    "EXIT_FAILED",
    "EXIT_INPUT_INVALID",
    "EXIT_OK",
    "INPUT_INVALID_CODES",
    "PARTIAL_FILENAME",
    "RESULT_FILENAME",
    "ChildFailure",
    "Spec",
    "main",
    "run",
]

EXIT_OK: Final = 0
EXIT_FAILED: Final = 1
EXIT_INPUT_INVALID: Final = 3

RESULT_FILENAME: Final = "result.json"
PARTIAL_FILENAME: Final = "document.partial.v1.json.gz"
_IN: Final = "../in"
_PDF_MAGIC: Final = b"%PDF-"
_PDF_HEADER_WINDOW: Final = 1024
_RECEIPT_MAX_BYTES: Final = 4 * 1024
_SIGNATURE_BYTES: Final = 64
_STEP: Final = 1024 * 1024

INPUT_INVALID_CODES: Final = frozenset(
    {
        "format_mismatch",
        "identity_invalid",
        "receipt_invalid",
        "ocr_mismatch",
        "envelope_invalid",
        "parser_mismatch",
    }
)
"""Codes that end the invocation ``input_invalid``; every other one is ``failed``."""

_FAILURE_CODES: Final = INPUT_INVALID_CODES | {
    "encrypted",
    "malformed",
    "page_cap",
    "text_cap",
    "input_cap",
    "encoding",
    "not_a_file",
    "unsupported_media_type",
    "memory",
}


class Spec(BaseModel):
    """What the supervisor tells the child; built from the validated manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    kind: Literal["inspect", "parse", "merge"]
    inputs: tuple[str, ...]
    caps: Caps
    parent: ParentRef
    envelope: EnvelopeParams | None
    produced_at: str


class ChildFailure(Exception):
    """A closed error code for ``result.json``."""

    def __init__(self, code: str) -> None:
        if code not in _FAILURE_CODES:
            code = "malformed"
        super().__init__(code)
        self.code = code


def _input(name: str) -> str:
    return f"{_IN}/{name}"


def _read_capped(name: str, cap: int) -> bytes:
    fd = os.open(_input(name), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        data = b""
        while piece := os.read(fd, min(_STEP, cap + 1 - len(data))):
            data += piece
            if len(data) > cap:
                raise ChildFailure("input_cap")
        return data
    finally:
        os.close(fd)


def _sha256_of(name: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open(_input(name), "rb") as handle:
        while piece := handle.read(_STEP):
            size += len(piece)
            digest.update(piece)
    return size, digest.hexdigest()


def _is_pdf(name: str) -> bool:
    with open(_input(name), "rb") as handle:
        return _PDF_MAGIC in handle.read(_PDF_HEADER_WINDOW)


def _format(spec: Spec) -> tuple[str, str]:
    """``(input name, extension)``; the extension must agree with the content."""
    (name,) = spec.inputs
    extension = name.removeprefix("in.")
    if (extension == "pdf") != _is_pdf(name):
        raise ChildFailure("format_mismatch")
    return name, extension


def _write_result(body: Mapping[str, object]) -> None:
    with open(RESULT_FILENAME, "xb") as handle:
        handle.write(canonicalize(dict(body)))


# -- inspect ----------------------------------------------------------------


def _inspect(spec: Spec) -> dict[str, object]:
    name, extension = _format(spec)
    if extension == "pdf":
        from doctools_m8 import pdf

        info = pdf.inspect(
            _input(name),
            limits=pdf.InspectionLimits(
                max_pages=spec.caps.max_pages,
                max_render_pixels=spec.caps.max_render_pixels,
            ),
        )
        return {
            "format": extension,
            "media_type": media_type_of(name),
            "inspection": info.model_dump(mode="json"),
        }
    from doctools_m8.text import decode_text

    text, codec = decode_text(_read_capped(name, spec.caps.max_input_bytes))
    return {
        "format": extension,
        "media_type": media_type_of(name),
        "encoding": codec,
        "text_bytes": len(text.encode("utf-8")),
    }


# -- parse ------------------------------------------------------------------


def _parser_for(extension: str, caps: Caps) -> DocumentParser:
    if extension == "pdf":
        from doctools_m8.pdf import PdfiumParser, PdfLimits

        return PdfiumParser(
            PdfLimits(max_pages=caps.max_pages, max_text_bytes=caps.max_text_bytes)
        )
    from doctools_m8.text import PlainTextParser, TextLimits

    return PlainTextParser(
        TextLimits(
            max_input_bytes=caps.max_input_bytes, max_text_bytes=caps.max_text_bytes
        )
    )


def _producer(parser: DocumentParser) -> Producer:
    return Producer(
        doctools_version=__version__,
        parser=parser.name,
        parser_version=parser.version,
        config_hash=config_hash(parser.config),
    )


def _identity(spec: Spec, source_sha256: str, parse_rev: str) -> dict[str, object]:
    if spec.envelope is None:  # pragma: no cover - the manifest rules require it
        raise ChildFailure("identity_invalid")
    return {
        "object_id": spec.envelope.object_id,
        "run_id": spec.parent.id,
        "attempt": spec.parent.attempt,
        "source_sha256": source_sha256,
        "parse_revision": parse_rev,
    }


def _header(**fields: object) -> EnvelopeHeader:
    try:
        return EnvelopeHeader.model_validate(fields)
    except ValidationError:
        raise ChildFailure("identity_invalid") from None


def _write_document(
    filename: str, document: ParsedDocument, header: EnvelopeHeader
) -> None:
    with open(filename, "xb") as handle:
        write_envelope(document, handle, header=header)


def _parse(spec: Spec) -> dict[str, object]:
    name, extension = _format(spec)
    _, source_sha256 = _sha256_of(name)
    parser = _parser_for(extension, spec.caps)
    document = parser.parse(_input(name), media_type=media_type_of(name))
    parse_rev = parse_revision(
        source_sha256, parser.name, parser.version, parser.config
    )
    identity = _identity(spec, source_sha256, parse_rev)
    producer = _producer(parser)
    common = {**identity, "producer": producer, "produced_at": spec.produced_at}
    final = _header(
        **common,
        normalization_revision=normalization_revision(
            parse_rev, document_sha256(document)
        ),
        partial=False,
    )
    _write_document(DOCUMENT_FILENAME, document, final)
    ocr_pages = (
        [page.page_number for page in document.pages if not page.blocks]
        if extension == "pdf"
        else []
    )
    if ocr_pages:
        partial = _header(**common, normalization_revision=None, partial=True)
        _write_document(PARTIAL_FILENAME, document, partial)
    return {
        "format": extension,
        "parser": parser.name,
        "parser_version": parser.version,
        "parse_revision": parse_rev,
        "source_sha256": source_sha256,
        "pages": len(document.pages),
        "ocr_pages": ocr_pages,
    }


# -- merge ------------------------------------------------------------------


def _receipt(name: str) -> OcrReceiptPayload:
    """The OCR receipt's payload, decoded under C-03 without its signature."""
    from ai_sdk_m8.jobcontext import OcrReceiptPayload
    from ai_sdk_m8.signed import (
        SignedObjectError,
        b64url_decode,
        parse_strict,
    )
    from ai_sdk_m8.signed import (
        canonicalize as signed_canonicalize,
    )

    raw = _read_capped(name, _RECEIPT_MAX_BYTES)
    try:
        token = raw.decode("ascii")
        parts = token.split(".")
        if len(parts) != 2:
            raise ChildFailure("receipt_invalid")
        payload_jcs = b64url_decode(parts[0])
        if len(b64url_decode(parts[1])) != _SIGNATURE_BYTES:
            raise ChildFailure("receipt_invalid")
        body = parse_strict(payload_jcs)
        if signed_canonicalize(body) != payload_jcs:
            raise ChildFailure("receipt_invalid")
        return OcrReceiptPayload.model_validate(body)
    except (UnicodeDecodeError, SignedObjectError, ValidationError):
        raise ChildFailure("receipt_invalid") from None


def _ocr_result(name: str, caps: Caps, expected_sha256: str) -> OcrResult:
    from ai_sdk_m8.schemas.ocr import OcrResult

    data = _read_capped(name, caps.max_input_bytes)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ChildFailure("ocr_mismatch")
    limits = DecoderLimits(
        max_depth=16,
        max_string_bytes=caps.max_text_bytes,
        max_number_length=20,
        max_object_members=64,
        max_array_items=max(caps.max_pages, 1024),
        max_total_keys=max(64 * caps.max_pages, 4096),
        max_text_bytes=caps.max_text_bytes,
    )
    try:
        decoder = JsonStreamDecoder(limits)
        (value,) = decoder.feed(data) + decoder.close()
        if canonicalize(value) != data:
            raise ChildFailure("ocr_mismatch")
        return OcrResult.model_validate(value)
    except (JsonStreamError, ValidationError, ValueError):
        raise ChildFailure("ocr_mismatch") from None


def _apply_ocr(
    document: ParsedDocument, ocr: OcrResult
) -> tuple[ParsedDocument, list[int]]:
    """Fill each page without text from its OCR page; return the pages filled."""
    from doctools_m8.pdf import split_blocks

    pages = list(document.pages)
    filled: list[int] = []
    for ocr_page in ocr.pages:
        number = ocr_page.index + 1
        if number > len(pages):
            raise ChildFailure("ocr_mismatch")
        page = pages[number - 1]
        if page.blocks:
            continue
        blocks = [
            block.model_copy(update={"source": "ocr"})
            for block in split_blocks(ocr_page.markdown, number)
        ]
        pages[number - 1] = Page.model_validate(
            {
                **page.model_dump(),
                "ocr": True,
                "blocks": [b.model_dump() for b in blocks],
            }
        )
        filled.append(number)
    merged = ParsedDocument.model_validate(
        {**document.model_dump(), "pages": [p.model_dump() for p in pages]}
    )
    return merged, filled


def _read_partial(
    spec: Spec, name: str, identity: dict[str, object], producer: Producer
) -> Envelope:
    """The partial envelope of the same source, parse and producer, or a failure."""
    size, sha256 = _sha256_of(name)
    try:
        expected = ArtifactIdentity.model_validate(
            {**identity, "normalization_revision": None}
        )
        with open(_input(name), "rb") as handle:
            envelope = read_envelope(
                handle,
                expected_size=size,
                expected_sha256=sha256,
                limits=ReaderLimits(
                    max_compressed_bytes=spec.caps.max_input_bytes,
                    max_text_bytes=spec.caps.max_text_bytes,
                    max_pages=spec.caps.max_pages,
                ),
                expected_identity=expected,
            )
    except (ArtifactReadError, ValidationError):
        raise ChildFailure("envelope_invalid") from None
    if not envelope.partial or envelope.ocr_execution is not None:
        raise ChildFailure("envelope_invalid")
    if envelope.producer != producer:
        raise ChildFailure("parser_mismatch")
    return envelope


def _merge(spec: Spec) -> dict[str, object]:
    from doctools_m8.pdf import PdfiumParser

    partial_name, ocr_name, receipt_name = MERGE_INPUTS
    receipt = _receipt(receipt_name)
    ocr = _ocr_result(ocr_name, spec.caps, receipt.result_sha256)
    source_sha256 = receipt.input_sha256
    parser = PdfiumParser()
    parse_rev = parse_revision(
        source_sha256, parser.name, parser.version, parser.config
    )
    identity = _identity(spec, source_sha256, parse_rev)
    envelope = _read_partial(spec, partial_name, identity, _producer(parser))
    merged, filled = _apply_ocr(envelope.document, ocr)
    execution = OcrExecution(
        profile_key=receipt.profile_key,
        execution_identity=receipt.execution_identity,
        ocr_options_hash=receipt.ocr_options_hash,
        execution_id=receipt.execution_id,
    )
    missing = [p.page_number for p in merged.pages if not p.blocks and not p.ocr]
    header = _header(
        **identity,
        producer=envelope.producer,
        produced_at=spec.produced_at,
        ocr_execution=execution,
        normalization_revision=normalization_revision(
            parse_rev,
            document_sha256(merged),
            ocr_profile_key=execution.profile_key,
            ocr_execution=execution.execution_identity,
            ocr_config=execution.ocr_options_hash,
        ),
        partial=bool(missing),
    )
    _write_document(DOCUMENT_FILENAME, merged, header)
    return {
        "parse_revision": parse_rev,
        "source_sha256": source_sha256,
        "ocr_pages": filled,
        "missing_pages": missing,
        "execution_id": execution.execution_id,
    }


_RUNNERS: Final[Mapping[str, Callable[[Spec], dict[str, object]]]] = {
    "inspect": _inspect,
    "parse": _parse,
    "merge": _merge,
}


def _code_of(exc: BaseException) -> str:
    if isinstance(exc, ChildFailure):
        return exc.code
    if isinstance(exc, MemoryError):
        return "memory"
    code = getattr(exc, "code", None)
    return code if isinstance(code, str) else "malformed"


def run(spec: Spec) -> int:
    """Run ``spec`` in the cwd; write ``result.json``; return the exit code."""
    try:
        body = _RUNNERS[spec.kind](spec)
    except (ChildFailure, MemoryError, ValueError, OSError) as exc:
        code = ChildFailure(_code_of(exc)).code
        _write_result({"v": 1, "kind": spec.kind, "status": "error", "error": code})
        return EXIT_INPUT_INVALID if code in INPUT_INVALID_CODES else EXIT_FAILED
    _write_result({"v": 1, "kind": spec.kind, "status": "ok", **body})
    return EXIT_OK


def main(argv: list[str]) -> int:
    """Entry point: argv[1] is the spec as JSON."""
    if len(argv) != 2:
        return EXIT_FAILED
    try:
        spec = Spec.model_validate_json(argv[1], strict=False)
    except ValidationError:
        return EXIT_FAILED
    return run(spec)


if __name__ == "__main__":  # pragma: no cover - the child process entry point
    sys.exit(main(sys.argv))
