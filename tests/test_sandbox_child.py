"""
The sandbox child, run in-process with its cwd a private ``out/``.

The privileged suite runs the same code as a real child under the attempt
uid, the rlimits and the filter; here each kind and each closed error code
is driven directly.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from ai_sdk_m8.signed import (
    Domain,
    derive_kid,
    generate_seed,
    public_key_from_seed,
    sign_object,
)

from doctools_m8._jcs import canonicalize
from doctools_m8.artifact import (
    DOCUMENT_FILENAME,
    EnvelopeHeader,
    OcrExecution,
    write_envelope,
)
from doctools_m8.models import ParsedDocument
from doctools_m8.sandbox import _child
from doctools_m8.sandbox._child import (
    EXIT_FAILED,
    EXIT_INPUT_INVALID,
    EXIT_OK,
    PARTIAL_FILENAME,
    RESULT_FILENAME,
    ChildFailure,
    Spec,
    main,
    run,
)
from doctools_m8.sandbox.manifest import EnvelopeParams
from doctools_m8.sandbox.statuses import MERGE_INPUTS
from tests.pdf_factory import make_pdf
from tests.sandbox_support import SMALL_CAPS

FIXTURES = Path(__file__).parent / "fixtures"
PARENT = {"type": "run", "id": "run-1", "attempt": 1}
PRODUCED_AT = "2026-12-03T10:00:00Z"
PARTIAL_IN, OCR_IN, RECEIPT_IN = MERGE_INPUTS


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path / "out")
    return tmp_path


def spec(kind: str, *inputs: str, **changes: Any) -> Spec:
    fields: dict[str, Any] = {
        "kind": kind,
        "inputs": list(inputs),
        "caps": dict(SMALL_CAPS),
        "parent": PARENT,
        "envelope": None if kind == "inspect" else {"object_id": "obj-1"},
        "produced_at": PRODUCED_AT,
    }
    fields.update(changes)
    return Spec.model_validate_json(json.dumps(fields), strict=False)


def result(box: Path) -> dict[str, Any]:
    return json.loads((box / "out" / RESULT_FILENAME).read_bytes())


def envelope_of(path: Path) -> dict[str, Any]:
    return json.loads(gzip.decompress(path.read_bytes()))


def scanned_pdf(box: Path) -> Path:
    return make_pdf(
        box / "in" / "in.pdf", [[("Title", 20), ("Body text here", 10)], "scan"]
    )


def failed(box: Path, code: str, exit_code: int, child: Spec) -> None:
    assert run(child) == exit_code
    assert result(box) == {"v": 1, "kind": child.kind, "status": "error", "error": code}


# -- inspect ---------------------------------------------------------------------


def test_inspect_a_pdf(box: Path) -> None:
    scanned_pdf(box)
    assert run(spec("inspect", "in.pdf")) == EXIT_OK
    body = result(box)
    assert body["status"] == "ok" and body["media_type"] == "application/pdf"
    assert body["inspection"]["page_count"] == 2


def test_inspect_a_text(box: Path) -> None:
    (box / "in" / "in.csv").write_bytes(b"\xef\xbb\xbfa,b\n")
    assert run(spec("inspect", "in.csv")) == EXIT_OK
    body = result(box)
    assert (body["encoding"], body["text_bytes"], body["media_type"]) == (
        "utf-8-sig",
        4,
        "text/csv",
    )


@pytest.mark.parametrize(
    ("name", "content"),
    [("in.txt", b"%PDF-1.7\n"), ("in.pdf", b"plain words")],
)
def test_the_extension_must_agree_with_the_content(
    box: Path, name: str, content: bytes
) -> None:
    (box / "in" / name).write_bytes(content)
    failed(box, "format_mismatch", EXIT_INPUT_INVALID, spec("inspect", name))


def test_a_text_past_its_cap(box: Path) -> None:
    (box / "in" / "in.txt").write_bytes(b"x" * 101)
    child = spec("inspect", "in.txt", caps=dict(SMALL_CAPS, max_input_bytes=100))
    failed(box, "input_cap", EXIT_FAILED, child)


def test_an_encrypted_pdf(box: Path) -> None:
    (box / "in" / "in.pdf").write_bytes(
        (FIXTURES / "encrypted-user-password.pdf").read_bytes()
    )
    failed(box, "encrypted", EXIT_FAILED, spec("inspect", "in.pdf"))


def test_a_missing_input_is_malformed(box: Path) -> None:
    failed(box, "malformed", EXIT_FAILED, spec("inspect", "in.txt"))


def test_memory_exhaustion_has_its_code(
    box: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exhausted(child: Spec) -> dict[str, object]:
        raise MemoryError

    monkeypatch.setitem(_child._RUNNERS, "inspect", exhausted)  # type: ignore[arg-type]
    failed(box, "memory", EXIT_FAILED, spec("inspect", "in.txt"))


def test_an_unknown_code_never_escapes(
    box: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Odd(ValueError):
        code = "/etc/passwd leaked"

    def odd(child: Spec) -> dict[str, object]:
        raise Odd

    monkeypatch.setitem(_child._RUNNERS, "inspect", odd)  # type: ignore[arg-type]
    failed(box, "malformed", EXIT_FAILED, spec("inspect", "in.txt"))
    assert ChildFailure("anything").code == "malformed"


# -- parse -----------------------------------------------------------------------


def test_parse_a_pdf_with_a_scanned_page_writes_both_envelopes(box: Path) -> None:
    pdf = scanned_pdf(box)
    assert run(spec("parse", "in.pdf")) == EXIT_OK
    body = result(box)
    assert body["ocr_pages"] == [2] and body["pages"] == 2
    assert body["source_sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert sorted(os.listdir(box / "out")) == [
        PARTIAL_FILENAME,
        DOCUMENT_FILENAME,
        RESULT_FILENAME,
    ]
    final = envelope_of(box / "out" / DOCUMENT_FILENAME)
    partial = envelope_of(box / "out" / PARTIAL_FILENAME)
    assert final["partial"] is False and final["normalization_revision"]
    assert partial["partial"] is True and partial["normalization_revision"] is None
    assert final["object_id"] == "obj-1" and final["run_id"] == "run-1"
    assert (
        final["parse_revision"] == partial["parse_revision"] == body["parse_revision"]
    )


def test_parse_a_text_pdf_writes_only_the_final(box: Path) -> None:
    make_pdf(box / "in" / "in.pdf", [[("Only text", 12)]])
    assert run(spec("parse", "in.pdf")) == EXIT_OK
    assert result(box)["ocr_pages"] == []
    assert sorted(os.listdir(box / "out")) == [DOCUMENT_FILENAME, RESULT_FILENAME]


def test_parse_a_text(box: Path) -> None:
    (box / "in" / "in.json").write_bytes(b'{"a": 1}\n')
    assert run(spec("parse", "in.json")) == EXIT_OK
    body = result(box)
    assert body["parser"] == "plaintext" and body["ocr_pages"] == []


def test_a_bad_identity_is_input_invalid(box: Path) -> None:
    (box / "in" / "in.txt").write_bytes(b"words\n")
    child = spec("parse", "in.txt", produced_at="yesterday")
    failed(box, "identity_invalid", EXIT_INPUT_INVALID, child)
    assert sorted(os.listdir(box / "out")) == [RESULT_FILENAME]


def test_a_text_over_the_text_cap(box: Path) -> None:
    (box / "in" / "in.txt").write_bytes(b"y" * 200)
    child = spec("parse", "in.txt", caps=dict(SMALL_CAPS, max_text_bytes=100))
    failed(box, "text_cap", EXIT_FAILED, child)


# -- merge -----------------------------------------------------------------------

SEED = generate_seed()
KID = derive_kid(public_key_from_seed(SEED))
OCR = {
    "pages": [
        {
            "index": 1,
            "width_px": 612,
            "height_px": 792,
            "markdown": "# Scanned\n\nOCR text here",
        }
    ]
}


def receipt_payload(
    source_sha256: str, ocr_bytes: bytes, **changes: Any
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "v": 1,
        "typ": "m8.ai.ocr-receipt.v1",
        "kid": KID,
        "iss": "ai-gateway/12345678-1234-4234-8234-123456789012",
        "execution_id": "12345678-1234-4234-8234-123456789abc",
        "capability": "ocr",
        "job_ref": "run-1",
        "attempt": 1,
        "azp": "media-service",
        "profile_key": "ocr-default",
        "input_sha256": source_sha256,
        "ocr_options_hash": "c" * 64,
        "execution_identity": "d" * 32,
        "result_sha256": hashlib.sha256(ocr_bytes).hexdigest(),
        "produced_at": 1,
    }
    payload.update(changes)
    return payload


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class Merge:
    """A parsed PDF ready to merge: the inputs are rewritten per test."""

    def __init__(self, box: Path) -> None:
        self.box = box
        pdf = scanned_pdf(box)
        self.source_sha256 = hashlib.sha256(pdf.read_bytes()).hexdigest()
        parse_out = box / "parse-out"
        parse_out.mkdir()
        cwd = os.getcwd()
        os.chdir(parse_out)
        try:
            assert run(spec("parse", "in.pdf")) == EXIT_OK
        finally:
            os.chdir(cwd)
        self.partial = (parse_out / PARTIAL_FILENAME).read_bytes()
        self.header = envelope_of(parse_out / PARTIAL_FILENAME)
        self.document = ParsedDocument.model_validate(self.header["document"])
        os.unlink(pdf)
        self.write(ocr=canonicalize(OCR))

    def write(
        self,
        *,
        ocr: bytes | None = None,
        receipt: str | bytes | None = None,
        partial: bytes | None = None,
        **receipt_changes: Any,
    ) -> None:
        inbox = self.box / "in"
        if ocr is not None:
            (inbox / OCR_IN).write_bytes(ocr)
        ocr_bytes = (inbox / OCR_IN).read_bytes()
        if receipt is None:
            payload = receipt_payload(self.source_sha256, ocr_bytes, **receipt_changes)
            receipt = sign_object(payload, domain=Domain.OCR_RECEIPT, seed=SEED)
        (inbox / RECEIPT_IN).write_bytes(
            receipt.encode() if isinstance(receipt, str) else receipt
        )
        (inbox / PARTIAL_IN).write_bytes(self.partial if partial is None else partial)

    def envelope(self, **changes: Any) -> bytes:
        fields = {
            key: self.header[key]
            for key in (
                "object_id",
                "run_id",
                "attempt",
                "source_sha256",
                "parse_revision",
                "normalization_revision",
                "producer",
                "produced_at",
                "partial",
            )
        }
        fields.update(changes)
        path = self.box / "crafted.gz"
        with open(path, "wb") as handle:
            write_envelope(
                self.document, handle, header=EnvelopeHeader.model_validate(fields)
            )
        return path.read_bytes()


def merge_spec(**changes: Any) -> Spec:
    return spec("merge", *MERGE_INPUTS, **changes)


@pytest.fixture
def merge(box: Path) -> Merge:
    return Merge(box)


def test_merge_fills_the_scanned_page(box: Path, merge: Merge) -> None:
    assert run(merge_spec()) == EXIT_OK
    body = result(box)
    assert body["ocr_pages"] == [2] and body["missing_pages"] == []
    assert body["source_sha256"] == merge.source_sha256
    assert body["execution_id"] == "12345678-1234-4234-8234-123456789abc"
    final = envelope_of(box / "out" / DOCUMENT_FILENAME)
    assert final["partial"] is False and final["normalization_revision"]
    assert final["ocr_execution"] == OcrExecution(
        profile_key="ocr-default",
        execution_identity="d" * 32,
        ocr_options_hash="c" * 64,
        execution_id="12345678-1234-4234-8234-123456789abc",
    ).model_dump(mode="json")
    page = final["document"]["pages"][1]
    assert page["ocr"] is True and {b["source"] for b in page["blocks"]} == {"ocr"}
    assert final["document"]["pages"][0]["ocr"] is False


def test_an_ocr_page_with_text_is_kept_and_a_missing_one_stays_partial(
    box: Path, merge: Merge
) -> None:
    ocr = {
        "pages": [{"index": 0, "width_px": 1, "height_px": 1, "markdown": "ignored"}]
    }
    merge.write(ocr=canonicalize(ocr))
    assert run(merge_spec()) == EXIT_OK
    body = result(box)
    assert body["ocr_pages"] == [] and body["missing_pages"] == [2]
    final = envelope_of(box / "out" / DOCUMENT_FILENAME)
    assert (
        final["partial"] is True
        and final["ocr_execution"]["profile_key"] == "ocr-default"
    )


RECEIPT_INVALID = [
    pytest.param(b"\xff\xfe", id="not-ascii"),
    pytest.param(b"a.b.c", id="three-parts"),
    pytest.param(b"!!!." + b64(bytes(64)).encode(), id="bad-base64"),
    pytest.param(
        (b64(b'{"v":1}') + "." + b64(bytes(63))).encode(), id="short-signature"
    ),
    pytest.param(
        (b64(b'{ "v":1}') + "." + b64(bytes(64))).encode(), id="not-canonical"
    ),
    pytest.param((b64(b'{"v":1}') + "." + b64(bytes(64))).encode(), id="not-a-receipt"),
    pytest.param(b"x" * 5000, id="oversized"),
]


@pytest.mark.parametrize("token", RECEIPT_INVALID)
def test_a_bad_receipt_is_input_invalid(box: Path, merge: Merge, token: bytes) -> None:
    merge.write(receipt=token)
    code = "input_cap" if len(token) > 4096 else "receipt_invalid"
    exit_code = EXIT_FAILED if code == "input_cap" else EXIT_INPUT_INVALID
    failed(box, code, exit_code, merge_spec())


def test_the_receipt_signature_is_not_checked(box: Path, merge: Merge) -> None:
    payload = receipt_payload(merge.source_sha256, (box / "in" / OCR_IN).read_bytes())
    merge.write(receipt=b64(canonicalize(payload)) + "." + b64(bytes(64)))
    assert (
        run(merge_spec()) == EXIT_OK
    )  # the broker verifies it; the sandbox has no key


@pytest.mark.parametrize(
    "ocr",
    [
        pytest.param(b'{"pages": []}', id="not-jcs"),
        pytest.param(b'{"pages":[', id="truncated"),
        pytest.param(canonicalize({"pages": "no"}), id="not-a-result"),
        pytest.param(
            canonicalize(
                {
                    "pages": [
                        {"index": 7, "width_px": 1, "height_px": 1, "markdown": "x"}
                    ]
                }
            ),
            id="page-beyond-the-document",
        ),
    ],
)
def test_an_ocr_result_that_does_not_match(box: Path, merge: Merge, ocr: bytes) -> None:
    merge.write(ocr=ocr)  # the receipt names these bytes
    failed(box, "ocr_mismatch", EXIT_INPUT_INVALID, merge_spec())


def test_an_ocr_result_other_than_the_receipt_names(box: Path, merge: Merge) -> None:
    merge.write(result_sha256="0" * 64)
    failed(box, "ocr_mismatch", EXIT_INPUT_INVALID, merge_spec())


def test_a_partial_for_another_object(box: Path, merge: Merge) -> None:
    failed(
        box,
        "envelope_invalid",
        EXIT_INPUT_INVALID,
        merge_spec(envelope={"object_id": "obj-2"}),
    )


def test_a_receipt_for_another_source(box: Path, merge: Merge) -> None:
    merge.write(input_sha256="e" * 64)
    failed(box, "envelope_invalid", EXIT_INPUT_INVALID, merge_spec())


def test_an_identity_the_artifact_model_refuses(box: Path, merge: Merge) -> None:
    child = merge_spec().model_copy(
        update={"envelope": EnvelopeParams.model_construct(object_id="not an id")}
    )
    failed(box, "envelope_invalid", EXIT_INPUT_INVALID, child)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"partial": False}, id="not-partial"),
        pytest.param(
            {
                "ocr_execution": OcrExecution(
                    profile_key="p",
                    execution_identity="d" * 32,
                    ocr_options_hash="c" * 64,
                    execution_id="12345678-1234-4234-8234-123456789abc",
                )
            },
            id="already-merged",
        ),
    ],
)
def test_only_an_unmerged_partial_merges(
    box: Path, merge: Merge, changes: dict[str, Any]
) -> None:
    merge.write(partial=merge.envelope(**changes))
    failed(box, "envelope_invalid", EXIT_INPUT_INVALID, merge_spec())


def test_a_partial_from_another_parser_build(box: Path, merge: Merge) -> None:
    producer = dict(merge.header["producer"], parser_version="0.0.0-other")
    merge.write(partial=merge.envelope(producer=producer))
    failed(box, "parser_mismatch", EXIT_INPUT_INVALID, merge_spec())


# -- main ------------------------------------------------------------------------


def test_main_takes_exactly_one_spec(box: Path) -> None:
    assert main(["child"]) == EXIT_FAILED
    assert main(["child", "{}"]) == EXIT_FAILED
    (box / "in" / "in.txt").write_bytes(b"ok\n")
    assert main(["child", spec("inspect", "in.txt").model_dump_json()]) == EXIT_OK
