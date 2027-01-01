"""
The sandbox child, run in-process with its cwd a private ``out/``.

The privileged suite runs the same code as a real child under the attempt
uid, the rlimits and the filter; here each kind and each closed error code
is driven directly.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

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
from doctools_m8.sandbox.statuses import MERGE_INPUTS
from tests.pdf_factory import make_pdf
from tests.sandbox_support import SMALL_CAPS

FIXTURES = Path(__file__).parent / "fixtures"
PARENT = {"type": "run", "id": "run-1", "attempt": 1}
PRODUCED_AT = "2026-12-03T10:00:00Z"
PARTIAL_IN, OCR_IN = MERGE_INPUTS
EXECUTION = {
    "profile_key": "ocr-default",
    "execution_identity": "d" * 32,
    "ocr_options_hash": "c" * 64,
    "execution_id": "12345678-1234-4234-8234-123456789abc",
}
PARAMS: dict[str, Any] = {
    "inspect": None,
    "parse": {"object_id": "obj-1", "ocr_enabled": True},
    "merge": {"ocr_execution": EXECUTION},
}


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
        "params": PARAMS[kind],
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


def test_parse_with_ocr_writes_only_the_partial_envelope(box: Path) -> None:
    pdf = scanned_pdf(box)
    assert run(spec("parse", "in.pdf")) == EXIT_OK
    body = result(box)
    assert body["ocr_pages"] == [1, 2] and body["pages"] == 2  # A3: every page
    assert body["source_sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert sorted(os.listdir(box / "out")) == [PARTIAL_FILENAME, RESULT_FILENAME]
    partial = envelope_of(box / "out" / PARTIAL_FILENAME)
    assert partial["partial"] is True and partial["normalization_revision"] is None
    assert partial["ocr_execution"] is None
    assert (partial["object_id"], partial["run_id"]) == ("obj-1", "run-1")
    assert partial["parse_revision"] == body["parse_revision"]


def test_parse_without_ocr_writes_only_the_final_envelope(box: Path) -> None:
    scanned_pdf(box)
    child = spec("parse", "in.pdf", params={"object_id": "obj-1", "ocr_enabled": False})
    assert run(child) == EXIT_OK
    # A3: without OCR nothing changes; the pages without a text layer are
    # reported, never sent.
    assert result(box)["ocr_pages"] == [2]
    assert sorted(os.listdir(box / "out")) == [DOCUMENT_FILENAME, RESULT_FILENAME]
    final = envelope_of(box / "out" / DOCUMENT_FILENAME)
    assert final["partial"] is False and final["normalization_revision"]
    assert final["document"]["pages"][1]["blocks"] == []


def test_parse_a_text_pdf_with_ocr_writes_only_the_partial(box: Path) -> None:
    """A3: a PDF whose pages all carry a text layer takes the OCR path too."""
    make_pdf(box / "in" / "in.pdf", [[("Only text", 12)]])
    assert run(spec("parse", "in.pdf")) == EXIT_OK
    assert result(box)["ocr_pages"] == [1]
    assert sorted(os.listdir(box / "out")) == [PARTIAL_FILENAME, RESULT_FILENAME]


def test_parse_a_text_pdf_without_ocr_writes_only_the_final(box: Path) -> None:
    make_pdf(box / "in" / "in.pdf", [[("Only text", 12)]])
    child = spec("parse", "in.pdf", params={"object_id": "obj-1", "ocr_enabled": False})
    assert run(child) == EXIT_OK
    assert result(box)["ocr_pages"] == []
    assert sorted(os.listdir(box / "out")) == [DOCUMENT_FILENAME, RESULT_FILENAME]


def test_parse_a_text(box: Path) -> None:
    (box / "in" / "in.json").write_bytes(b'{"a": 1}\n')
    assert run(spec("parse", "in.json")) == EXIT_OK
    body = result(box)
    assert body["parser"] == "plaintext" and body["ocr_pages"] == []
    assert sorted(os.listdir(box / "out")) == [DOCUMENT_FILENAME, RESULT_FILENAME]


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


def ocr_of(*indexes: int) -> bytes:
    """``JCS(OcrResult)`` with one page per zero-based index."""
    pages = [
        {"index": i, "width_px": 612, "height_px": 792, "markdown": f"# Page {i + 1}"}
        for i in indexes
    ]
    return canonicalize({"pages": pages})


class Merge:
    """A parsed PDF ready to merge: the inputs are rewritten per test."""

    def __init__(self, box: Path, layout: list[Any]) -> None:
        self.box = box
        pdf = make_pdf(box / "in" / "in.pdf", layout)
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
        self.write(ocr=ocr_of(*range(len(self.document.pages))), partial=self.partial)

    def write(self, *, ocr: bytes | None = None, partial: bytes | None = None) -> None:
        if ocr is not None:
            (self.box / "in" / OCR_IN).write_bytes(ocr)
        if partial is not None:
            (self.box / "in" / PARTIAL_IN).write_bytes(partial)

    def envelope(self, document: ParsedDocument | None = None, **changes: Any) -> bytes:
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
                document or self.document,
                handle,
                header=EnvelopeHeader.model_validate(fields),
            )
        return path.read_bytes()


def merge_spec(**changes: Any) -> Spec:
    return spec("merge", *MERGE_INPUTS, **changes)


@pytest.fixture
def merge(box: Path) -> Merge:
    return Merge(box, [[("Title", 20), ("Body text here", 10)], "scan"])


def test_merge_replaces_every_page_and_carries_the_identity(
    box: Path, merge: Merge
) -> None:
    assert run(merge_spec()) == EXIT_OK
    body = result(box)
    assert body["ocr_pages"] == [1, 2] and body["missing_pages"] == []
    assert body["source_sha256"] == merge.source_sha256
    final = envelope_of(box / "out" / DOCUMENT_FILENAME)
    assert final["partial"] is False and final["normalization_revision"]
    assert final["ocr_execution"] == OcrExecution(**EXECUTION).model_dump(mode="json")
    for key in ("object_id", "run_id", "attempt", "source_sha256", "parse_revision"):
        assert final[key] == merge.header[key], key
    assert final["producer"] == merge.header["producer"]
    # A3: the text page's text layer is replaced, not kept beside the OCR.
    for page in final["document"]["pages"]:
        assert page["ocr"] is True
        assert {b["source"] for b in page["blocks"]} == {"ocr"}
    assert final["counts"]["ocr_pages"] == 2


def test_a_text_only_pdf_ends_with_only_ocr_blocks(box: Path) -> None:
    """A3 acceptance: a text-only PDF with OCR holds only OCR blocks."""
    merge = Merge(box, [[("Title", 20), ("Body text here", 10)], [("Two", 12)]])
    assert [p.ocr for p in merge.document.pages] == [False, False]
    assert all(p.blocks for p in merge.document.pages)  # both had a text layer
    assert run(merge_spec()) == EXIT_OK
    final = envelope_of(box / "out" / DOCUMENT_FILENAME)
    assert final["partial"] is False
    blocks = [b for page in final["document"]["pages"] for b in page["blocks"]]
    assert blocks and {b["source"] for b in blocks} == {"ocr"}
    assert [b["text"] for b in blocks] == ["# Page 1", "# Page 2"]


def test_blank_ocr_on_a_text_page_keeps_its_text_and_stays_partial(
    box: Path,
) -> None:
    """A returned page with blank Markdown never erases its text layer."""
    merge = Merge(box, [[("Title", 20)], "scan"])
    blank = [
        {"index": i, "width_px": 612, "height_px": 792, "markdown": " \n"}
        for i in (0, 1)
    ]
    merge.write(ocr=canonicalize({"pages": blank}))
    assert run(merge_spec()) == EXIT_OK
    body = result(box)
    assert body["ocr_pages"] == [2] and body["missing_pages"] == [1]
    final = envelope_of(box / "out" / DOCUMENT_FILENAME)
    assert final["partial"] is True
    pages = final["document"]["pages"]
    assert pages[0] == merge.header["document"]["pages"][0]
    assert pages[1]["ocr"] is True and pages[1]["blocks"] == []


def test_a_planned_page_the_gateway_did_not_return_stays_partial(box: Path) -> None:
    """A3 rule 3: a mixed PDF's unreturned text page keeps its text layer."""
    merge = Merge(box, [[("Title", 20)], "scan", [("Last words", 12)]])
    merge.write(ocr=ocr_of(1))  # the gateway returned page 2 of [1, 2, 3]
    assert run(merge_spec()) == EXIT_OK
    body = result(box)
    assert body["ocr_pages"] == [2] and body["missing_pages"] == [1, 3]
    final = envelope_of(box / "out" / DOCUMENT_FILENAME)
    assert final["partial"] is True and final["normalization_revision"]
    assert final["ocr_execution"]["profile_key"] == "ocr-default"
    pages = final["document"]["pages"]
    assert pages[0] == merge.header["document"]["pages"][0]
    assert pages[2] == merge.header["document"]["pages"][2]
    assert pages[2]["ocr"] is False and pages[2]["blocks"][0]["text"] == "Last words"
    assert {b["source"] for b in pages[2]["blocks"]} == {"text_layer"}
    assert pages[1]["ocr"] is True
    assert merge.header["source_sha256"] == merge.source_sha256


def test_a_partial_from_another_parser_build_merges(box: Path, merge: Merge) -> None:
    producer = dict(merge.header["producer"], parser_version="0.0.0-other")
    merge.write(partial=merge.envelope(producer=producer))
    assert run(merge_spec()) == EXIT_OK  # no re-parse: the producer is carried
    assert envelope_of(box / "out" / DOCUMENT_FILENAME)["producer"] == producer


def _merge_into(box: Path, name: str, child: Spec) -> bytes:
    out = box / name
    out.mkdir()
    cwd = os.getcwd()
    os.chdir(out)
    try:
        assert run(child) == EXIT_OK
    finally:
        os.chdir(cwd)
    return (out / DOCUMENT_FILENAME).read_bytes()


def test_the_merge_envelope_is_byte_identical_for_the_same_inputs(
    box: Path, merge: Merge
) -> None:
    """T50: inputs + the manifest's ``produced_at`` fix the envelope's bytes."""
    first = _merge_into(box, "first", merge_spec())
    assert _merge_into(box, "second", merge_spec()) == first
    later = merge_spec(produced_at="2026-12-04T10:00:00Z")
    other = _merge_into(box, "later", later)
    assert other != first
    assert envelope_of(box / "later" / DOCUMENT_FILENAME)["produced_at"] == (
        "2026-12-04T10:00:00Z"
    )


@pytest.mark.parametrize(
    "ocr",
    [
        pytest.param(json.dumps(json.loads(ocr_of(1))).encode(), id="spaces"),
        pytest.param(ocr_of(1) + b"\n", id="a-trailing-newline"),
        pytest.param(b" " + ocr_of(1), id="leading-space"),
        pytest.param(
            json.dumps(json.loads(ocr_of(1)), indent=1).encode(), id="indented"
        ),
        pytest.param(ocr_of(1).replace(b'"pages"', b'"\\u0070ages"'), id="escaped"),
        pytest.param(ocr_of(1).replace(b'"index":1', b'"index":1.0'), id="a-float"),
        pytest.param(
            ocr_of(1).replace(
                b'{"height_px":792,"index":1', b'{"index":1,"height_px":792'
            ),
            id="unsorted-keys",
        ),
        pytest.param(ocr_of(1) + ocr_of(1), id="two-values"),
    ],
)
def test_ocr_json_in_any_other_byte_form_is_refused(
    box: Path, merge: Merge, ocr: bytes
) -> None:
    """T50: ``in.ocr.json`` is consumed as exactly ``JCS(OcrResult)``."""
    assert ocr != ocr_of(1)
    merge.write(ocr=ocr)
    failed(box, "ocr_mismatch", EXIT_INPUT_INVALID, merge_spec())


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
                        {"index": -1, "width_px": 1, "height_px": 1, "markdown": "a"}
                    ]
                }
            ),
            id="before-the-first-page",
        ),
        pytest.param(ocr_of(1, 7), id="a-page-beyond-the-document"),
    ],
)
def test_an_ocr_result_outside_the_plan(box: Path, merge: Merge, ocr: bytes) -> None:
    merge.write(ocr=ocr)
    failed(box, "ocr_mismatch", EXIT_INPUT_INVALID, merge_spec())


def test_an_oversized_ocr_result(box: Path, merge: Merge) -> None:
    cap = len(merge.partial)
    page = {"index": 1, "width_px": 1, "height_px": 1, "markdown": "x" * cap}
    merge.write(ocr=canonicalize({"pages": [page]}))
    child = merge_spec(caps=dict(SMALL_CAPS, max_input_bytes=cap))
    failed(box, "input_cap", EXIT_FAILED, child)


@pytest.mark.parametrize(
    "parent",
    [
        pytest.param({"type": "run", "id": "run-2", "attempt": 1}, id="another-run"),
        pytest.param(
            {"type": "run", "id": "run-1", "attempt": 2}, id="another-attempt"
        ),
    ],
)
def test_a_partial_of_another_run_attempt(
    box: Path, merge: Merge, parent: dict[str, Any]
) -> None:
    failed(box, "identity_invalid", EXIT_INPUT_INVALID, merge_spec(parent=parent))


def test_a_corrupt_partial(box: Path, merge: Merge) -> None:
    merge.write(partial=merge.partial[:-8])
    failed(box, "envelope_invalid", EXIT_INPUT_INVALID, merge_spec())


def _already_ocr(merge: Merge) -> ParsedDocument:
    pages = [page.model_dump() for page in merge.document.pages]
    pages[1]["ocr"] = True
    return ParsedDocument.model_validate(
        {**merge.document.model_dump(), "pages": pages}
    )


@pytest.mark.parametrize(
    "crafted",
    [
        pytest.param(lambda m: m.envelope(partial=False), id="not-partial"),
        pytest.param(
            lambda m: m.envelope(ocr_execution=OcrExecution(**EXECUTION)),
            id="already-merged",
        ),
        pytest.param(
            lambda m: m.envelope(normalization_revision="e" * 32), id="normalized"
        ),
        pytest.param(lambda m: m.envelope(_already_ocr(m)), id="an-ocr-page"),
    ],
)
def test_only_an_unmerged_partial_merges(box: Path, merge: Merge, crafted: Any) -> None:
    merge.write(partial=crafted(merge))
    failed(box, "envelope_invalid", EXIT_INPUT_INVALID, merge_spec())


# -- main ------------------------------------------------------------------------


def test_main_takes_exactly_one_spec(box: Path) -> None:
    assert main(["child"]) == EXIT_FAILED
    assert main(["child", "{}"]) == EXIT_FAILED
    (box / "in" / "in.txt").write_bytes(b"ok\n")
    assert main(["child", spec("inspect", "in.txt").model_dump_json()]) == EXIT_OK
