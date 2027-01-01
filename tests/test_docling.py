"""
The ``[docling]`` extra's ``DoclingParser`` (T65).

Runs in the isolated Docling image only (``tests/docker/docling.Dockerfile``,
CI job ``docling``), under ``docker run --network none``. The core suite
skips this module: Docling is not installed there. In the image
``DOCTOOLS_DOCLING_REQUIRED=1`` turns every skip into a failure, so a broken
image cannot pass by skipping.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

REQUIRED = os.environ.get("DOCTOOLS_DOCLING_REQUIRED") == "1"
if not REQUIRED:
    pytest.importorskip("docling")

from docling.datamodel.base_models import ConversionStatus  # noqa: E402
from docling.exceptions import ConversionError  # noqa: E402
from docling_core.types.doc import (  # noqa: E402
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

from doctools_m8 import docling as docling_mod  # noqa: E402
from doctools_m8._jcs import canonicalize  # noqa: E402
from doctools_m8.docling import (  # noqa: E402
    DOCLING_THREADS_MAX,
    DoclingError,
    DoclingLimits,
    DoclingParser,
    parser_config,
    parser_machine,
    runtime_versions,
    to_parsed_document,
)
from doctools_m8.docling_models import load_lock  # noqa: E402
from doctools_m8.ocr import OcrPlanner  # noqa: E402
from doctools_m8.protocols import DocumentParser  # noqa: E402
from doctools_m8.revisions import config_hash, parse_revision  # noqa: E402
from tests.pdf_factory import make_pdf, make_table_pdf  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
MODELS = os.environ.get("DOCTOOLS_DOCLING_MODELS", "")
BUILD_MANIFEST = Path(
    os.environ.get(
        "DOCTOOLS_DOCLING_BUILD_MANIFEST", "/etc/doctools-m8/build-manifest.json"
    )
)


def _need_models() -> str:
    if not MODELS or not Path(MODELS).is_dir():
        if REQUIRED:
            pytest.fail("DOCTOOLS_DOCLING_MODELS does not name the image's models")
        pytest.skip("no pinned Docling models on this host")
    return MODELS


@pytest.fixture(scope="session")
def parser() -> DoclingParser:
    return DoclingParser(_need_models())


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in docling_mod.OFFLINE_ENV:
        monkeypatch.setenv(name, "1")


# -- DoclingDocument -> ParsedDocument (no models) ---------------------------


def _prov(page: int, top: float, charspan: tuple[int, int] = (0, 0)) -> ProvenanceItem:
    return ProvenanceItem(
        page_no=page,
        bbox=BoundingBox(
            l=50, t=top, r=300, b=top + 12, coord_origin=CoordOrigin.TOPLEFT
        ),
        charspan=charspan,
    )


def _document(pages: int = 2) -> DoclingDocument:
    document = DoclingDocument(name="t")
    for number in range(1, pages + 1):
        document.add_page(page_no=number, size=Size(width=612, height=792))
    return document


def _table(document: DoclingDocument, page: int) -> None:
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=col,
            end_col_offset_idx=col + 1,
            column_header=row == 0,
        )
        for row, values in enumerate([("Region", "Units"), ("North", "120")])
        for col, text in enumerate(values)
    ]
    document.add_table(
        data=TableData(num_rows=2, num_cols=2, table_cells=cells), prov=_prov(page, 300)
    )


def test_every_structural_label_maps_to_an_honest_kind() -> None:
    document = _document()
    document.add_title("Annual report", prov=_prov(1, 40))
    document.add_heading("Scope", prov=_prov(1, 80))
    document.add_text(DocItemLabel.TEXT, "Body text.", prov=_prov(1, 120))
    document.add_text(DocItemLabel.PARAGRAPH, "A paragraph.", prov=_prov(1, 140))
    document.add_text(DocItemLabel.FOOTNOTE, "A footnote.", prov=_prov(1, 160))
    group = document.add_list_group()
    document.add_list_item("First point", parent=group, prov=_prov(1, 200))
    document.add_code("print(1)", prov=_prov(1, 240))
    document.add_formula("E = mc^2", prov=_prov(1, 260))
    document.add_text(DocItemLabel.CAPTION, "Table 1: units.", prov=_prov(2, 280))
    _table(document, 2)
    document.add_picture(prov=_prov(2, 400))
    parsed = to_parsed_document(document, page_count=2, max_text_bytes=10_000)
    kinds = [(b.block_id, b.kind, b.text) for p in parsed.pages for b in p.blocks]
    assert kinds == [
        ("p1-b1", "heading", "Annual report"),
        ("p1-b2", "heading", "Scope"),
        ("p1-b3", "text", "Body text."),
        ("p1-b4", "text", "A paragraph."),
        ("p1-b5", "text", "A footnote."),
        ("p1-b6", "list", "First point"),
        ("p1-b7", "code", "print(1)"),
        ("p1-b8", "unknown", "E = mc^2"),
        ("p2-b1", "caption", "Table 1: units."),
        (
            "p2-b2",
            "table",
            "| Region   |   Units |\n|----------|---------|\n| North    |     120 |",
        ),
    ]
    assert parsed.media_type == "application/pdf"
    assert all(b.source == "text_layer" for p in parsed.pages for b in p.blocks)


def test_bboxes_are_bottom_left_pdf_points() -> None:
    document = _document(1)
    document.add_text(DocItemLabel.TEXT, "x", prov=_prov(1, 100))
    (block,) = (
        to_parsed_document(document, page_count=1, max_text_bytes=99).pages[0].blocks
    )
    assert block.bbox is not None
    assert (block.bbox.x0, block.bbox.y0, block.bbox.x1, block.bbox.y1) == (
        50,
        680,
        300,
        692,
    )


def test_an_item_spanning_pages_is_cut_at_its_charspans() -> None:
    document = _document()
    text = "end of page one start of page two"
    item = document.add_text(DocItemLabel.TEXT, text, prov=_prov(1, 700, (0, 15)))
    item.prov.append(_prov(2, 40, (16, len(text))))
    item.prov.append(_prov(2, 60, (len(text), len(text))))  # an empty piece
    parsed = to_parsed_document(document, page_count=2, max_text_bytes=99)
    assert [(b.page_number, b.text) for p in parsed.pages for b in p.blocks] == [
        (1, "end of page one"),
        (2, "start of page two"),
    ]


def test_a_table_spanning_pages_is_kept_whole_on_its_first_page() -> None:
    """Its Markdown export is not what its (0, 0) charspans index."""
    document = _document(3)
    _table(document, 2)
    table = document.tables[0]
    table.prov.append(_prov(3, 40))
    parsed = to_parsed_document(document, page_count=3, max_text_bytes=999)
    assert [len(page.blocks) for page in parsed.pages] == [0, 1, 0]
    (block,) = parsed.pages[1].blocks
    assert block.kind == "table" and "North" in block.text and "120" in block.text
    assert block.bbox is not None and block.bbox.y1 == 792 - 300


@pytest.mark.parametrize(
    ("spans", "message"),
    [
        (((0, 15), (16, 40)), "off its text"),
        (((0, 10), (16, 33)), "leave text out"),
        (((0, 0), (0, 0)), "leave text out"),
    ],
    ids=["past-the-end", "a-gap", "empty-spans"],
)
def test_charspans_that_do_not_cover_the_text_are_malformed(
    spans: tuple[tuple[int, int], tuple[int, int]], message: str
) -> None:
    document = _document()
    text = "end of page one start of page two"
    item = document.add_text(DocItemLabel.TEXT, text, prov=_prov(1, 700, spans[0]))
    item.prov.append(_prov(2, 40, spans[1]))
    with pytest.raises(DoclingError, match=message) as caught:
        to_parsed_document(document, page_count=2, max_text_bytes=99)
    assert caught.value.code == "malformed"


def test_box_coordinates_are_rounded_to_a_hundredth_of_a_point() -> None:
    assert docling_mod.BBOX_DECIMALS == 2
    document = _document(1)
    prov = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(
            l=49.15293884277344,
            t=90.72233581542969,
            r=500.8285827636719,
            b=164.5353546142578,
            coord_origin=CoordOrigin.TOPLEFT,
        ),
        charspan=(0, 0),
    )
    document.add_text(DocItemLabel.TEXT, "x", prov=prov)
    (block,) = (
        to_parsed_document(document, page_count=1, max_text_bytes=99).pages[0].blocks
    )
    assert block.bbox is not None
    assert (block.bbox.x0, block.bbox.y0, block.bbox.x1, block.bbox.y1) == (
        49.15,
        627.46,
        500.83,
        701.28,
    )


def test_one_item_on_one_page_unions_its_boxes() -> None:
    document = _document(1)
    item = document.add_text(DocItemLabel.TEXT, "two lines", prov=_prov(1, 100))
    item.prov.append(_prov(1, 120))
    (block,) = (
        to_parsed_document(document, page_count=1, max_text_bytes=99).pages[0].blocks
    )
    assert block.bbox is not None
    assert (block.bbox.y0, block.bbox.y1) == (660, 692)


def test_pages_without_items_or_size_stay_empty_for_the_ocr_planner() -> None:
    document = DoclingDocument(name="t")
    document.add_page(page_no=1, size=Size(width=0, height=0))
    document.add_text(DocItemLabel.TEXT, "no size", prov=_prov(1, 10))
    document.add_text(DocItemLabel.TEXT, "   ", prov=_prov(1, 30))
    parsed = to_parsed_document(document, page_count=3, max_text_bytes=99)
    assert [len(p.blocks) for p in parsed.pages] == [1, 0, 0]
    assert parsed.pages[0].blocks[0].bbox is None
    assert parsed.pages[0].width is None and parsed.pages[0].height is None
    assert parsed.pages[1].width is None
    # The pages without text (A3: a run with OCR plans every page).
    assert list(OcrPlanner().textless(parsed).pages) == [2, 3]
    assert list(OcrPlanner().plan(parsed).pages) == [1, 2, 3]


def test_an_item_without_provenance_or_off_the_pages_is_malformed() -> None:
    document = _document(1)
    document.add_text(DocItemLabel.TEXT, "floating")
    with pytest.raises(DoclingError) as caught:
        to_parsed_document(document, page_count=1, max_text_bytes=99)
    assert caught.value.code == "malformed"
    document = _document(1)
    document.add_text(DocItemLabel.TEXT, "elsewhere", prov=_prov(4, 10))
    with pytest.raises(DoclingError, match="is on page 4") as caught:
        to_parsed_document(document, page_count=1, max_text_bytes=99)
    assert caught.value.code == "malformed"


def test_furniture_and_text_inside_pictures_are_kept() -> None:
    """No text-layer text is dropped on a layout model's guess."""
    from docling_core.types.doc import ContentLayer

    document = _document(1)
    document.add_text(
        DocItemLabel.PAGE_HEADER,
        "Running head",
        prov=_prov(1, 5),
        content_layer=ContentLayer.FURNITURE,
    )
    document.add_text(DocItemLabel.TEXT, "Body", prov=_prov(1, 50))
    picture = document.add_picture(prov=_prov(1, 100))
    document.add_text(
        DocItemLabel.SECTION_HEADER, "Results", prov=_prov(1, 110), parent=picture
    )
    document.add_text(
        DocItemLabel.TEXT, "- an item", prov=_prov(1, 130), parent=picture
    )
    parsed = to_parsed_document(document, page_count=1, max_text_bytes=99)
    assert [(b.kind, b.text) for b in parsed.pages[0].blocks] == [
        ("text", "Running head"),
        ("text", "Body"),
        ("heading", "Results"),
        ("text", "- an item"),
    ]


def test_the_text_cap_is_checked_while_mapping() -> None:
    document = _document(1)
    document.add_text(DocItemLabel.TEXT, "12345", prov=_prov(1, 10))
    document.add_text(DocItemLabel.TEXT, "6", prov=_prov(1, 30))
    with pytest.raises(DoclingError) as caught:
        to_parsed_document(document, page_count=1, max_text_bytes=5)
    assert caught.value.code == "text_cap"


# -- configuration and supply chain (no models loaded) -----------------------


def test_config_records_pipeline_digests_and_versions_never_a_path() -> None:
    lock = load_lock()
    config = parser_config(lock)
    assert config["do_ocr"] is False
    assert config["formats"] == ["application/pdf"]
    assert config["models"] == lock.digests()
    versions = config["versions"]
    assert isinstance(versions, dict)
    assert set(versions) >= set(docling_mod.RUNTIME_PACKAGES) | {"pdfium"}
    assert versions == runtime_versions()
    assert config["machine"] == parser_machine() in {"x86_64", "arm64"}
    # No absolute path (the models root, a cache) ever enters the config.
    assert '"/' not in canonicalize(config).decode()
    # A model digest changes parse_revision (C-07).
    other = load_lock().model_copy(deep=True)
    pin = other.models[0]
    changed = pin.files[0].model_copy(update={"sha256": "0" * 64})
    other = other.model_copy(
        update={
            "models": (
                pin.model_copy(update={"files": (changed, *pin.files[1:])}),
                *other.models[1:],
            )
        }
    )
    assert config_hash(parser_config(other)) != config_hash(config)


@pytest.mark.parametrize(
    ("machine", "recorded"),
    [
        ("x86_64", "x86_64"),
        ("AMD64", "x86_64"),
        ("aarch64", "arm64"),
        ("arm64", "arm64"),
        ("ARM64", "arm64"),
        ("riscv64", "riscv64"),
    ],
)
def test_config_records_the_architecture(machine: str, recorded: str) -> None:
    assert parser_machine(machine) == recorded
    assert parser_config(load_lock(), {}, machine)["machine"] == recorded


def test_the_two_architectures_never_share_a_parse_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = load_lock()
    versions = runtime_versions()
    x86 = parser_config(lock, versions, "x86_64")
    assert config_hash(parser_config(lock, versions, "aarch64")) != config_hash(x86)
    monkeypatch.setattr(docling_mod.platform, "machine", lambda: "AMD64")
    assert parser_config(lock, versions) == x86


@pytest.mark.parametrize("name", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_docling_refuses_to_run_online(
    monkeypatch: pytest.MonkeyPatch, offline: None, name: str
) -> None:
    monkeypatch.delenv(name)
    with pytest.raises(DoclingError) as caught:
        DoclingParser("/nonexistent")
    assert caught.value.code == "not_offline"


def test_docling_refuses_when_the_hub_is_online_in_effect(
    monkeypatch: pytest.MonkeyPatch, offline: None
) -> None:
    monkeypatch.setattr(docling_mod.hf_constants, "HF_HUB_OFFLINE", False)
    with pytest.raises(DoclingError, match="not in offline mode"):
        DoclingParser("/nonexistent")


def _copy_models(source: str, target: Path) -> Path:
    """Hard-link the pinned tree (copying when linking is not possible)."""

    def link(src: str, dst: str) -> None:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    shutil.copytree(source, target, copy_function=link)
    return target


def test_a_model_altered_after_build_fails_before_any_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _copy_models(_need_models(), tmp_path / "models")
    config = root / "docling-project--docling-layout-heron" / "config.json"
    data = bytearray(config.read_bytes())
    config.unlink()  # never write through a hard link into the image's file
    data[-2] ^= 0x01
    config.write_bytes(bytes(data))

    def no_converter(*_args: object) -> None:
        raise AssertionError("Docling was built from unverified models")

    monkeypatch.setattr(docling_mod, "_converter", no_converter)
    with pytest.raises(DoclingError) as caught:
        DoclingParser(root)
    assert caught.value.code == "model_integrity"
    assert "config.json does not match its pinned SHA-256" in caught.value.detail


def test_a_model_altered_while_loading_is_caught_by_the_second_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _copy_models(_need_models(), tmp_path / "models")
    extra = root / "docling-project--docling-models" / "planted.pkl"

    class Loader:
        def __init__(self, *_args: object) -> None:
            pass

        def initialize_pipeline(self, _format: object) -> None:
            extra.write_bytes(b"planted while loading")

    monkeypatch.setattr(docling_mod, "_converter", lambda *_: Loader())
    with pytest.raises(DoclingError, match="unexpected file") as caught:
        DoclingParser(root)
    assert caught.value.code == "model_integrity"


def test_the_runtime_is_offline_and_the_models_are_verified_in_the_image() -> None:
    """The image sets the offline switches and ships exactly the pinned models."""
    if not REQUIRED:
        pytest.skip("image-only check")
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    docling_mod.verify_models(_need_models())


def test_the_build_manifest_lists_every_pinned_model_digest() -> None:
    if not BUILD_MANIFEST.is_file():
        if REQUIRED:
            pytest.fail(f"{BUILD_MANIFEST} is missing from the image")
        pytest.skip("no build manifest on this host")
    data = BUILD_MANIFEST.read_bytes()
    manifest = json.loads(data)
    assert data == canonicalize(manifest)
    lock = load_lock()
    assert manifest["models"] == lock.digests()
    listed = {
        (pin["repo_id"], path, digest)
        for pin in manifest["models"]
        for path, digest in pin["files"].items()
    }
    pinned = {
        (pin.repo_id, entry.path, entry.sha256)
        for pin in lock.models
        for entry in pin.files
    }
    assert listed == pinned
    for name in docling_mod.RUNTIME_PACKAGES:
        assert manifest["packages"][name] == runtime_versions()[name]
    assert len(manifest["requirements_lock_sha256"]) == 64


# -- the format fence: refused before Docling or PDFium sees a byte ----------


def _ooxml(path: Path, kind: str) -> Path:
    """A minimal DOCX/XLSX/PPTX container (the fence never opens it)."""
    main = {
        "docx": "word/document.xml",
        "xlsx": "xl/workbook.xml",
        "pptx": "ppt/presentation.xml",
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        archive.writestr(main[kind], '<?xml version="1.0"?><root>%PDF-1.7</root>')
    return path


OOXML_TYPES = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


@pytest.fixture
def untouched(monkeypatch: pytest.MonkeyPatch, parser: DoclingParser) -> Iterator[None]:
    """Fail if Docling's converter or PDFium is reached."""

    def reached(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the input reached Docling or PDFium")

    monkeypatch.setattr(parser._converter, "convert", reached)
    monkeypatch.setattr(docling_mod.pdfium, "PdfDocument", reached)
    yield


@pytest.mark.parametrize("kind", sorted(OOXML_TYPES))
@pytest.mark.usefixtures("untouched")
def test_office_documents_are_refused_unsupported_format(
    tmp_path: Path, parser: DoclingParser, kind: str
) -> None:
    path = _ooxml(tmp_path / f"in.{kind}", kind)
    for media_type in (OOXML_TYPES[kind], "application/pdf"):
        with pytest.raises(DoclingError) as caught:
            parser.parse(path, media_type=media_type)
        assert caught.value.code == "unsupported_format"


@pytest.mark.parametrize(
    ("media_type", "data"),
    [
        ("text/plain", b"plain text"),
        ("text/csv", b"a,b\n1,2\n"),
        ("application/json", b"{}"),
        ("text/html", b"<html>%PDF-</html>"),
        ("image/png", b"\x89PNG\r\n\x1a\n"),
        ("application/pdf", b"<html><body>not a pdf</body></html>"),
        ("application/pdf", b"PK\x03\x04%PDF-1.7 a ZIP first"),
        ("application/pdf", b"\x00" * 1024 + b"%PDF-1.7 too late"),
    ],
)
@pytest.mark.usefixtures("untouched")
def test_everything_but_pdf_bytes_is_refused(
    tmp_path: Path, parser: DoclingParser, media_type: str, data: bytes
) -> None:
    path = tmp_path / "in.bin"
    path.write_bytes(data)
    with pytest.raises(DoclingError) as caught:
        parser.parse(path, media_type=media_type)
    assert caught.value.code == "unsupported_format"


# -- parsing the fixtures (models loaded, no network) ------------------------


def test_the_parser_meets_the_protocol(parser: DoclingParser) -> None:
    assert isinstance(parser, DocumentParser)
    assert parser.name == "docling"
    assert parser.version.endswith("+docling.2.156.0")
    assert parser.config == parser_config(load_lock())
    revision = parse_revision("0" * 64, parser.name, parser.version, parser.config)
    assert len(revision) == 32


def _words(blocks: tuple[Any, ...]) -> list[str]:
    """The words of ``blocks``; a bare ``-`` bullet is Docling's list marker."""
    return [w for w in " ".join(b.text for b in blocks).split() if w != "-"]


def test_every_line_of_text_survives_and_a_scan_stays_empty(
    tmp_path: Path, parser: DoclingParser
) -> None:
    """
    The layout model's labels depend on how the page renders (fonts), so they
    are asserted on synthesized documents above; on real output the invariant
    is that no text-layer text is lost, whatever the model called it.
    """
    path = make_pdf(
        tmp_path / "in.pdf",
        [
            [
                ("Introduction", 20),
                ("This is the first paragraph of body text, which is long enough.", 10),
                ("It continues on another line here.", 10),
            ],
            "scan",
            [
                ("Results", 18),
                ("- first item in a list", 10),
                ("- second item in a list", 10),
            ],
        ],
    )
    document = parser.parse(path, media_type="application/pdf")
    assert len(document.pages) == 3
    first, scan, third = document.pages
    assert (
        _words(first.blocks)
        == (
            "Introduction This is the first paragraph of body text, which is long"
            " enough. It continues on another line here."
        ).split()
    )
    assert scan.blocks == ()
    assert (
        _words(third.blocks)
        == "Results first item in a list second item in a list".split()
    )
    assert {b.kind for p in document.pages for b in p.blocks} <= {
        "heading",
        "text",
        "list",
    }
    assert (first.width, first.height) == (612, 792)
    assert list(OcrPlanner().textless(document).pages) == [2]
    assert list(OcrPlanner().plan(document).pages) == [1, 2, 3]  # A3: every page


def test_a_ruled_table_becomes_a_table_block(
    tmp_path: Path, parser: DoclingParser
) -> None:
    rows = [
        ("Region", "Units", "Revenue"),
        ("North", "120", "4,800"),
        ("South", "95", "3,610"),
    ]
    path = make_table_pdf(
        tmp_path / "in.pdf", "Quarterly figures", rows, "Table 1: units."
    )
    blocks = parser.parse(path).pages[0].blocks
    tables = [b for b in blocks if b.kind == "table"]
    assert len(tables) == 1
    for row in rows:
        for cell in row:
            assert cell in tables[0].text
    others = [b.text for b in blocks if b.kind != "table"]
    assert "Quarterly figures" in others
    assert "Table 1: units." in others


def test_parsing_is_repeatable(tmp_path: Path, parser: DoclingParser) -> None:
    path = make_pdf(
        tmp_path / "in.pdf", [[("Heading", 18), ("Some body text here.", 10)]]
    )
    assert parser.parse(path) == parser.parse(path)


def test_an_encrypted_pdf_is_refused(parser: DoclingParser) -> None:
    with pytest.raises(DoclingError) as caught:
        parser.parse(FIXTURES / "encrypted-user-password.pdf")
    assert caught.value.code == "encrypted"


def test_a_broken_pdf_is_malformed(tmp_path: Path, parser: DoclingParser) -> None:
    path = tmp_path / "in.pdf"
    path.write_bytes(b"%PDF-1.7\nnot really\n")
    with pytest.raises(DoclingError) as caught:
        parser.parse(path)
    assert caught.value.code == "malformed"


def test_the_page_cap_is_checked_before_docling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capped = DoclingParser(_need_models(), limits=DoclingLimits(max_pages=1))

    def reached(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Docling was reached")

    monkeypatch.setattr(capped._converter, "convert", reached)
    path = make_pdf(tmp_path / "in.pdf", ["blank", "blank"])
    with pytest.raises(DoclingError) as caught:
        capped.parse(path)
    assert caught.value.code == "page_cap"


def test_input_cap_and_non_files(tmp_path: Path, parser: DoclingParser) -> None:
    small = DoclingParser.__new__(DoclingParser)
    small.limits = DoclingLimits(max_input_bytes=10)
    path = tmp_path / "in.pdf"
    path.write_bytes(b"%PDF-1.7" + b" " * 10)
    with pytest.raises(DoclingError) as caught:
        small.parse(path)
    assert caught.value.code == "input_cap"
    link = tmp_path / "link.pdf"
    link.symlink_to(path)
    for target in (link, tmp_path, tmp_path / "absent.pdf"):
        with pytest.raises(DoclingError) as caught:
            parser.parse(target)
        assert caught.value.code == "not_a_file"


def test_an_input_that_grows_past_the_cap_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "in.pdf"
    path.write_bytes(b"%PDF-1.7")
    real_fstat = os.fstat

    def shrunk(fd: int) -> Any:
        info = real_fstat(fd)
        return os.stat_result((info.st_mode, *info[1:6], 1, *info[7:]))

    monkeypatch.setattr(docling_mod.os, "fstat", shrunk)
    with pytest.raises(DoclingError, match="grew past"):
        docling_mod._read_capped(path, 4)


def test_docling_failures_are_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parser: DoclingParser
) -> None:
    path = make_pdf(tmp_path / "in.pdf", [[("Text", 10)]])

    class Result:
        status = ConversionStatus.PARTIAL_SUCCESS

    monkeypatch.setattr(parser._converter, "convert", lambda *_a, **_k: Result())
    with pytest.raises(DoclingError, match="partial_success") as caught:
        parser.parse(path)
    assert caught.value.code == "malformed"

    def raises(*_args: object, **_kwargs: object) -> None:
        raise ConversionError("boom")

    monkeypatch.setattr(parser._converter, "convert", raises)
    with pytest.raises(DoclingError) as caught:
        parser.parse(path)
    assert caught.value.code == "malformed"


# -- command line ------------------------------------------------------------


def test_cli_prints_the_parser_identity(capsys: pytest.CaptureFixture[str]) -> None:
    assert docling_mod.main(["prog", "config", _need_models()]) == 0
    out = capsys.readouterr().out
    body = json.loads(out)
    assert out.encode() == canonicalize(body) + b"\n"
    assert body["parser"] == "docling"
    assert body["config"] == parser_config(load_lock())
    assert hashlib.sha256(canonicalize(body["config"])).hexdigest()


def test_cli_usage_and_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert docling_mod.main(["prog"]) == 2
    assert docling_mod.main(["prog", "other", "x"]) == 2
    assert docling_mod.main(["prog", "config", str(tmp_path)]) == 1
    assert "model_integrity" in capsys.readouterr().err


# -- threads (T65a) ----------------------------------------------------------

CHILD = Path(__file__).parent / "docker" / "docling_child.py"


def test_threads_are_bounded_with_a_default_of_one() -> None:
    assert DOCLING_THREADS_MAX == 4
    assert DoclingLimits().threads == 1
    assert DoclingLimits(threads=DOCLING_THREADS_MAX).threads == 4
    for value in (0, DOCLING_THREADS_MAX + 1):
        with pytest.raises(ValueError):
            DoclingLimits(threads=value)


@pytest.mark.parametrize(
    ("machine", "applied"),
    [("aarch64", 1), ("arm64", 1), ("ARM64", 1), ("x86_64", 4), ("AMD64", 4)],
)
def test_arm64_applies_one_thread_whatever_is_asked(machine: str, applied: int) -> None:
    assert docling_mod.SINGLE_THREAD_MACHINES == {"aarch64", "arm64"}
    assert docling_mod.applied_threads(4, machine) == applied
    assert docling_mod.applied_threads(1, machine) == 1


@pytest.mark.parametrize(("machine", "applied"), [("aarch64", 1), ("x86_64", 4)])
def test_the_applied_count_is_logged_only_when_it_differs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    machine: str,
    applied: int,
) -> None:
    monkeypatch.setattr(docling_mod.platform, "machine", lambda: machine)
    with caplog.at_level("WARNING", logger="doctools_m8.docling"):
        assert docling_mod.applied_threads(4) == applied
        assert docling_mod._threads(4) == applied
    if applied == 1:
        assert caplog.messages == [
            f"docling threads: 4 requested, 1 applied on {machine} "
            "(reproducible output)"
        ]
    else:
        assert caplog.messages == []


def _parse_in_a_fresh_process(threads: int) -> bytes:
    _need_models()
    done = subprocess.run(
        [sys.executable, "-I", str(CHILD), "identity", str(threads)],
        capture_output=True,
        check=False,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-2000:]
    return done.stdout


def test_the_fixtures_parse_byte_identically_at_one_and_at_the_ceiling() -> None:
    """
    ``threads`` stays outside ``config`` only while this holds (T65a): the
    output is the same at 1 and, twice, at the ceiling, each in its own
    process, and each child checks that torch ran with the count applied (the
    ceiling on x86_64, 1 on arm64). Boxes are rounded to ``BBOX_DECIMALS``
    (decided 2026-12-29, after arm64 differed at 4 threads in 2 runs of 8).
    """
    one = _parse_in_a_fresh_process(1)
    ceiling = _parse_in_a_fresh_process(DOCLING_THREADS_MAX)
    again = _parse_in_a_fresh_process(DOCLING_THREADS_MAX)
    assert one.count(b"\n") == 2
    assert one == ceiling == again
