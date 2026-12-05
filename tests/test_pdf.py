"""T42 ``[pdf]`` extra: inspect(), PdfiumParser and the bounded rasteriser."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import doctools_m8
from doctools_m8 import pdf
from doctools_m8.pdf import (
    InspectionLimits,
    PdfError,
    PdfiumParser,
    PdfLimits,
    inspect,
    pdfium_versions,
    split_blocks,
)
from tests.pdf_factory import make_many_pages, make_pdf

FIXTURES = Path(__file__).parent / "fixtures"
BODY = "This paragraph of body text is long enough to follow a heading."


@pytest.fixture
def text_pdf(tmp_path: Path) -> Path:
    return make_pdf(
        tmp_path / "text.pdf",
        [[("Introduction", 18), (BODY, 11), ("Its second line.", 11)], "scan", "blank"],
    )


def test_inspect_reports_text_layer_scan_and_blank_pages(text_pdf: Path) -> None:
    result = inspect(text_pdf)
    assert result.format == "application/pdf"
    assert result.version == "1.7"
    assert (result.page_count, result.pages_examined) == (3, 3)
    assert result.encrypted is False
    assert result.has_text_layer is True
    text, scan, blank = result.pages
    assert text.chars > 0 and text.ink_bp is None
    assert scan.chars == 0 and scan.ink_bp is not None and scan.ink_bp > 4000
    assert blank.chars == 0 and blank.ink_bp == 0


def test_a_scanned_document_has_no_text_layer(tmp_path: Path) -> None:
    result = inspect(make_pdf(tmp_path / "scan.pdf", ["scan", "scan"]))
    assert result.has_text_layer is False
    assert all(page.ink_bp for page in result.pages)


def test_inspect_examines_at_most_max_pages(tmp_path: Path) -> None:
    many = make_many_pages(tmp_path / "many.pdf", 10_000)
    result = inspect(many, limits=InspectionLimits(max_pages=5))
    assert result.page_count == 10_000
    assert result.pages_examined == len(result.pages) == 5


def test_a_document_without_a_version_reports_none(
    text_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pdf.pdfium.PdfDocument, "get_version", lambda self: None)
    assert inspect(text_pdf).version is None


def test_user_password_is_a_typed_error() -> None:
    with pytest.raises(PdfError) as caught:
        inspect(FIXTURES / "encrypted-user-password.pdf")
    assert caught.value.code == "encrypted"
    with pytest.raises(PdfError) as caught:
        PdfiumParser().parse(FIXTURES / "encrypted-user-password.pdf")
    assert caught.value.code == "encrypted"


def test_owner_only_encryption_opens_and_is_reported() -> None:
    result = inspect(FIXTURES / "encrypted-owner-only.pdf")
    assert result.encrypted is True
    document = PdfiumParser().parse(FIXTURES / "encrypted-owner-only.pdf")
    assert "Confidential" in document.pages[0].blocks[0].text


def test_malformed_input_is_a_typed_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.7\nnot a document\n")
    for call in (inspect, PdfiumParser().parse):
        with pytest.raises(PdfError) as caught:
            call(bad)
        assert caught.value.code == "malformed"


@pytest.mark.parametrize("kind", ["missing", "fifo", "symlink", "directory"])
def test_only_a_regular_file_is_opened(
    tmp_path: Path, text_pdf: Path, kind: str
) -> None:
    target = tmp_path / "input.pdf"
    if kind == "fifo":
        os.mkfifo(target)
    elif kind == "symlink":
        target.symlink_to(text_pdf)
    elif kind == "directory":
        target.mkdir()
    with pytest.raises(PdfError) as caught:
        inspect(target)
    assert caught.value.code == "not_a_file"


def test_parser_extracts_blocks_in_reading_order(text_pdf: Path) -> None:
    document = PdfiumParser().parse(text_pdf)
    assert document.media_type == "application/pdf"
    first = document.pages[0]
    assert [block.text for block in first.blocks] == [
        "Introduction",
        f"{BODY}\nIts second line.",
    ]
    assert {block.kind for block in first.blocks} == {"text"}  # D-28
    assert [block.block_id for block in first.blocks] == ["p1-b1", "p1-b2"]
    assert first.width == 612 and first.height == 792
    assert document.pages[1].blocks == () and document.pages[2].blocks == ()


def test_parser_identity_feeds_parse_revision() -> None:
    parser = PdfiumParser(PdfLimits(max_pages=7, max_text_bytes=99))
    assert parser.name == "pdfium"
    assert parser.version.startswith(f"{doctools_m8.__version__}+pypdfium2.")
    assert parser.config == PdfiumParser().config  # limits never change the identity
    assert "max_pages" not in parser.config
    assert set(pdfium_versions()) == {"pypdfium2", "pdfium"}


def test_the_page_cap_refuses_before_any_page_is_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    many = make_many_pages(tmp_path / "many.pdf", 10_000)

    def no_pages(*args: object) -> None:
        raise AssertionError("a page was loaded")

    monkeypatch.setattr(pdf.pdfium.PdfDocument, "get_page", no_pages)
    with pytest.raises(PdfError) as caught:
        PdfiumParser().parse(many)
    assert caught.value.code == "page_cap"


def test_the_text_cap_trips_while_text_accumulates(text_pdf: Path) -> None:
    with pytest.raises(PdfError) as caught:
        PdfiumParser(PdfLimits(max_text_bytes=10)).parse(text_pdf)
    assert caught.value.code == "text_cap"


def test_the_parser_only_takes_pdf(text_pdf: Path) -> None:
    with pytest.raises(PdfError) as caught:
        PdfiumParser().parse(text_pdf, media_type="text/plain")
    assert caught.value.code == "malformed"


def test_a_zero_sized_page_has_no_dimensions(
    text_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pdf.pdfium.PdfPage, "get_size", lambda self: (0.0, 0.0))
    document = PdfiumParser().parse(text_pdf)
    assert document.pages[0].width is None and document.pages[0].height is None


def test_heading_heuristic_splits_but_never_labels() -> None:
    text = "Title\nA much longer sentence that follows the title.\n\nEnds here.\nshort"
    blocks = split_blocks(text, 4)
    assert [block.text for block in blocks] == [
        "Title",
        "A much longer sentence that follows the title.",
        "Ends here.\nshort",
    ]
    assert {block.kind for block in blocks} == {"text"}
    assert blocks[0].block_id == "p4-b1"
    assert split_blocks("\n\n   \n\n", 1) == []
    mid = split_blocks("Body line one.\nSection\nAnd a longer body that follows.", 2)
    assert [block.text for block in mid] == [
        "Body line one.",
        "Section",
        "And a longer body that follows.",
    ]
    long_heading = "x" * 81
    assert len(split_blocks(f"{long_heading}\n{'y' * 100}", 1)) == 1


@pytest.mark.parametrize(
    ("size", "limit", "dpi"),
    [
        ((612, 792), 1_000_000, 600),
        ((612, 792), 4_000_000, 72),
        ((14_400, 14_400), 10_000, 72),
    ],
)
def test_render_scale_respects_dpi_and_pixels(
    size: tuple[float, float], limit: int, dpi: int
) -> None:
    limits = InspectionLimits(max_render_pixels=limit, render_dpi=dpi)
    scale = pdf._render_scale(*size, limits)
    assert scale <= dpi / 72
    assert int(size[0] * scale) * int(size[1] * scale) <= limit


def test_rasterisation_peak_memory_is_bounded(tmp_path: Path) -> None:
    """Peak RSS during one render stays below 4 × max_pixels × 2 + overhead."""
    max_pixels = 16_000_000
    scan = make_pdf(tmp_path / "scan.pdf", ["scan"])
    script = textwrap.dedent(
        f"""
        import resource
        from doctools_m8.pdf import InspectionLimits, inspect
        path = {str(scan)!r}
        inspect(path, limits=InspectionLimits(max_render_pixels=64))  # warm PDFium
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        limits = InspectionLimits(max_render_pixels={max_pixels}, render_dpi=2400)
        assert inspect(path, limits=limits).pages[0].ink_bp > 0
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        print(after - before)
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    growth = int(out.stdout.strip())
    assert growth < 4 * max_pixels * 2 + 32 * 1024 * 1024
