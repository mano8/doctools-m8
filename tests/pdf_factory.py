"""Build small PDF fixtures with PDFium itself, so the corpus is reproducible."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c


def _add_text(
    document: pdfium.PdfDocument,
    page: pdfium.PdfPage,
    lines: Sequence[tuple[str, float]],
) -> None:
    font = pdfium_c.FPDFText_LoadStandardFont(document.raw, b"Helvetica")
    y = 760.0
    for text, size in lines:
        obj = pdfium_c.FPDFPageObj_NewTextObj(document.raw, b"Helvetica", size)
        encoded = (text + "\x00").encode("utf-16-le")
        buffer = ctypes.create_string_buffer(encoded, len(encoded))
        pdfium_c.FPDFText_SetText(
            obj, ctypes.cast(buffer, ctypes.POINTER(pdfium_c.FPDF_WCHAR))
        )
        pdfium_c.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 50, y)
        pdfium_c.FPDFPage_InsertObject(page.raw, obj)
        y -= size * 1.6
    del font


def _add_box(page: pdfium.PdfPage, x: float, y: float, w: float, h: float) -> None:
    path = pdfium_c.FPDFPageObj_CreateNewRect(x, y, w, h)
    pdfium_c.FPDFPageObj_SetFillColor(path, 0, 0, 0, 255)
    pdfium_c.FPDFPath_SetDrawMode(path, pdfium_c.FPDF_FILLMODE_WINDING, 0)
    pdfium_c.FPDFPage_InsertObject(page.raw, path)


def make_pdf(path: Path, pages: Sequence[Sequence[tuple[str, float]] | str]) -> Path:
    """
    Write a PDF whose pages are text lines ``[(text, font_size), …]``,
    ``"scan"`` (a filled box, no text layer) or ``"blank"``.
    """
    document = pdfium.PdfDocument.new()
    for spec in pages:
        page = document.new_page(612, 792)
        if spec == "scan":
            _add_box(page, 72, 72, 400, 600)
        elif spec != "blank":
            _add_text(document, page, spec)  # type: ignore[arg-type]
        pdfium_c.FPDFPage_GenerateContent(page.raw)
        page.close()
    document.save(path)
    document.close()
    return path


def make_many_pages(path: Path, count: int) -> Path:
    """A ``count``-page document of blank pages (the page-cap fixture)."""
    document = pdfium.PdfDocument.new()
    for _ in range(count):
        document.new_page(100, 100).close()
    document.save(path)
    document.close()
    return path
