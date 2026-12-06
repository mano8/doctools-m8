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


def _add_rule(page: pdfium.PdfPage, x0: float, y0: float, x1: float, y1: float) -> None:
    path = pdfium_c.FPDFPageObj_CreateNewPath(x0, y0)
    pdfium_c.FPDFPath_LineTo(path, x1, y1)
    pdfium_c.FPDFPageObj_SetStrokeColor(path, 0, 0, 0, 255)
    pdfium_c.FPDFPageObj_SetStrokeWidth(path, 1)
    pdfium_c.FPDFPath_SetDrawMode(path, pdfium_c.FPDF_FILLMODE_NONE, 1)
    pdfium_c.FPDFPage_InsertObject(page.raw, path)


def _place_text(
    document: pdfium.PdfDocument, page: pdfium.PdfPage, text: str, x: float, y: float
) -> None:
    obj = pdfium_c.FPDFPageObj_NewTextObj(document.raw, b"Helvetica", 10)
    encoded = (text + "\x00").encode("utf-16-le")
    buffer = ctypes.create_string_buffer(encoded, len(encoded))
    pdfium_c.FPDFText_SetText(
        obj, ctypes.cast(buffer, ctypes.POINTER(pdfium_c.FPDF_WCHAR))
    )
    pdfium_c.FPDFPageObj_Transform(obj, 1, 0, 0, 1, x, y)
    pdfium_c.FPDFPage_InsertObject(page.raw, obj)


def make_table_pdf(
    path: Path, title: str, rows: Sequence[Sequence[str]], caption: str
) -> Path:
    """One page: a ``title`` line, a ruled grid of ``rows`` and a ``caption`` line."""
    document = pdfium.PdfDocument.new()
    page = document.new_page(612, 792)
    _add_text(document, page, [(title, 18)])
    columns = len(rows[0])
    xs = [50 + 150 * index for index in range(columns + 1)]
    top, height = 700.0, 24.0
    for row_index, row in enumerate(rows):
        for column, cell in enumerate(row):
            y = top - (row_index + 1) * height + 8
            _place_text(document, page, cell, xs[column] + 6, y)
    bottom = top - len(rows) * height
    for row_index in range(len(rows) + 1):
        y = top - row_index * height
        _add_rule(page, xs[0], y, xs[-1], y)
    for x in xs:
        _add_rule(page, x, top, x, bottom)
    _place_text(document, page, caption, 50, bottom - 20)
    pdfium_c.FPDFPage_GenerateContent(page.raw)
    page.close()
    document.save(path)
    document.close()
    return path
