"""
The ``[pdf]`` extra: :func:`inspect` and :class:`PdfiumParser` (D-12, T42).

Both take a file path, never bytes, so PDFium maps the file itself and no
copy of the document is held in Python. Every ceiling is checked before the
work it governs: the page cap before any page is loaded, the text cap while
text accumulates, and the render size before a bitmap is allocated. The
rasteriser renders one page at a time into an 8-bit grayscale bitmap of at
most ``max_render_pixels`` and is used for inspection metrics only.

Blocks carry ``kind="text"`` only (D-28): the heading heuristic decides where
a block starts, never what it is.

This module runs inside the sandbox child (C-19); importing it needs the
``pdf`` extra.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import IO, Annotated, Literal

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from doctools_m8 import __version__
from doctools_m8.models import Block, Page, ParsedDocument

__all__ = [
    "PDF_MEDIA_TYPE",
    "InspectionLimits",
    "PageInspection",
    "PdfError",
    "PdfInspection",
    "PdfLimits",
    "PdfiumParser",
    "inspect",
    "pdfium_versions",
    "split_blocks",
]

PDF_MEDIA_TYPE = "application/pdf"
_POINTS_PER_INCH = 72
_INK_THRESHOLD = 200
"""A grayscale value below this counts as ink."""
_DARK = bytes(1 if value < _INK_THRESHOLD else 0 for value in range(256))
_HEADING_MAX_CHARS = 80
_SENTENCE_END = (".", ":", ";", ",", "!", "?")
_BLANK_LINES = re.compile(r"\n[ \t]*\n+")


class PdfError(ValueError):
    """
    A PDF could not be inspected or parsed; nothing it yielded may be used.

    ``code`` is one of ``encrypted`` (a password is required), ``malformed``,
    ``page_cap`` (more pages than ``max_pages``), ``text_cap`` (more text than
    ``max_text_bytes``) and ``not_a_file``.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class InspectionLimits(_Model):
    """Ceilings of :func:`inspect`; the sandbox passes the clamped caps."""

    max_pages: PositiveInt = 2000
    """Pages examined; the reported ``page_count`` is never capped."""
    max_render_pixels: PositiveInt = 4_000_000
    """Pixels of the one bitmap alive at any time (8-bit grayscale)."""
    render_dpi: PositiveInt = 72
    """The resolution limit; the pixel limit may lower it further."""


class PdfLimits(_Model):
    """Ceilings of :class:`PdfiumParser`."""

    max_pages: PositiveInt = 2000
    max_text_bytes: PositiveInt = 64 * 1024 * 1024


class PageInspection(_Model):
    """Per-page metrics: the text layer and, for text-less pages, ink coverage."""

    page_number: PositiveInt
    chars: Annotated[int, Field(ge=0)]
    ink_bp: Annotated[int, Field(ge=0, le=10_000)] | None = None
    """Non-white share of the rendered page in basis points; text-less pages only."""


class PdfInspection(_Model):
    """What :func:`inspect` found (C-19 ``inspect`` kind)."""

    format: Literal["application/pdf"] = "application/pdf"
    version: str | None
    """The header version, e.g. ``"1.7"``; ``None`` when PDFium reports none."""
    page_count: Annotated[int, Field(ge=0)]
    encrypted: bool
    has_text_layer: bool
    pages_examined: Annotated[int, Field(ge=0)]
    pages: tuple[PageInspection, ...] = ()


def pdfium_versions() -> dict[str, str]:
    """The parser library versions, as the sandbox attests them (C-19 ``runtime``)."""
    return {
        "pypdfium2": str(pdfium.PYPDFIUM_INFO),
        "pdfium": str(pdfium.PDFIUM_INFO),
    }


def _open_regular(path: str | os.PathLike[str]) -> IO[bytes]:
    """
    Open ``path`` once, as given, and require a regular file.

    The descriptor, not the path, is handed to PDFium: ``PdfDocument`` would
    resolve a path to an absolute one, which a sandbox child cannot traverse
    (its private tree lies below the supervisor-only ``.exec``, C-19), and a
    path checked then reopened could be swapped in between.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise PdfError("not_a_file", f"cannot open the input: {exc.strerror}") from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise PdfError("not_a_file", "the input is not a regular file")
    return os.fdopen(fd, "rb")


@contextmanager
def _open(path: str | os.PathLike[str]) -> Iterator[pdfium.PdfDocument]:
    handle = _open_regular(path)
    with handle:
        try:
            document = pdfium.PdfDocument(handle)
        except pdfium.PdfiumError as exc:
            if exc.err_code == pdfium_c.FPDF_ERR_PASSWORD:
                raise PdfError("encrypted", "the document needs a password") from None
            raise PdfError("malformed", "PDFium cannot load the document") from None
        try:
            yield document
        finally:
            document.close()


def _version(document: pdfium.PdfDocument) -> str | None:
    raw = document.get_version()
    if raw is None:
        return None
    return f"{raw // 10}.{raw % 10}"


def _encrypted(document: pdfium.PdfDocument) -> bool:
    return int(pdfium_c.FPDF_GetSecurityHandlerRevision(document.raw)) != -1


def _render_scale(width: float, height: float, limits: InspectionLimits) -> float:
    """The largest scale within the DPI and the pixel limit."""
    scale = limits.render_dpi / _POINTS_PER_INCH
    area = max(width, 1.0) * max(height, 1.0)
    pixel_scale = math.sqrt(limits.max_render_pixels / area)
    return min(scale, pixel_scale)


def _ink_bp(page: pdfium.PdfPage, limits: InspectionLimits) -> int:
    """Render ``page`` in 8-bit gray within the pixel limit; return ink in bp."""
    width, height = (float(side) for side in page.get_size())
    scale = _render_scale(width, height, limits)
    px_w = max(1, math.floor(width * scale))
    px_h = max(1, math.floor(height * scale))
    gray = pdfium_c.FPDFBitmap_CreateEx(px_w, px_h, pdfium_c.FPDFBitmap_Gray, None, 0)
    if not gray:  # pragma: no cover - allocation failure
        raise PdfError("malformed", "cannot allocate the render bitmap")
    try:
        pdfium_c.FPDFBitmap_FillRect(gray, 0, 0, px_w, px_h, 0xFFFFFFFF)
        pdfium_c.FPDF_RenderPageBitmap(gray, page.raw, 0, 0, px_w, px_h, 0, 0)
        stride = int(pdfium_c.FPDFBitmap_GetStride(gray))
        buffer = pdfium_c.FPDFBitmap_GetBuffer(gray)
        data = ctypes.string_at(buffer, stride * px_h)
        dark: int = sum(
            data[row * stride : row * stride + px_w].translate(_DARK).count(1)
            for row in range(px_h)
        )
    finally:
        pdfium_c.FPDFBitmap_Destroy(gray)
    return (dark * 10_000) // (px_w * px_h)


def _page_chars(page: pdfium.PdfPage) -> int:
    textpage = page.get_textpage()
    try:
        chars: int = textpage.count_chars()
        return chars
    finally:
        textpage.close()


def inspect(
    path: str | os.PathLike[str], *, limits: InspectionLimits | None = None
) -> PdfInspection:
    """
    Inspect the PDF at ``path`` without extracting its text.

    An owner-password-only (permissions) encryption opens and is reported as
    ``encrypted=True``; a document that needs a user password raises
    :class:`PdfError` ``encrypted``. At most ``limits.max_pages`` pages are
    examined, one at a time.
    """
    limits = limits or InspectionLimits()
    with _open(path) as document:
        page_count = len(document)
        examined = min(page_count, limits.max_pages)
        pages: list[PageInspection] = []
        for index in range(examined):
            page = document.get_page(index)
            try:
                chars = _page_chars(page)
                ink = None if chars else _ink_bp(page, limits)
            finally:
                page.close()
            pages.append(PageInspection(page_number=index + 1, chars=chars, ink_bp=ink))
        return PdfInspection(
            version=_version(document),
            page_count=page_count,
            encrypted=_encrypted(document),
            has_text_layer=any(page.chars for page in pages),
            pages_examined=examined,
            pages=tuple(pages),
        )


def _is_heading(line: str, following: str | None) -> bool:
    """A short, unpunctuated line followed by a longer one starts a new block."""
    stripped = line.strip()
    if not stripped or following is None or len(stripped) > _HEADING_MAX_CHARS:
        return False
    if stripped.endswith(_SENTENCE_END):
        return False
    return len(following.strip()) > len(stripped)


def _paragraphs(text: str) -> Iterator[str]:
    for paragraph in _BLANK_LINES.split(text):
        lines = [line.rstrip() for line in paragraph.split("\n")]
        current: list[str] = []
        for index, line in enumerate(lines):
            following = lines[index + 1] if index + 1 < len(lines) else None
            if _is_heading(line, following):
                if current:
                    yield "\n".join(current)
                    current = []
                yield line
            else:
                current.append(line)
        if current:
            yield "\n".join(current)


def split_blocks(text: str, page_number: int, first_index: int = 0) -> list[Block]:
    """Cut one page's text into ``text`` blocks at blank lines and headings."""
    blocks: list[Block] = []
    for paragraph in _paragraphs(text):
        if not paragraph.strip():
            continue
        blocks.append(
            Block(
                block_id=f"p{page_number}-b{first_index + len(blocks) + 1}",
                page_number=page_number,
                kind="text",
                source="text_layer",
                text=paragraph.strip("\n"),
            )
        )
    return blocks


def _page_text(page: pdfium.PdfPage) -> str:
    textpage = page.get_textpage()
    try:
        text = textpage.get_text_range()
    finally:
        textpage.close()
    return str(text).replace("\r\n", "\n").replace("\r", "\n")


class PdfiumParser:
    """
    The V1 PDF parser (D-12): per-page text-layer extraction in reading order.

    A page without a text layer yields a page with no blocks; the OCR planner
    (``T50``) decides what to send to OCR. ``name``, ``version`` and
    ``config`` are the parser inputs of ``parse_revision`` (C-07).
    """

    name = "pdfium"

    def __init__(self, limits: PdfLimits | None = None) -> None:
        self.limits = limits or PdfLimits()
        self.version = (
            f"{__version__}+pypdfium2.{pdfium.PYPDFIUM_INFO}"
            f"+pdfium.{pdfium.PDFIUM_INFO.build}"
        )
        # Limits are not configuration: exceeding one fails the parse instead of
        # changing its output, so parse_revision stays pre-computable (C-07).
        self.config: Mapping[str, object] = {
            "blocks": "blank-lines+headings",
            "heading_max_chars": _HEADING_MAX_CHARS,
            "text": "text_layer",
        }

    def parse(
        self, path: str | os.PathLike[str], *, media_type: str = PDF_MEDIA_TYPE
    ) -> ParsedDocument:
        """Parse the PDF at ``path``; raise :class:`PdfError` on any ceiling."""
        if media_type != PDF_MEDIA_TYPE:
            raise PdfError("malformed", f"{media_type!r} is not {PDF_MEDIA_TYPE}")
        with _open(path) as document:
            page_count = len(document)
            if page_count > self.limits.max_pages:
                raise PdfError(
                    "page_cap",
                    f"{page_count} pages > max_pages={self.limits.max_pages}",
                )
            text_bytes = 0
            pages = []
            for index in range(page_count):
                page = document.get_page(index)
                try:
                    width, height = page.get_size()
                    text = _page_text(page)
                finally:
                    page.close()
                text_bytes += len(text.encode("utf-8"))
                if text_bytes > self.limits.max_text_bytes:
                    raise PdfError(
                        "text_cap",
                        f"more than max_text_bytes={self.limits.max_text_bytes}",
                    )
                pages.append(
                    Page(
                        page_number=index + 1,
                        width=width if width > 0 else None,
                        height=height if height > 0 else None,
                        blocks=tuple(split_blocks(text, index + 1)),
                    )
                )
            return ParsedDocument(media_type=PDF_MEDIA_TYPE, pages=tuple(pages))
