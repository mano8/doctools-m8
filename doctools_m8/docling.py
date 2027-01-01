"""
The ``[docling]`` extra: :class:`DoclingParser` (``T65``), optional and undeployed.

A :class:`~doctools_m8.protocols.DocumentParser` over Docling's standard PDF
pipeline (layout and table-structure models, **no OCR**: OCR is a gateway
capability, D-12). Unlike the text-layer :class:`~doctools_m8.pdf.PdfiumParser`,
its blocks carry the structure Docling detected: ``heading``, ``list``,
``table``, ``code`` and ``caption`` (D-28). It never drops text-layer text on
a model's guess: page headers and footers, and text inside a region the
layout model called a picture, are kept as blocks.

**Format fence (D-12).** It parses ``application/pdf`` only, the one D-12 V1
format Docling reads that the core does not already parse as text. Every
other declared media type, and any input whose bytes are not a PDF (a ZIP
container such as DOCX, XLSX or PPTX among them), raises
:class:`DoclingError` ``unsupported_format`` **before** Docling or PDFium is
given a byte. Docling's converter is also built with ``allowed_formats=[PDF]``.

**Runtime supply chain.** The models are fetched at image build and pinned by
commit and SHA-256 (:mod:`doctools_m8.docling_models`). The constructor:

1. refuses to run unless ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1``
   are set and in effect (``not_offline``), so nothing can download;
2. verifies the model tree against the lock (``model_integrity``), loads the
   models, then verifies them again. A file altered after build fails here,
   before any document is parsed;
3. builds Docling with ``enable_remote_services=False`` and
   ``allow_external_plugins=False``, so no third-party plugin is loaded.

``config`` (hence ``parse_revision``, C-07) records the pipeline settings, the
pinned model digests, the Docling and native-library versions and the machine
architecture; it never records a path, so two images built from the same
locks for the same architecture have the same ``parse_revision``. The image is
built for ``linux/amd64`` and ``linux/arm64`` from one shared lock
(``T65a``); the native libraries compute differently on each, so a document
gets a different ``parse_revision`` on each (:func:`parser_machine`).

Importing this module needs the ``docling`` extra.
"""

from __future__ import annotations

import io
import logging
import os
import platform
import stat
import sys
from collections.abc import Iterator, Mapping, Sequence
from importlib import metadata
from typing import Annotated, Final

import huggingface_hub.constants as hf_constants
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.exceptions import BaseError as DoclingBaseError

# The defining modules (the package re-exports them implicitly); the exact
# docling pin keeps these paths stable.
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.common.reference import ProvenanceItem
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.node import DocItem
from docling_core.types.doc.items.table.table import TableItem
from docling_core.types.doc.items.text import TextItem
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from doctools_m8 import __version__
from doctools_m8._jcs import canonicalize
from doctools_m8.docling_models import (
    ModelIntegrityError,
    ModelLock,
    load_lock,
    verify_models,
)
from doctools_m8.models import BBox, Block, BlockKind, Page, ParsedDocument
from doctools_m8.pdf import PDF_MEDIA_TYPE, pdfium_versions

__all__ = [
    "BBOX_DECIMALS",
    "DOCLING_MEDIA_TYPES",
    "DOCLING_THREADS_MAX",
    "OFFLINE_ENV",
    "RUNTIME_PACKAGES",
    "SINGLE_THREAD_MACHINES",
    "DoclingError",
    "DoclingLimits",
    "DoclingParser",
    "applied_threads",
    "parser_config",
    "parser_machine",
    "runtime_versions",
    "to_parsed_document",
]

_LOG = logging.getLogger(__name__)

DOCLING_MEDIA_TYPES: Final = frozenset({PDF_MEDIA_TYPE})
"""The D-12 V1 formats this parser accepts; everything else is ``unsupported_format``."""

DOCLING_THREADS_MAX: Final = 4
"""
The most torch intra-op threads a caller may set (``T65a``, accepted 2026-12-12).

Docling adds its own threads to this count; 4 keeps the peak below the
``nproc`` budget of a Docling sandbox kind (``T65`` decision 5: 32).
"""

SINGLE_THREAD_MACHINES: Final = frozenset({"aarch64", "arm64"})
"""
Machines where Docling runs on one torch thread, whatever ``threads`` asks.

On arm64, 4 threads did not always parse the fixtures byte-identically to 1
thread (2 CI runs in about 8 differed in the last digits of a table's box),
and they gained only about 1 s in 15. One thread there is reproducible and
has the lower address-space peak (decided 2026-12-29).
"""

BBOX_DECIMALS: Final = 2
"""
The decimals of a PDF point every box coordinate is rounded to (0.01 pt).

The layout and table models compute in single precision, and how the work is
split across threads can change a coordinate's last digits. Rounding to a
hundredth of a point (about 0.0035 mm) keeps the output stable at every
``threads`` value (decided 2026-12-29).
"""

_MACHINES: Final[Mapping[str, str]] = {
    "aarch64": "arm64",
    "arm64": "arm64",
    "amd64": "x86_64",
    "x86_64": "x86_64",
}
"""The names :func:`platform.machine` gives each supported architecture."""

OFFLINE_ENV: Final = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
"""Each must be ``1`` in the environment before Docling may run."""

RUNTIME_PACKAGES: Final = (
    "docling",
    "docling-core",
    "docling-ibm-models",
    "docling-parse",
    "huggingface-hub",
    "numpy",
    "opencv-python-headless",
    "pillow",
    "pypdfium2",
    "safetensors",
    "torch",
    "torchvision",
    "transformers",
)
"""Docling and the native libraries whose versions enter ``parser_config``."""

_PDF_MAGIC: Final = b"%PDF-"
_ZIP_MAGIC: Final = b"PK\x03\x04"
_HEADER_WINDOW: Final = 1024
_READ_STEP: Final = 64 * 1024

_KINDS: Final[Mapping[str, BlockKind]] = {
    "title": "heading",
    "section_header": "heading",
    "list_item": "list",
    "code": "code",
    "caption": "caption",
    "table": "table",
    "document_index": "table",
    "formula": "unknown",
}
"""Docling labels with a structural block kind; every other text label is ``text``."""

_PIPELINE: Final[Mapping[str, object]] = {
    "pipeline": "standard_pdf",
    "do_ocr": False,
    "table_structure": {"enabled": True, "mode": "accurate", "cell_matching": True},
    "layout": "layout_heron",
    "content_layers": ["body", "furniture"],
    "picture_text": "kept",
    "device": "cpu",
    "enrichments": [],
}
"""The pipeline settings this parser builds Docling with (part of ``config``)."""


class DoclingError(ValueError):
    """
    A document could not be parsed by :class:`DoclingParser`.

    ``code`` is one of ``unsupported_format`` (D-12's fence), ``not_a_file``,
    ``input_cap``, ``page_cap``, ``text_cap``, ``encrypted``, ``malformed``,
    ``model_integrity`` and ``not_offline``.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class DoclingLimits(BaseModel):
    """Ceilings of :class:`DoclingParser`; none of them changes the output."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    max_input_bytes: PositiveInt = 64 * 1024 * 1024
    max_pages: PositiveInt = 2000
    max_text_bytes: PositiveInt = 64 * 1024 * 1024
    threads: Annotated[int, Field(ge=1, le=DOCLING_THREADS_MAX)] = 1
    """
    Torch intra-op threads asked for, 1 to :data:`DOCLING_THREADS_MAX` (``T65a``).

    Docling adds its own threads to this count. On a machine of
    :data:`SINGLE_THREAD_MACHINES` (arm64) the parser applies 1 and logs it,
    so one setting serves both platforms (:func:`applied_threads`). Like every
    limit it is not in ``config``: with boxes rounded to
    :data:`BBOX_DECIMALS`, the fixtures parse byte-identically at 1 and twice
    at the ceiling, on x86_64 and on arm64 (``tests/test_docling.py``).
    """


def runtime_versions() -> dict[str, str]:
    """Docling's and its native libraries' versions, as ``parser_config`` records them."""
    versions = {name: metadata.version(name) for name in RUNTIME_PACKAGES}
    versions.update(pdfium_versions())
    return dict(sorted(versions.items()))


def parser_machine(machine: str | None = None) -> str:
    """
    The architecture ``config`` records: ``x86_64`` or ``arm64``.

    ``machine`` defaults to :func:`platform.machine`. Its spellings of one
    architecture (``aarch64`` on Linux, ``arm64`` elsewhere; ``AMD64``) give one
    value; any other machine is recorded lowercased. The models compute in
    single precision and the native kernels differ per architecture, so a
    ``parse_revision`` never covers a parse made on another one.
    """
    name = (platform.machine() if machine is None else machine).lower()
    return _MACHINES.get(name, name)


def parser_config(
    lock: ModelLock,
    versions: Mapping[str, str] | None = None,
    machine: str | None = None,
) -> dict[str, object]:
    """``config`` of :class:`DoclingParser`: pipeline, models, versions, machine."""
    return {
        **_PIPELINE,
        "formats": sorted(DOCLING_MEDIA_TYPES),
        "machine": parser_machine(machine),
        "models": lock.digests(),
        "versions": dict(versions if versions is not None else runtime_versions()),
    }


def _require_offline() -> None:
    for name in OFFLINE_ENV:
        if os.environ.get(name) != "1":
            raise DoclingError("not_offline", f"{name} must be 1")
    if not hf_constants.HF_HUB_OFFLINE:
        raise DoclingError("not_offline", "huggingface_hub is not in offline mode")


def _read_capped(path: str | os.PathLike[str], cap: int) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise DoclingError(
            "not_a_file", f"cannot open the input: {exc.strerror}"
        ) from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise DoclingError("not_a_file", "the input is not a regular file")
        if info.st_size > cap:
            raise DoclingError("input_cap", f"{info.st_size} bytes > {cap}")
        pieces: list[bytes] = []
        total = 0
        while piece := os.read(fd, min(_READ_STEP, cap + 1 - total)):
            pieces.append(piece)
            total += len(piece)
            if total > cap:
                raise DoclingError("input_cap", f"the input grew past {cap} bytes")
        return b"".join(pieces)
    finally:
        os.close(fd)


def _fence(data: bytes) -> None:
    """D-12: only PDF bytes go further; a ZIP container never does."""
    if data.startswith(_ZIP_MAGIC) or _PDF_MAGIC not in data[:_HEADER_WINDOW]:
        raise DoclingError("unsupported_format", "the input is not a PDF")


def _page_count(data: bytes) -> int:
    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        if exc.err_code == pdfium_c.FPDF_ERR_PASSWORD:
            raise DoclingError("encrypted", "the document needs a password") from None
        raise DoclingError("malformed", "PDFium cannot load the document") from None
    try:
        return len(document)
    finally:
        document.close()


# -- DoclingDocument -> ParsedDocument --------------------------------------


def _kind(item: DocItem) -> BlockKind:
    return _KINDS.get(str(item.label.value), "text")


def _text(item: DocItem, document: DoclingDocument) -> str | None:
    if isinstance(item, TableItem):
        return str(item.export_to_markdown(doc=document))
    if isinstance(item, TextItem):
        return str(item.text)
    return None


def _point(value: float) -> float:
    """``value`` rounded to :data:`BBOX_DECIMALS` decimals of a point."""
    return round(value, BBOX_DECIMALS)


def _bbox(provs: Sequence[ProvenanceItem], height: float | None) -> BBox | None:
    if height is None:
        return None
    boxes = [prov.bbox.to_bottom_left_origin(height) for prov in provs]
    return BBox(
        x0=_point(min(min(box.l, box.r) for box in boxes)),
        y0=_point(min(min(box.b, box.t) for box in boxes)),
        x1=_point(max(max(box.l, box.r) for box in boxes)),
        y1=_point(max(max(box.b, box.t) for box in boxes)),
    )


def _texted_items(document: DoclingDocument) -> Iterator[tuple[DocItem, str]]:
    """Every item with text, in reading order, pictures' children included."""
    items = document.iterate_items(
        traverse_pictures=True,
        included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE},
    )
    for item, _level in items:
        if not isinstance(item, DocItem):  # pragma: no cover - with_groups=False
            continue
        text = _text(item, document)
        if text is not None and text.strip():
            yield item, text


def _require_covered(item: DocItem, text: str) -> None:
    """Every non-blank character of ``text`` lies in one of its charspans."""
    covered = [False] * len(text)
    for prov in item.prov:
        start, end = prov.charspan
        if not 0 <= start <= end <= len(text):
            raise DoclingError(
                "malformed", f"{item.self_ref} has a charspan off its text"
            )
        covered[start:end] = [True] * (end - start)
    if any(not inside and not char.isspace() for inside, char in zip(covered, text)):
        raise DoclingError("malformed", f"{item.self_ref}'s charspans leave text out")


def _pieces(
    item: DocItem, text: str, page_count: int
) -> Iterator[tuple[int, str, list[ProvenanceItem]]]:
    """
    ``(page, text, provenance)``: one non-blank piece per page the item spans.

    A table's text is its Markdown export, which its charspans do not index:
    a table spanning pages is one block on its first page. Any other item is
    cut at its charspans, which must cover all of its text.
    """
    if not item.prov:
        raise DoclingError("malformed", f"{item.self_ref} has no provenance")
    pages = sorted({prov.page_no for prov in item.prov})
    outside = [number for number in pages if not 1 <= number <= page_count]
    if outside:
        raise DoclingError("malformed", f"{item.self_ref} is on page {outside[0]}")
    if len(pages) == 1:
        yield pages[0], text, list(item.prov)
        return
    yield from _spanned(item, text, pages[0])


def _spanned(
    item: DocItem, text: str, first: int
) -> Iterator[tuple[int, str, list[ProvenanceItem]]]:
    """The pieces of an item spanning pages; a table stays whole on ``first``."""
    if isinstance(item, TableItem):
        yield first, text, [prov for prov in item.prov if prov.page_no == first]
        return
    _require_covered(item, text)
    for prov in item.prov:
        start, end = prov.charspan
        if text[start:end].strip():
            yield prov.page_no, text[start:end], [prov]


def _page(
    number: int, document: DoclingDocument, height: float | None, blocks: list[Block]
) -> Page:
    item = document.pages.get(number)
    width = item.size.width if item is not None and item.size.width > 0 else None
    return Page(page_number=number, width=width, height=height, blocks=tuple(blocks))


def to_parsed_document(
    document: DoclingDocument, *, page_count: int, max_text_bytes: int
) -> ParsedDocument:
    """
    Map Docling's items, in reading order, onto ``page_count`` pages.

    No text-layer text is dropped on a model's guess: page headers and footers
    (Docling's furniture layer) are kept as ``text``, and so is text inside a
    region the layout model called a picture. A picture itself, and any other
    item without text, yields no block. An item spanning several pages yields
    one block per page, cut at its provenance charspans, which must cover its
    text (else ``malformed``); a table spanning pages is one block on its
    first page.
    """
    heights = {
        number: page.size.height if page.size.height > 0 else None
        for number, page in document.pages.items()
    }
    blocks: dict[int, list[Block]] = {number: [] for number in range(1, page_count + 1)}
    text_bytes = 0
    for item, text in _texted_items(document):
        for number, piece, provs in _pieces(item, text, page_count):
            text_bytes += len(piece.encode("utf-8"))
            if text_bytes > max_text_bytes:
                raise DoclingError("text_cap", f"more than {max_text_bytes} bytes")
            page_blocks = blocks[number]
            page_blocks.append(
                Block(
                    block_id=f"p{number}-b{len(page_blocks) + 1}",
                    page_number=number,
                    kind=_kind(item),
                    text=piece,
                    bbox=_bbox(provs, heights.get(number)),
                )
            )
    pages = (
        _page(number, document, heights.get(number), page_blocks)
        for number, page_blocks in blocks.items()
    )
    return ParsedDocument(media_type=PDF_MEDIA_TYPE, pages=tuple(pages))


# -- the parser -------------------------------------------------------------


def applied_threads(requested: int, machine: str | None = None) -> int:
    """
    The torch threads Docling runs with: ``requested``, or 1 on arm64.

    ``machine`` defaults to :func:`platform.machine`; a machine of
    :data:`SINGLE_THREAD_MACHINES`, in any case, gets 1.
    """
    machine = platform.machine() if machine is None else machine
    return 1 if machine.lower() in SINGLE_THREAD_MACHINES else requested


def _threads(requested: int) -> int:
    """:func:`applied_threads` on this machine, logged when it is not ``requested``."""
    applied = applied_threads(requested)
    if applied != requested:
        _LOG.warning(
            "docling threads: %d requested, %d applied on %s (reproducible output)",
            requested,
            applied,
            platform.machine(),
        )
    return applied


def _converter(models_root: str, threads: int) -> DocumentConverter:
    options = PdfPipelineOptions(
        artifacts_path=models_root,
        do_ocr=False,
        do_table_structure=True,
        table_structure_options=TableStructureOptions(
            mode=TableFormerMode.ACCURATE, do_cell_matching=True
        ),
        do_picture_classification=False,
        do_picture_description=False,
        do_code_enrichment=False,
        do_formula_enrichment=False,
        enable_remote_services=False,
        allow_external_plugins=False,
        accelerator_options=AcceleratorOptions(
            device=AcceleratorDevice.CPU, num_threads=threads
        ),
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )


def _verify(models_root: str, lock: ModelLock) -> None:
    try:
        verify_models(models_root, lock)
    except ModelIntegrityError as exc:
        raise DoclingError("model_integrity", exc.detail) from None


class DoclingParser:
    """
    The optional structural PDF parser (``T65``), behind :class:`DocumentParser`.

    Constructing it verifies and loads the pinned models; :meth:`parse` then
    needs no network and no file but its input.
    """

    name = "docling"

    def __init__(
        self,
        models_root: str | os.PathLike[str],
        *,
        limits: DoclingLimits | None = None,
        lock: ModelLock | None = None,
    ) -> None:
        _require_offline()
        self.limits = limits or DoclingLimits()
        self.lock = lock or load_lock()
        root = os.fspath(models_root)
        _verify(root, self.lock)
        versions = runtime_versions()
        self.version = f"{__version__}+docling.{versions['docling']}"
        self.config: Mapping[str, object] = parser_config(self.lock, versions)
        # The torch threads applied: ``limits.threads``, or 1 on arm64.
        self.threads = _threads(self.limits.threads)
        self._converter = _converter(root, self.threads)
        self._converter.initialize_pipeline(InputFormat.PDF)
        _verify(root, self.lock)

    def parse(
        self, path: str | os.PathLike[str], *, media_type: str = PDF_MEDIA_TYPE
    ) -> ParsedDocument:
        """Parse the PDF at ``path``; raise :class:`DoclingError` on any refusal."""
        if media_type not in DOCLING_MEDIA_TYPES:
            raise DoclingError("unsupported_format", f"{media_type!r}")
        data = _read_capped(path, self.limits.max_input_bytes)
        _fence(data)
        page_count = _page_count(data)
        if page_count > self.limits.max_pages:
            raise DoclingError(
                "page_cap", f"{page_count} pages > max_pages={self.limits.max_pages}"
            )
        try:
            result = self._converter.convert(
                DocumentStream(name="in.pdf", stream=io.BytesIO(data)),
                raises_on_error=False,
                max_num_pages=self.limits.max_pages,
                max_file_size=self.limits.max_input_bytes,
            )
        except DoclingBaseError:
            raise DoclingError(
                "malformed", "Docling cannot convert the document"
            ) from None
        if result.status != ConversionStatus.SUCCESS:
            raise DoclingError("malformed", f"Docling ended {result.status.value}")
        return to_parsed_document(
            result.document,
            page_count=page_count,
            max_text_bytes=self.limits.max_text_bytes,
        )


def _describe(models_root: str) -> dict[str, object]:
    """The parser identity an image would attest, without loading the models."""
    lock = load_lock()
    _verify(models_root, lock)
    versions = runtime_versions()
    return {
        "parser": DoclingParser.name,
        "parser_version": f"{__version__}+docling.{versions['docling']}",
        "config": parser_config(lock, versions),
    }


def main(argv: Sequence[str]) -> int:
    """``config MODELS_ROOT``: print the parser identity as JCS."""
    if len(argv) != 3 or argv[1] != "config":
        print(
            "usage: python -m doctools_m8.docling config MODELS_ROOT", file=sys.stderr
        )
        return 2
    try:
        body = _describe(argv[2])
    except DoclingError as exc:
        print(exc, file=sys.stderr)
        return 1
    sys.stdout.write(canonicalize(body).decode("utf-8") + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover - the command-line entry point
    sys.exit(main(sys.argv))
