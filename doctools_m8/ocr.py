"""
The OCR planner (``T50``): which pages need OCR, and the merge of its result.

OCR is a provider capability the deploying service reaches through the
gateway (D-12, D-31); this module makes no call. It runs **inside the
sandbox** (C-19, the media plan's D-47): :meth:`OcrPlanner.plan` in the
``parse`` job, which records the plan as ``result.json``'s ``ocr_pages``
beside the partial envelope, and :meth:`OcrPlanner.merge` in the ``merge``
job, so the broker never edits envelope content. The network call between
the two is the worker's, whole-document, with ``OcrOptions.pages`` set to
:attr:`OcrPlan.option_pages`.

**The plan** (amendment A3, ratified 2026-12-12) is every page of a PDF that
was not filled by OCR. OCR is a change of format (PDF to Markdown): with
OCR, every element of the file goes through it, the text layer included, so
text, tables and pictures all come from the same conversion. The sandbox
plans only when the run has ``params.ocr_enabled``; without it nothing is
sent, and the run reports :meth:`OcrPlanner.textless` (the pages without a
text layer) as before. A text format is never planned. The merge and the provenance
verifier derive the plan from the partial envelope alone, which is every
page.

**The merge** is a pure, deterministic function of the partial document and
the OCR result: each returned page's text-layer blocks are **replaced** by
blocks cut from its Markdown by the parser's own splitter and marked
``source="ocr"`` (``ocr = true``), so a page is never held twice, and page
order and every other page are kept byte for byte. An OCR page outside the
plan means the OCR ran with other options than the plan's and is refused
(``ocr_mismatch``). A planned page the gateway did not return is the
per-page failure: it keeps its text-layer blocks (``ocr = false``), stays in
:meth:`OcrPlanner.plan` of the merged document (:meth:`OcrPlan.missing`),
and the envelope that carries it is ``partial``. In a merged envelope, a
page with ``ocr = false`` is therefore a page whose OCR failed, and it may
carry text.

**One call.** The merge takes one OCR result, and one gateway call covers at
most ``AI_MAX_OCR_PAGES`` (100 by default), so the deploying service refuses
OCR for a longer PDF before any call (the media plan's ``T60``).

The OCR result is any object shaped like ``ai_sdk_m8.schemas.ocr.OcrResult``
(zero-based ``pages[].index``, ``pages[].markdown``), so the core needs no
``ai-sdk-m8``. Its bytes are the sandbox's to check: ``in.ocr.json`` is
consumed as exactly ``JCS(OcrResult)`` (``doctools_m8.sandbox._child``).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Annotated, Final, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, Strict, model_validator

from doctools_m8._blocks import split_blocks
from doctools_m8.models import Page, ParsedDocument

__all__ = [
    "OCR_MEDIA_TYPES",
    "OcrMergeError",
    "OcrPageLike",
    "OcrPlan",
    "OcrPlanner",
    "OcrResultLike",
]

OCR_MEDIA_TYPES: Final = frozenset({"application/pdf"})
"""The media types whose pages may be planned (D-12: OCR is for PDFs only)."""


class OcrPageLike(Protocol):
    """One OCR'd page: ``ai_sdk_m8.schemas.ocr.OcrPage``'s fields the merge reads."""

    @property
    def index(self) -> int:
        """The zero-based page index."""

    @property
    def markdown(self) -> str:
        """The page's recognized text."""


class OcrResultLike(Protocol):
    """An OCR result: ``ai_sdk_m8.schemas.ocr.OcrResult``'s shape."""

    @property
    def pages(self) -> Sequence[OcrPageLike]:
        """The returned pages, by strictly increasing ``index``."""


class OcrMergeError(ValueError):
    """The OCR result does not match the plan; ``code`` is ``ocr_mismatch``."""

    code: Final = "ocr_mismatch"


class OcrPlan(BaseModel):
    """The one-based page numbers to send to OCR, strictly increasing."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    pages: Annotated[tuple[Annotated[int, Field(ge=1)], ...], Strict(False)] = ()

    @model_validator(mode="after")
    def _increasing(self) -> Self:
        if any(a >= b for a, b in pairwise(self.pages)):
            raise ValueError("planned pages must be unique and strictly increasing")
        return self

    @property
    def option_pages(self) -> tuple[int, ...] | None:
        """
        ``OcrOptions.pages``: the plan, zero-based; ``None`` for an empty plan.

        The caller hashes ``OcrOptions(pages=option_pages)`` into the expected
        ``ocr_options_hash`` (the gateway plan's ``T14a``).
        """
        return tuple(number - 1 for number in self.pages) or None

    def missing(self, ocr: OcrResultLike) -> tuple[int, ...]:
        """The planned pages ``ocr`` did not return (the per-page failures)."""
        returned = {page.index + 1 for page in ocr.pages}
        return tuple(number for number in self.pages if number not in returned)


class OcrPlanner:
    """``plan`` in the sandbox ``parse`` job, ``merge`` in its ``merge`` job."""

    def plan(self, document: ParsedDocument) -> OcrPlan:
        """Every page not filled by OCR, text layer or not, for a PDF only (A3)."""
        if document.media_type not in OCR_MEDIA_TYPES:
            return OcrPlan()
        return OcrPlan(
            pages=tuple(page.page_number for page in document.pages if not page.ocr)
        )

    def textless(self, document: ParsedDocument) -> OcrPlan:
        """
        The PDF pages with no text block and no OCR text: amendment A2's plan.

        A run without OCR reports them as ``result.json``'s ``ocr_pages``
        (A3: without ``ocr_enabled`` nothing changes); they are never sent.
        """
        if document.media_type not in OCR_MEDIA_TYPES:
            return OcrPlan()
        return OcrPlan(
            pages=tuple(
                page.page_number
                for page in document.pages
                if not page.blocks and not page.ocr
            )
        )

    def merge(self, partial: ParsedDocument, ocr: OcrResultLike) -> ParsedDocument:
        """
        ``partial`` with each returned page's blocks replaced by its OCR text.

        A returned page whose OCR text is blank never replaces a text layer:
        a page with text-layer blocks keeps them and stays unfilled, so it is
        still planned (``missing``) and the envelope stays partial. A blank
        page with no text layer is filled with no blocks.

        Raises :class:`OcrMergeError` when an OCR page is not planned (a page
        already OCR'd, beyond the document, or repeated).
        """
        planned = set(self.plan(partial).pages)
        numbers = [page.index + 1 for page in ocr.pages]
        if len(set(numbers)) != len(numbers) or not set(numbers) <= planned:
            raise OcrMergeError("an OCR page is outside the plan")
        pages = list(partial.pages)
        for ocr_page, number in zip(ocr.pages, numbers, strict=True):
            blocks = split_blocks(ocr_page.markdown, number, source="ocr")
            if not blocks and pages[number - 1].blocks:
                continue
            pages[number - 1] = Page(
                page_number=number,
                width=pages[number - 1].width,
                height=pages[number - 1].height,
                ocr=True,
                blocks=tuple(blocks),
            )
        return ParsedDocument(
            media_type=partial.media_type,
            pages=tuple(pages),
            metadata=dict(partial.metadata),
        )
