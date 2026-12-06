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

**The plan** (amendment A2 as revised) is every page of a PDF that carries
no text block and was not filled by OCR — "no text layer". Nothing else is
planned: a low-density or faint page keeps its text layer (a blank-page or
density filter could take a faint scan for a blank page and silently lose
its text), and selecting more pages needs a C-19 amendment, because the
merge and the provenance verifier derive the plan from the partial envelope
alone. A text format is never planned.

**The merge** is a pure, deterministic function of the partial document and
the OCR result: each returned page is filled, in place, with blocks cut from
its Markdown by the parser's own splitter and marked ``source="ocr"``, so
page order and every other page are kept byte for byte. An OCR page outside
the plan means the OCR ran with other options than the plan's and is
refused (``ocr_mismatch``). A planned page the gateway did not return is the
per-page failure: it keeps no text and stays in :meth:`OcrPlanner.plan` of
the merged document (:meth:`OcrPlan.missing`), and the envelope that carries
it is ``partial``.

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
        """Every page with no text block and no OCR text, for a PDF only."""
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
        ``partial`` with each returned page filled from its OCR text.

        Raises :class:`OcrMergeError` when an OCR page is not planned (a page
        with text, already OCR'd, beyond the document, or repeated).
        """
        planned = set(self.plan(partial).pages)
        numbers = [page.index + 1 for page in ocr.pages]
        if len(set(numbers)) != len(numbers) or not set(numbers) <= planned:
            raise OcrMergeError("an OCR page is outside the plan")
        pages = list(partial.pages)
        for ocr_page, number in zip(ocr.pages, numbers, strict=True):
            blocks = split_blocks(ocr_page.markdown, number, source="ocr")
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
