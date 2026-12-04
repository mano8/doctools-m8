"""The closed C-19 vocabularies: invocation kinds, statuses and output names."""

from __future__ import annotations

from typing import Final, Literal, get_args

__all__ = [
    "ATTESTATION_DOMAIN",
    "KINDS",
    "LEASE_GRACE_SECONDS",
    "MERGE_INPUTS",
    "OUTPUT_NAMES",
    "REQUIRED_OUTPUTS",
    "STATUSES",
    "Kind",
    "Status",
]

Kind = Literal["inspect", "parse", "merge", "ffprobe"]
KINDS: Final = frozenset(get_args(Kind))

Status = Literal[
    "done",
    "failed",
    "killed",
    "output_invalid",
    "input_invalid",
    "containment_failed",
    "unavailable",
    "storage_exhausted",
]
"""C-19's status set; A1 adds the last two. Only ``done`` is ever linked (T42a)."""
STATUSES: Final = frozenset(get_args(Status))

ATTESTATION_DOMAIN: Final = "m8.doctools.sandbox-attestation.v1"

LEASE_GRACE_SECONDS: Final = 60
"""
The grace after ``lease_until`` shared by the supervisor and every broker: a
broker waits for the status until ``lease_until`` + grace, and the sweep
removes nothing of an invocation before that point.
"""

MERGE_INPUTS: Final = (
    "in.document.partial.v1.json.gz",
    "in.ocr.json",
    "in.ocr-receipt.txt",
)
"""The ``merge`` inputs (D-47 OCR path; the receipt is amendment A2's)."""

OUTPUT_NAMES: Final[dict[str, frozenset[str]]] = {
    "inspect": frozenset({"result.json"}),
    "parse": frozenset(
        {"result.json", "document.v1.json.gz", "document.partial.v1.json.gz"}
    ),
    "merge": frozenset({"result.json", "document.v1.json.gz"}),
    "ffprobe": frozenset({"ffprobe.json"}),
}
"""The allowlisted outputs per kind; anything else in ``out/`` is deleted."""

REQUIRED_OUTPUTS: Final[dict[str, frozenset[str]]] = {
    "inspect": frozenset({"result.json"}),
    "parse": frozenset({"result.json", "document.v1.json.gz"}),
    "merge": frozenset({"result.json", "document.v1.json.gz"}),
    "ffprobe": frozenset({"ffprobe.json"}),
}
"""
Outputs a successful child must leave; a missing one is ``output_invalid``.

``parse`` always writes the final no-OCR envelope, and also the partial one
when pages need OCR: the broker takes the partial envelope only when OCR is
enabled for the run.
"""
