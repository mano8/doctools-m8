"""The closed C-19 vocabularies: invocation kinds, statuses and output names."""

from __future__ import annotations

from typing import Final, Literal, get_args

__all__ = [
    "ATTESTATION_DOMAIN",
    "DONE_OUTPUTS",
    "KINDS",
    "LEASE_GRACE_SECONDS",
    "MERGE_INPUTS",
    "OUTPUT_NAMES",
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

MERGE_INPUTS: Final = ("in.document.partial.v1.json.gz", "in.ocr.json")
"""
The ``merge`` inputs, D-47's OCR path: the gateway receipt never enters the
sandbox (amendment A2 as revised); ``T42a`` links it outside.
"""

_RESULT: Final = "result.json"
_FINAL: Final = "document.v1.json.gz"
_PARTIAL: Final = "document.partial.v1.json.gz"

OUTPUT_NAMES: Final[dict[str, frozenset[str]]] = {
    "inspect": frozenset({_RESULT}),
    "parse": frozenset({_RESULT, _FINAL, _PARTIAL}),
    "merge": frozenset({_RESULT, _FINAL}),
    "ffprobe": frozenset({"ffprobe.json"}),
}
"""The allowlisted outputs per kind; anything else in ``out/`` is deleted."""

DONE_OUTPUTS: Final[dict[str, tuple[frozenset[str], ...]]] = {
    "inspect": (frozenset({_RESULT}),),
    "parse": (frozenset({_RESULT, _FINAL}), frozenset({_RESULT, _PARTIAL})),
    "merge": (frozenset({_RESULT, _FINAL}),),
    "ffprobe": (frozenset({"ffprobe.json"}),),
}
"""
The output sets a ``done`` child may leave, exactly; any other is
``output_invalid``.

``parse`` writes exactly one envelope (amendment A2 as revised), and the
supervisor publishes the partial one only when ``params.ocr_enabled`` is true.
"""
