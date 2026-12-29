"""The provenance verifier's one typed failure and its closed reason codes."""

from __future__ import annotations

from typing import Final, Literal, get_args

__all__ = ["REASONS", "ProvenanceError", "Reason"]

Reason = Literal[
    "malformed",
    "unknown_key",
    "signature_invalid",
    "payload_invalid",
    "foreign_parent",
    "not_done",
    "too_many_records",
    "duplicate_invocation",
    "duplicate_ordinal",
    "stage_missing",
    "stage_extra",
    "ordinal_order",
    "source_mismatch",
    "params_mismatch",
    "outputs_invalid",
    "result_invalid",
    "ocr_plan_skipped",
    "ocr_plan_incomplete",
    "expectation_missing",
    "receipt_issuer",
    "receipt_mismatch",
    "link_mismatch",
]
"""
Why a record, a receipt or a chain was refused.

* ``malformed``, ``unknown_key``, ``signature_invalid``, ``payload_invalid`` —
  the C-03 signed-object stages (size, encoding and canonical form; the
  ``kid``; the Ed25519 signature over the expected domain; the closed model);
* ``foreign_parent`` — a record of another parent or attempt;
* ``not_done`` — a record whose status is not ``done`` offered for use;
* ``too_many_records``, ``duplicate_invocation``, ``duplicate_ordinal``,
  ``stage_missing``, ``stage_extra``, ``ordinal_order`` — the stage graph;
* ``source_mismatch``, ``params_mismatch``, ``outputs_invalid``,
  ``result_invalid``, ``ocr_plan_skipped`` — the ``parse`` record;
* ``ocr_plan_incomplete`` — a run with OCR whose PDF plan is not every page
  (amendment A3, ``T50b``): a chain from a pre-A3 ``0.2.0`` sandbox, which
  planned only the pages without a text layer, is refused;
* ``expectation_missing`` — the OCR path without the caller's OCR
  expectations;
* ``receipt_issuer``, ``receipt_mismatch`` — the gateway receipt;
* ``link_mismatch`` — a digest that does not link two stages.
"""
REASONS: Final = frozenset(get_args(Reason))


class ProvenanceError(ValueError):
    """
    A record, a receipt or a chain was refused; ``reason`` says why.

    The message is a fixed sentence: no record, token, digest or key byte
    ever enters it, and every raise drops the causing exception.
    """

    def __init__(self, reason: Reason, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason: Reason = reason
