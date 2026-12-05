"""
``doctools_m8.provenance`` — the provenance verifier (``T42a``, media D-47).

Verification only: no seed, no filesystem access, no clock. It checks the
sandbox attestations of one document-run attempt and the gateway's OCR
receipt under the C-03 signed-object rule (through ``ai_sdk_m8.signed``;
this package implements no cryptography) and enforces the D-47 stage
graph:

* :func:`verify_attestation` — one ``done`` record of the expected parent
  (the documents broker's early refusal, and the inspection callback);
* :func:`read_parse_plan` — a verified ``parse``'s OCR plan from its
  ``result.json`` bytes, from which the caller recomputes
  ``ocr_options_hash``;
* :func:`verify_document_chain` — the whole chain, media-service's one
  authoritative check before activation.

Every refusal is a :class:`ProvenanceError` with a closed ``reason``.
Importing this package performs no I/O and needs no extra; verifying needs
the ``provenance`` extra.
"""

from doctools_m8.provenance._attestation import (
    Attestation,
    ParsePlan,
    read_parse_plan,
    verify_attestation,
)
from doctools_m8.provenance._chain import (
    MAX_CHAIN_RECORDS,
    ChainExpectations,
    VerifiedChain,
    verify_document_chain,
)
from doctools_m8.provenance._errors import REASONS, ProvenanceError, Reason
from doctools_m8.sandbox.manifest import ParentRef

__all__ = [
    "MAX_CHAIN_RECORDS",
    "REASONS",
    "Attestation",
    "ChainExpectations",
    "ParentRef",
    "ParsePlan",
    "ProvenanceError",
    "Reason",
    "VerifiedChain",
    "read_parse_plan",
    "verify_attestation",
    "verify_document_chain",
]
