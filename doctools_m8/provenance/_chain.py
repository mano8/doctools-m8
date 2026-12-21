"""
The D-47 stage graph of one document-run attempt (``T42a``).

The no-OCR path is one ``done`` ``parse`` whose attested input is the source
and whose attested output is the final envelope. The OCR path is a ``parse``
whose attested outputs hold the partial envelope, exactly one gateway
receipt, and exactly one ``merge`` linking the partial envelope's digest and
the receipt's ``result_sha256``. At most one ``inspect`` may precede the
``parse``. Every record names the expected parent; only ``done`` records are
linked; acceptance uses ordinals, the parent attempt, invocation ids and
digest links only, never a time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from doctools_m8.artifact import OcrExecution
from doctools_m8.provenance._attestation import (
    RESULT_NAME,
    Attestation,
    ParsePlan,
    read_parse_plan,
    signed_reason,
    verify_record,
)
from doctools_m8.provenance._errors import ProvenanceError
from doctools_m8.sandbox.custody import FileDigest
from doctools_m8.sandbox.manifest import MergeParams, ParentRef, ParseParams
from doctools_m8.sandbox.status import Runtime
from doctools_m8.sandbox.statuses import MERGE_INPUTS

if TYPE_CHECKING:
    from ai_sdk_m8.jobcontext import OcrReceiptPayload

__all__ = [
    "MAX_CHAIN_RECORDS",
    "ChainExpectations",
    "VerifiedChain",
    "verify_document_chain",
]

MAX_CHAIN_RECORDS: Final = 64
"""More records than any parent's ordinal cap could produce; refused unread."""
MAX_RECEIPTS: Final = 4

FINAL_NAME: Final = "document.v1.json.gz"
PARTIAL_NAME: Final = "document.partial.v1.json.gz"
_PARTIAL_INPUT, _OCR_INPUT = MERGE_INPUTS


@dataclass(frozen=True)
class ChainExpectations:
    """
    What the caller expects of one document-run attempt (media D-47 (4)).

    * ``expected_parent`` — the run, its id and its current claimed attempt;
    * ``source_sha256`` — the object's service-verified digest;
    * ``expected_object_id``, ``expected_ocr_enabled`` — the run's object and
      OCR setting, compared with the ``parse``'s attested ``params`` (A2);
    * ``expected_gateway_iss`` — ``ai-gateway/<deployment_id>``;
    * ``expected_profile_key``, ``expected_ocr_options_hash`` — required on
      the OCR path; the caller recomputes the hash from the attested plan
      (:func:`~doctools_m8.provenance.read_parse_plan`) and the run's
      options with ``ai-sdk-m8``'s implementation;
    * ``expected_execution_identity`` — compared when pinned.
    """

    expected_parent: ParentRef
    source_sha256: str
    expected_object_id: str
    expected_ocr_enabled: bool
    expected_gateway_iss: str
    expected_profile_key: str | None = None
    expected_ocr_options_hash: str | None = None
    expected_execution_identity: str | None = None


@dataclass(frozen=True)
class VerifiedChain:
    """
    A verified chain: its linked stages, receipt and final output.

    ``final_output`` is the digest activation persists, with
    :attr:`invocation_ids`, :attr:`kids` and :attr:`execution_id` (the
    verified chain identity). Each stage's ``runtime`` lets the caller
    compare the ``parse``'s with the envelope's ``producer``; its
    ``claimed_at``/``completed_at`` are audit metadata only.
    """

    parent: ParentRef
    inspect: Attestation | None
    parse: Attestation
    merge: Attestation | None
    receipt: OcrReceiptPayload | None
    plan: ParsePlan
    final_output: FileDigest

    @property
    def stages(self) -> tuple[Attestation, ...]:
        """The linked stages in graph order."""
        return tuple(s for s in (self.inspect, self.parse, self.merge) if s)

    @property
    def invocation_ids(self) -> tuple[str, ...]:
        """The linked invocations, in graph order."""
        return tuple(stage.invocation_id for stage in self.stages)

    @property
    def kids(self) -> tuple[str, ...]:
        """The sandbox key of each linked stage, in graph order."""
        return tuple(stage.kid for stage in self.stages)

    @property
    def execution_id(self) -> str | None:
        """The gateway receipt's ``execution_id``; ``None`` on the no-OCR path."""
        return self.receipt.execution_id if self.receipt else None

    @property
    def ocr_execution(self) -> OcrExecution | None:
        """The verified receipt's four fields, as the final envelope must carry."""
        return _ocr_execution(self.receipt) if self.receipt else None

    @property
    def parse_runtime(self) -> Runtime:
        """The ``parse`` supervisor's runtime, for the envelope's ``producer``."""
        return self.parse.runtime


@dataclass(frozen=True)
class _Stages:
    inspect: Attestation | None
    parse: Attestation
    merge: Attestation | None


def _ocr_execution(receipt: OcrReceiptPayload) -> OcrExecution:
    return OcrExecution(
        profile_key=receipt.profile_key,
        execution_identity=receipt.execution_identity,
        ocr_options_hash=receipt.ocr_options_hash,
        execution_id=receipt.execution_id,
    )


def _check_distinct(records: Sequence[Attestation]) -> None:
    ids = [record.invocation_id for record in records]
    if len(set(ids)) != len(ids):
        raise ProvenanceError("duplicate_invocation", "an invocation appears twice")
    ordinals = [record.ordinal for record in records if record.ordinal is not None]
    if len(set(ordinals)) != len(ordinals):
        raise ProvenanceError("duplicate_ordinal", "ordinals are not distinct")


def _one_of(done: Sequence[Attestation], kind: str) -> Attestation | None:
    found = [record for record in done if record.kind == kind]
    if len(found) > 1:
        raise ProvenanceError("stage_extra", f"more than one done {kind}")
    return found[0] if found else None


def _stages(done: Sequence[Attestation]) -> _Stages:
    if any(record.ordinal is None for record in done):
        raise ProvenanceError("payload_invalid", "a done record without an ordinal")
    if any(record.kind not in {"inspect", "parse", "merge"} for record in done):
        raise ProvenanceError("stage_extra", "a done record outside the graph")
    parse = _one_of(done, "parse")
    if parse is None:
        raise ProvenanceError("stage_missing", "no done parse")
    return _Stages(_one_of(done, "inspect"), parse, _one_of(done, "merge"))


def _before(first: Attestation, then: Attestation) -> None:
    if (first.ordinal or 0) >= (then.ordinal or 0):
        raise ProvenanceError("ordinal_order", f"{first.kind} after {then.kind}")


def _single_source(stage: Attestation, source_sha256: str) -> None:
    inputs = stage.record.inputs
    if len(inputs) != 1 or inputs[0].sha256 != source_sha256:
        raise ProvenanceError(
            "source_mismatch", f"the {stage.kind} input is not the source"
        )


def _check_parse(parse: Attestation, expected: ChainExpectations) -> None:
    _single_source(parse, expected.source_sha256)
    params = parse.params
    if (
        not isinstance(params, ParseParams)
        or params.object_id != expected.expected_object_id
        or params.ocr_enabled is not expected.expected_ocr_enabled
    ):
        raise ProvenanceError("params_mismatch", "the parse params are not the run's")
    if parse.output_names not in (
        frozenset({RESULT_NAME, FINAL_NAME}),
        frozenset({RESULT_NAME, PARTIAL_NAME}),
    ):
        raise ProvenanceError("outputs_invalid", "a parse publishes one envelope")


def _takes_ocr_path(parse: Attestation, plan: ParsePlan) -> bool:
    """The OCR path holds exactly when the partial envelope was published."""
    enabled = isinstance(parse.params, ParseParams) and parse.params.ocr_enabled
    if parse.output(PARTIAL_NAME) is not None:
        if not (enabled and plan.ocr_pages):
            raise ProvenanceError("outputs_invalid", "a partial without an OCR plan")
        return True
    if enabled and plan.ocr_pages:
        raise ProvenanceError("ocr_plan_skipped", "a final envelope skipped the plan")
    return False


def _require_every_page(parse: Attestation, plan: ParsePlan) -> None:
    """
    With OCR, a PDF's plan is every page (amendment A3, required by ``T50b``).

    The sandbox computes the plan and signs it; the verifier also requires
    it, so a chain from a pre-A3 sandbox (the textless pages only) is refused.
    """
    enabled = isinstance(parse.params, ParseParams) and parse.params.ocr_enabled
    if not enabled or plan.format != "pdf" or plan.pages == 0:
        return
    if plan.ocr_pages != tuple(range(1, plan.pages + 1)):
        raise ProvenanceError(
            "ocr_plan_incomplete", "an OCR run's PDF plan is not every page"
        )


def _verify_receipt(
    token: object, keys: Mapping[str, bytes], expected: ChainExpectations
) -> OcrReceiptPayload:
    """Verify the gateway receipt (C-01, domain ``m8.ai.ocr-receipt.v1``)."""
    from ai_sdk_m8.jobcontext import OcrReceiptPayload
    from ai_sdk_m8.signed import Domain, SignedObjectError, verify_object

    if not isinstance(token, str):
        raise ProvenanceError("malformed", "a receipt is a compact signed object")
    try:
        receipt = verify_object(
            token, domain=Domain.OCR_RECEIPT, public_keys=keys, model=OcrReceiptPayload
        )
    except SignedObjectError as exc:
        raise ProvenanceError(signed_reason(exc), "not a valid receipt") from None
    if receipt.iss != expected.expected_gateway_iss:
        raise ProvenanceError("receipt_issuer", "the receipt is another gateway's")
    _match_receipt(receipt, expected)
    return receipt


def _match_receipt(receipt: OcrReceiptPayload, expected: ChainExpectations) -> None:
    parent = expected.expected_parent
    pinned = expected.expected_execution_identity
    if (
        receipt.input_sha256 != expected.source_sha256
        or receipt.job_ref != parent.id
        or receipt.attempt != parent.attempt
        or receipt.profile_key != expected.expected_profile_key
        or receipt.ocr_options_hash != expected.expected_ocr_options_hash
        or (pinned is not None and receipt.execution_identity != pinned)
    ):
        raise ProvenanceError("receipt_mismatch", "the receipt is not this run's OCR")


def _same_file(digest: FileDigest | None, linked: FileDigest | None) -> bool:
    return (
        digest is not None
        and linked is not None
        and (digest.size_bytes, digest.sha256) == (linked.size_bytes, linked.sha256)
    )


def _check_merge(
    merge: Attestation, parse: Attestation, receipt: OcrReceiptPayload
) -> FileDigest:
    inputs = {item.name: item for item in merge.record.inputs}
    if len(merge.record.inputs) != len(MERGE_INPUTS) or set(inputs) != set(
        MERGE_INPUTS
    ):
        raise ProvenanceError("link_mismatch", "the merge inputs are not D-47's")
    if not _same_file(inputs[_PARTIAL_INPUT], parse.output(PARTIAL_NAME)):
        raise ProvenanceError("link_mismatch", "the merge read another partial")
    if inputs[_OCR_INPUT].sha256 != receipt.result_sha256:
        raise ProvenanceError("link_mismatch", "the merge read another OCR result")
    params = merge.params
    if not isinstance(params, MergeParams) or params.ocr_execution != _ocr_execution(
        receipt
    ):
        raise ProvenanceError(
            "params_mismatch", "the merge params are not the receipt's"
        )
    final = merge.output(FINAL_NAME)
    if final is None or merge.output_names != frozenset({RESULT_NAME, FINAL_NAME}):
        raise ProvenanceError("outputs_invalid", "a merge publishes the final envelope")
    return final


def _verified_records(
    attestations: Sequence[Mapping[str, object] | bytes],
    keys: Mapping[str, bytes],
    parent: ParentRef,
) -> list[Attestation]:
    if len(attestations) > MAX_CHAIN_RECORDS:
        raise ProvenanceError("too_many_records", "more records than any parent has")
    records = [
        verify_record(item, public_keys=keys, expected_parent=parent)
        for item in attestations
    ]
    _check_distinct(records)
    return records


def _ocr_chain(
    stages: _Stages,
    receipts: Sequence[str],
    keys: Mapping[str, bytes],
    expected: ChainExpectations,
) -> tuple[OcrReceiptPayload, FileDigest]:
    if (
        expected.expected_profile_key is None
        or expected.expected_ocr_options_hash is None
    ):
        raise ProvenanceError(
            "expectation_missing", "the OCR path needs its expectations"
        )
    if stages.merge is None or not receipts:
        raise ProvenanceError(
            "stage_missing", "the OCR path needs a receipt and a merge"
        )
    if len(receipts) > 1:
        raise ProvenanceError("stage_extra", "more than one receipt")
    receipt = _verify_receipt(receipts[0], keys, expected)
    _before(stages.parse, stages.merge)
    return receipt, _check_merge(stages.merge, stages.parse, receipt)


def _no_ocr_final(stages: _Stages, receipts: Sequence[str]) -> FileDigest:
    if stages.merge is not None or receipts:
        raise ProvenanceError("stage_extra", "the no-OCR path has no receipt or merge")
    final = stages.parse.output(FINAL_NAME)
    if final is None:  # pragma: no cover - _check_parse admits one envelope
        raise ProvenanceError("outputs_invalid", "the parse published no envelope")
    return final


def verify_document_chain(
    attestations: Sequence[Mapping[str, object] | bytes],
    receipts: Sequence[str],
    *,
    expected: ChainExpectations,
    parse_result: bytes,
    sandbox_keys: Mapping[str, bytes],
    gateway_receipt_keys: Mapping[str, bytes],
) -> VerifiedChain:
    """
    Verify one document-run attempt's provenance chain (media D-47 (4)).

    ``attestations`` are every status record the attempt produced (killed or
    failed ones included: each is verified, then ignored), each as the
    status file's **bytes** (only bytes pass the size cap and the strict
    parse; a decoded mapping is for records the caller already verified); ``receipts`` the
    gateway's compact OCR receipts; ``parse_result`` the bytes of the
    ``done`` ``parse``'s published ``result.json``, checked against its
    attested digest before they are read. Raises :class:`ProvenanceError`
    with a typed reason on anything else.
    """
    if len(receipts) > MAX_RECEIPTS:
        raise ProvenanceError("too_many_records", "more receipts than any run has")
    records = _verified_records(attestations, sandbox_keys, expected.expected_parent)
    stages = _stages([record for record in records if record.status == "done"])
    _check_parse(stages.parse, expected)
    if stages.inspect is not None:
        _single_source(stages.inspect, expected.source_sha256)
        _before(stages.inspect, stages.parse)
    plan = read_parse_plan(stages.parse, parse_result)
    ocr_path = _takes_ocr_path(stages.parse, plan)
    _require_every_page(stages.parse, plan)
    receipt: OcrReceiptPayload | None = None
    if ocr_path:
        receipt, final = _ocr_chain(stages, receipts, gateway_receipt_keys, expected)
    else:
        final = _no_ocr_final(stages, receipts)
    return VerifiedChain(
        parent=expected.expected_parent,
        inspect=stages.inspect,
        parse=stages.parse,
        merge=stages.merge,
        receipt=receipt,
        plan=plan,
        final_output=final,
    )
