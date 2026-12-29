"""The provenance verifier: attestations, the parse plan and the D-47 stage graph."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from ai_sdk_m8.jobcontext import OcrReceiptPayload
from ai_sdk_m8.schemas.ocr import OcrOptions, ocr_options_hash
from ai_sdk_m8.signed import (
    Domain,
    canonicalize,
    generate_seed,
    sign_object,
    sign_record,
)
from hypothesis import given, settings
from hypothesis import strategies as st

from doctools_m8.provenance import (
    MAX_CHAIN_RECORDS,
    REASONS,
    ChainExpectations,
    ParentRef,
    ProvenanceError,
    VerifiedChain,
    read_parse_plan,
    verify_attestation,
    verify_document_chain,
)
from doctools_m8.sandbox.status import Signer, StatusRecord
from tests.provenance_support import (
    EXECUTION_ID,
    FINAL,
    GATEWAY_KEYS,
    GATEWAY_SEED,
    OCR_JSON,
    SANDBOX,
    SANDBOX_KEYS,
    Built,
    Draft,
    clone,
    draft,
    file,
    parent,
    record,
    sha,
    uuid,
)

ROOT = Path(__file__).resolve().parents[1]
CRYPTO_IMPORT = re.compile(
    r"^\s*(from|import)\s+(cryptography|nacl|Crypto)\b|import_module\(.(cryptography|nacl)",
    re.MULTILINE,
)
PARENT = ParentRef(**parent())


def verify(built: Built, **overrides: Any) -> VerifiedChain:
    arguments: dict[str, Any] = {
        "expected": built.expected,
        "parse_result": built.result,
        "sandbox_keys": SANDBOX_KEYS,
        "gateway_receipt_keys": GATEWAY_KEYS,
    }
    arguments.update(overrides)
    return verify_document_chain(built.attestations, built.receipts, **arguments)


def refused(built: Built, **overrides: Any) -> str:
    with pytest.raises(ProvenanceError) as caught:
        verify(built, **overrides)
    assert caught.value.reason in REASONS
    return caught.value.reason


# -- accepted chains ----------------------------------------------------------


def test_the_ocr_chain_is_accepted() -> None:
    chain = verify(draft().build())
    assert chain.final_output.sha256 == sha(FINAL)
    assert [stage.kind for stage in chain.stages] == ["inspect", "parse", "merge"]
    assert chain.invocation_ids == (uuid(1), uuid(2), uuid(3))
    assert chain.kids == (SANDBOX.kid,) * 3
    assert chain.execution_id == EXECUTION_ID
    assert chain.ocr_execution is not None
    assert chain.ocr_execution.execution_id == EXECUTION_ID
    assert chain.plan.ocr_pages == (1, 2, 3)  # A3: every page
    assert chain.parse_runtime.declared_image_ref is not None
    assert chain.parent == PARENT
    assert chain.parse.record.claimed_at > 0  # audit metadata is returned


def test_the_no_ocr_chain_is_accepted() -> None:
    chain = verify(draft(ocr=False, inspect=False).build())
    assert chain.final_output.sha256 == sha(FINAL)
    assert chain.receipt is None and chain.merge is None
    assert chain.execution_id is None and chain.ocr_execution is None
    assert chain.invocation_ids == (uuid(1),)


def test_ocr_enabled_with_an_empty_plan_is_the_no_ocr_path() -> None:
    """A text format has no OCR plan (A3), so OCR enabled ends in the final."""
    value = draft(ocr=False, ocr_enabled=True, ocr_pages=())
    value.result.update(format="txt", parser="plaintext")
    chain = verify(value.build())
    assert chain.merge is None and chain.plan.ocr_pages == ()


def test_the_status_file_bytes_are_accepted() -> None:
    built = draft().build()
    chain = verify_document_chain(
        built.as_bytes(),
        built.receipts,
        expected=built.expected,
        parse_result=built.result,
        sandbox_keys=SANDBOX_KEYS,
        gateway_receipt_keys=GATEWAY_KEYS,
    )
    assert chain.merge is not None


def test_the_caller_recomputes_the_options_hash_from_the_attested_plan() -> None:
    """The media flow: verify the parse, read its plan, hash, verify the chain."""
    value = draft()
    built = value.build()
    parse = verify_attestation(
        built.attestations[1], public_keys=SANDBOX_KEYS, expected_parent=PARENT
    )
    plan = read_parse_plan(parse, built.result)
    assert plan.ocr_pages == (1, 2, 3)  # A3: every page
    options_hash = ocr_options_hash(
        OcrOptions(pages=tuple(p - 1 for p in plan.ocr_pages))
    )
    value.expect["expected_ocr_options_hash"] = options_hash
    value.receipt["ocr_options_hash"] = options_hash  # type: ignore[index]
    value.merge["params"]["ocr_execution"]["ocr_options_hash"] = options_hash  # type: ignore[index]
    assert verify(value.build()).receipt.ocr_options_hash == options_hash  # type: ignore[union-attr]


def test_killed_and_failed_records_are_verified_then_ignored() -> None:
    value = draft()
    value.parse["ordinal"] = 4
    value.parse["invocation_id"] = uuid(4)
    value.merge.update(ordinal=6, invocation_id=uuid(6))  # type: ignore[union-attr]
    value.others = [
        record("parse", 2, status="killed", kill_reason="lease"),
        record("parse", 3, status="failed"),
        record("merge", 5, status="output_invalid"),
    ]
    chain = verify(value.build())
    assert chain.parse.ordinal == 4 and chain.merge.ordinal == 6  # type: ignore[union-attr]


@pytest.mark.parametrize("status", ["unavailable", "storage_exhausted"])
def test_a1_statuses_are_never_linked(status: str) -> None:
    value = draft()
    value.parse["status"] = status
    assert refused(value.build()) == "stage_missing"
    value = draft()
    value.parse["ordinal"] = 9
    value.merge["ordinal"] = 10  # type: ignore[index]
    value.others = [record("parse", 2, status=status, invocation_id=uuid(20))]
    assert verify(value.build()).parse.ordinal == 9


def test_times_are_never_used_for_acceptance() -> None:
    value = draft()
    value.inspect["claimed_at"] = 9_000_000_000  # type: ignore[index]
    value.inspect["completed_at"] = 0  # type: ignore[index]
    value.parse["produced_at"] = "1970-01-01T00:00:00Z"
    value.parse["claimed_at"] = 0
    value.merge["produced_at"] = "2999-12-31T23:59:59Z"  # type: ignore[index]
    value.merge["completed_at"] = 1  # type: ignore[index]
    value.receipt["produced_at"] = 0  # type: ignore[index]
    verify(value.build())


def test_times_cannot_rescue_an_inconsistent_ordinal() -> None:
    value = draft()
    value.merge["ordinal"] = 1  # type: ignore[index]
    value.inspect["ordinal"] = 4  # type: ignore[index]
    value.merge["claimed_at"] = 9_000_000_000  # type: ignore[index]
    assert refused(value.build()) == "ordinal_order"


# -- single-field mutations ---------------------------------------------------

Mutation = Callable[[Draft], None]


def _set(path: str, value: object) -> Mutation:
    """Set ``stage.key[.key...]`` (a stage name, ``result`` or ``expect``)."""

    def mutate(target: Draft) -> None:
        stage, *keys = path.split(".")
        node: Any = getattr(target, stage)
        for key in keys[:-1]:
            node = node[int(key)] if key.isdigit() else node[key]
        last = keys[-1]
        if last.isdigit():
            node[int(last)] = value
        else:
            node[last] = value

    return mutate


def _expect_parent(**fields: object) -> Mutation:
    def mutate(target: Draft) -> None:
        target.expect["expected_parent"] = ParentRef(**{**parent(), **fields})

    return mutate


def _drop_output(stage: str, name: str) -> Mutation:
    def mutate(target: Draft) -> None:
        body = getattr(target, stage)
        body["outputs"] = [o for o in body["outputs"] if o["name"] != name]

    return mutate


def _add_output(stage: str, name: str) -> Mutation:
    def mutate(target: Draft) -> None:
        getattr(target, stage)["outputs"].append(file(name, b"extra"))

    return mutate


def _pin_result(target: Draft) -> None:
    target.result_digest_follows = False
    target.parse["outputs"][0]["sha256"] = "0" * 64


OTHER_SHA = "f" * 64

COMMON: dict[str, Mutation] = {
    "parse input": _set("parse.inputs.0.sha256", OTHER_SHA),
    "parse two inputs": lambda d: d.parse["inputs"].append(file("in.txt", b"x")),
    "parse object_id": _set("parse.params.object_id", "obj-2"),
    "parse ocr_enabled": lambda d: d.parse["params"].update(
        ocr_enabled=not d.parse["params"]["ocr_enabled"]
    ),
    "parse no params": _set("parse.params", None),
    "parse parent attempt": _set("parse.parent.attempt", 1),
    "parse parent id": _set("parse.parent.id", "run-2"),
    "parse parent type": _set("parse.parent.type", "core_job"),
    "parse status": _set("parse.status", "killed"),
    "parse kind": _set("parse.kind", "ffprobe"),
    "parse no result": _drop_output("parse", "result.json"),
    "parse extra output": _add_output("parse", "ffprobe.json"),
    "parse result digest": _pin_result,
    "inspect input": _set("inspect.inputs.0.sha256", OTHER_SHA),
    "inspect ordinal": _set("inspect.ordinal", 30),
    "inspect parent": _set("inspect.parent.attempt", 3),
    "inspect is a second parse": _set("inspect.kind", "parse"),
    "inspect is a merge": _set("inspect.kind", "merge"),
    "inspect same invocation": lambda d: d.inspect.update(  # type: ignore[union-attr]
        invocation_id=d.parse["invocation_id"]
    ),
    "inspect same ordinal": lambda d: d.inspect.update(  # type: ignore[union-attr]
        ordinal=d.parse["ordinal"]
    ),
    "result source": _set("result.source_sha256", OTHER_SHA),
    "result kind": _set("result.kind", "merge"),
    "result status": _set("result.status", "error"),
    "result extra field": _set("result.extra", 1),
    "result unordered plan": _set("result.ocr_pages", [3, 1]),
    "result page past the end": _set("result.ocr_pages", [99]),
    "result page zero": _set("result.ocr_pages", [0]),
    "expect source": _set("expect.source_sha256", OTHER_SHA),
    "expect object": _set("expect.expected_object_id", "obj-2"),
    "expect ocr_enabled": lambda d: d.expect.update(
        expected_ocr_enabled=not d.expect["expected_ocr_enabled"]
    ),
    "expect attempt": _expect_parent(attempt=3),
    "expect run": _expect_parent(id="run-2"),
    "expect parent type": _expect_parent(type="core_job"),
}

OCR_ONLY: dict[str, Mutation] = {
    "parse partial digest": _set("parse.outputs.1.sha256", OTHER_SHA),
    "parse partial size": _set("parse.outputs.1.size_bytes", 1),
    "parse both envelopes": _add_output("parse", "document.v1.json.gz"),
    "parse ocr disabled with a partial": lambda d: (
        d.parse["params"].update(ocr_enabled=False),
        d.expect.update(expected_ocr_enabled=False),
    ),
    "result empty plan": _set("result.ocr_pages", []),
    "merge partial input": _set("merge.inputs.0.sha256", OTHER_SHA),
    "merge ocr input": _set("merge.inputs.1.sha256", OTHER_SHA),
    "merge input name": _set("merge.inputs.1.name", "in.ocr-receipt.txt"),
    "merge third input": lambda d: d.merge["inputs"].append(file("in.x", b"x")),  # type: ignore[index]
    "merge profile": _set("merge.params.ocr_execution.profile_key", "ocr-other"),
    "merge identity": _set("merge.params.ocr_execution.execution_identity", "1" * 32),
    "merge hash": _set("merge.params.ocr_execution.ocr_options_hash", OTHER_SHA),
    "merge execution": _set("merge.params.ocr_execution.execution_id", uuid(99)),
    "merge no params": _set("merge.params", None),
    "merge parent": _set("merge.parent.attempt", 1),
    "merge ordinal": _set("merge.ordinal", 1),
    "merge same ordinal as parse": lambda d: d.merge.update(  # type: ignore[union-attr]
        ordinal=d.parse["ordinal"]
    ),
    "merge status": _set("merge.status", "failed"),
    "merge kind": _set("merge.kind", "ffprobe"),
    "merge no final": _drop_output("merge", "document.v1.json.gz"),
    "merge extra output": _add_output("merge", "document.partial.v1.json.gz"),
    "merge replays the parse": lambda d: d.merge.update(  # type: ignore[union-attr]
        invocation_id=d.parse["invocation_id"]
    ),
    "receipt iss": _set("receipt.iss", "ai-gateway/" + uuid(7)),
    "receipt input": _set("receipt.input_sha256", OTHER_SHA),
    "receipt job_ref": _set("receipt.job_ref", "run-2"),
    "receipt attempt": _set("receipt.attempt", 1),
    "receipt profile": _set("receipt.profile_key", "ocr-other"),
    "receipt options hash": _set("receipt.ocr_options_hash", OTHER_SHA),
    "receipt identity": _set("receipt.execution_identity", "1" * 32),
    "receipt result": _set("receipt.result_sha256", OTHER_SHA),
    "receipt execution": _set("receipt.execution_id", uuid(98)),
    "no receipt": lambda d: setattr(d, "receipt", None),
    "no merge": lambda d: setattr(d, "merge", None),
    "expect profile": _set("expect.expected_profile_key", "ocr-other"),
    "expect options hash": _set("expect.expected_ocr_options_hash", OTHER_SHA),
    "expect identity": _set("expect.expected_execution_identity", "1" * 32),
    "expect iss": _set("expect.expected_gateway_iss", "ai-gateway/" + uuid(8)),
    "expect no profile": _set("expect.expected_profile_key", None),
    "expect no options hash": _set("expect.expected_ocr_options_hash", None),
}

NO_OCR_ONLY: dict[str, Mutation] = {
    "parse final digest": _set("parse.outputs.1.sha256", OTHER_SHA),
    "parse skipped its plan": lambda d: (
        d.parse["params"].update(ocr_enabled=True),
        d.expect.update(expected_ocr_enabled=True),
        d.result.update(ocr_pages=[2]),
    ),
    "a stray merge": lambda d: setattr(d, "merge", draft().merge),
    "a stray receipt": lambda d: setattr(d, "receipt", draft().receipt),
}


def _changes_final(name: str) -> bool:
    """Mutations that alter the final digest rather than break the chain."""
    return name == "parse final digest"


@pytest.mark.parametrize("name", sorted({**COMMON, **OCR_ONLY}))
def test_every_ocr_chain_mutation_is_refused(name: str) -> None:
    value = draft()
    {**COMMON, **OCR_ONLY}[name](value)
    refused(value.build())


@pytest.mark.parametrize("name", sorted({**COMMON, **NO_OCR_ONLY}))
def test_every_no_ocr_chain_mutation_is_refused(name: str) -> None:
    value = draft(ocr=False)
    {**COMMON, **NO_OCR_ONLY}[name](value)
    if _changes_final(name):
        assert verify(value.build()).final_output.sha256 == OTHER_SHA
    else:
        refused(value.build())


SMALL_PAGES = 12


@st.composite
def chains(draw: st.DrawFn) -> Draft:
    ocr = draw(st.booleans())
    pages = draw(st.integers(min_value=1, max_value=SMALL_PAGES))
    # A3: the OCR path's plan is every page. The no-OCR path: OCR disabled,
    # or enabled with an empty plan (a text format).
    enabled = ocr or draw(st.booleans())
    value = draft(
        ocr=ocr,
        inspect=draw(st.booleans()),
        pages=pages,
        ocr_pages=tuple(range(1, pages + 1)) if ocr else (),
        first=draw(st.integers(min_value=1, max_value=4)),
        ocr_enabled=enabled,
    )
    if enabled and not ocr:  # T50b: only a text format has no plan with OCR
        value.result.update(format="txt", parser="plaintext")
    return value


@settings(max_examples=60, deadline=None)
@given(chains(), st.data())
def test_generated_chains_verify_and_refuse_every_mutation(
    value: Draft, data: st.DataObject
) -> None:
    verify(clone(value).build())
    pool = {**COMMON, **(OCR_ONLY if value.ocr else NO_OCR_ONLY)}
    names = [n for n in sorted(pool) if value.inspect or not n.startswith("inspect")]
    names = [n for n in names if not _changes_final(n)]
    name = data.draw(st.sampled_from(names))
    mutated = clone(value)
    pool[name](mutated)
    with pytest.raises(ProvenanceError):
        verify(mutated.build())


# -- named refusals -----------------------------------------------------------


def test_a_previous_attempts_parse_is_refused() -> None:
    value = draft(inspect=False)
    value.others = [record("parse", 7, parent=parent(attempt=1))]
    assert refused(value.build()) == "foreign_parent"


def test_a_receipt_for_another_job_ref_with_a_matching_digest_is_refused() -> None:
    value = draft()
    value.receipt["job_ref"] = "run-2"  # type: ignore[index]
    assert refused(value.build()) == "receipt_mismatch"


def test_a_receipt_from_another_gateway_is_refused() -> None:
    value = draft()
    value.receipt["iss"] = "ai-gateway/" + uuid(5)  # type: ignore[index]
    assert refused(value.build()) == "receipt_issuer"


def test_an_unpinned_execution_identity_is_not_compared() -> None:
    value = draft()
    value.expect["expected_execution_identity"] = None
    value.receipt["execution_identity"] = "1" * 32  # type: ignore[index]
    value.merge["params"]["ocr_execution"]["execution_identity"] = "1" * 32  # type: ignore[index]
    verify(value.build())


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        (_set("parse.params.object_id", "obj-2"), "params_mismatch"),
        (_set("merge.params.ocr_execution.execution_id", uuid(9)), "params_mismatch"),
        (_set("result.ocr_pages", []), "outputs_invalid"),
        (_set("merge.inputs.1.sha256", "f" * 64), "link_mismatch"),
        (_set("merge.ordinal", 1), "duplicate_ordinal"),
        (_set("merge.invocation_id", uuid(2)), "duplicate_invocation"),
        (_set("merge.kind", "ffprobe"), "stage_extra"),
        (lambda d: setattr(d, "merge", None), "stage_missing"),
        (_set("expect.expected_ocr_options_hash", None), "expectation_missing"),
        (_pin_result, "link_mismatch"),
        (_set("result.source_sha256", "f" * 64), "result_invalid"),
        (_set("inspect.inputs.0.sha256", "f" * 64), "source_mismatch"),
    ],
)
def test_reasons_are_typed(mutation: Mutation, reason: str) -> None:
    value = draft()
    mutation(value)
    assert refused(value.build()) == reason


def test_a_parse_that_skipped_its_ocr_plan_is_refused() -> None:
    value = draft(ocr=False, ocr_enabled=True)
    assert refused(value.build()) == "ocr_plan_skipped"


# -- with OCR, a PDF's plan is every page (T50b) ----------------------------------


def _ocr_run(value: Draft) -> Draft:
    value.parse["params"].update(ocr_enabled=True)
    value.expect.update(expected_ocr_enabled=True)
    return value


@pytest.mark.parametrize(
    "plan",
    [(1, 2), (2, 3), (1, 3), (2,)],
    ids=["missing the last", "missing the first", "a gap", "pre-A3 textless only"],
)
def test_an_ocr_plan_that_is_not_every_page_is_refused(plan: tuple[int, ...]) -> None:
    value = draft(pages=3, ocr_pages=plan)
    assert refused(value.build()) == "ocr_plan_incomplete"


def test_an_ocr_run_of_a_pdf_with_no_plan_is_refused() -> None:
    """A 0.2.0 sandbox planned nothing for an all-text PDF: refused now."""
    value = _ocr_run(draft(ocr=False, ocr_pages=()))
    assert refused(value.build()) == "ocr_plan_incomplete"


def test_every_page_and_the_paths_without_a_pdf_plan_are_accepted() -> None:
    whole = verify(draft(pages=3, ocr_pages=(1, 2, 3)).build())
    assert whole.plan.ocr_pages == (1, 2, 3) and whole.plan.format == "pdf"
    text = _ocr_run(draft(ocr=False, ocr_pages=()))
    text.result.update(format="txt", parser="plaintext")
    assert verify(text.build()).merge is None
    disabled = verify(draft(ocr=False, ocr_enabled=False, ocr_pages=()).build())
    assert disabled.merge is None and disabled.plan.ocr_pages == ()


def test_a_second_receipt_is_refused() -> None:
    built = draft().build()
    built.receipts.append(built.receipts[0])
    assert refused(built) == "stage_extra"


def test_too_many_records_or_receipts_are_refused_unread() -> None:
    built = draft().build()
    built.attestations = [{}] * (MAX_CHAIN_RECORDS + 1)
    assert refused(built) == "too_many_records"
    built = draft().build()
    built.receipts = ["x"] * 5
    assert refused(built) == "too_many_records"


def test_a_receipt_that_is_not_a_string_is_malformed() -> None:
    built = draft().build()
    built.receipts = [{"record": {}}]  # type: ignore[list-item]
    assert refused(built) == "malformed"


def test_a_done_record_without_an_ordinal_is_refused() -> None:
    value = draft(inspect=False)
    del value.parse["ordinal"]
    assert refused(value.build()) == "payload_invalid"


def test_a_non_done_record_without_an_ordinal_is_ignored() -> None:
    value = draft(inspect=False)
    other = record("parse", 8, status="input_invalid", invocation_id=uuid(40))
    del other["ordinal"], other["kind"]
    value.others = [other]
    verify(value.build())


# -- domains, keys and encodings ----------------------------------------------


def test_an_attestation_presented_as_a_receipt_is_refused_by_domain() -> None:
    built = draft().build()
    status = StatusRecord.model_validate_json(canonicalize(draft().parse))
    built.receipts = [
        sign_object(status, domain=Domain.SANDBOX_ATTESTATION, seed=SANDBOX._seed)
    ]
    keys = {**GATEWAY_KEYS, **SANDBOX_KEYS}
    assert refused(built, gateway_receipt_keys=keys) == "signature_invalid"


def test_a_receipt_presented_as_an_attestation_is_refused_by_domain() -> None:
    payload = OcrReceiptPayload.model_validate(draft().receipt)
    signed = sign_record(payload, domain=Domain.OCR_RECEIPT, seed=GATEWAY_SEED)
    keys = {**GATEWAY_KEYS, **SANDBOX_KEYS}
    with pytest.raises(ProvenanceError) as caught:
        verify_attestation(signed, public_keys=keys, expected_parent=PARENT)
    assert caught.value.reason == "signature_invalid"


def test_a_record_signed_by_an_unconfigured_key_is_refused() -> None:
    other = Signer(generate_seed())
    body = draft().parse | {"kid": other.kid}
    signed = other.sign(StatusRecord.model_validate_json(canonicalize(body)))
    with pytest.raises(ProvenanceError) as caught:
        verify_attestation(signed, public_keys=SANDBOX_KEYS, expected_parent=PARENT)
    assert caught.value.reason == "unknown_key"


def test_a_receipt_signed_by_an_unconfigured_key_is_refused() -> None:
    built = draft().build()
    assert refused(built, gateway_receipt_keys={}) == "unknown_key"


def test_a_tampered_record_is_refused() -> None:
    signed = draft().build().attestations[1]
    signed["record"] = dict(signed["record"]) | {"ordinal": 5}  # type: ignore[arg-type]
    with pytest.raises(ProvenanceError) as caught:
        verify_attestation(signed, public_keys=SANDBOX_KEYS, expected_parent=PARENT)
    assert caught.value.reason == "signature_invalid"


def test_a_signed_payload_outside_the_status_model_is_refused() -> None:
    payload = {"v": 1, "typ": Domain.SANDBOX_ATTESTATION.value, "kid": SANDBOX.kid}
    signed = sign_record(payload, domain=Domain.SANDBOX_ATTESTATION, seed=SANDBOX._seed)
    with pytest.raises(ProvenanceError) as caught:
        verify_attestation(signed, public_keys=SANDBOX_KEYS, expected_parent=PARENT)
    assert caught.value.reason == "payload_invalid"


@pytest.mark.parametrize(
    "data",
    [b"x" * (32 * 1024 + 1), b"{not json", b"[1, 2]", b'{"a": 1, "a": 2}'],
)
def test_malformed_status_bytes_are_refused(data: bytes) -> None:
    with pytest.raises(ProvenanceError) as caught:
        verify_attestation(data, public_keys=SANDBOX_KEYS, expected_parent=PARENT)
    assert caught.value.reason == "malformed"


def test_a_forged_duplicate_key_is_refused_through_the_bytes_form() -> None:
    """
    T42b: a genuine status file with a forged ``kid`` placed before the real
    one. ``json.loads`` keeps the last value, so the decoded mapping still
    verifies; the bytes form, which callers must use for untrusted files,
    refuses it before any signature is checked.
    """
    genuine = draft().build().as_bytes()[0]
    assert genuine.startswith(b'{"kid":')
    forged = b'{"kid":"forged",' + genuine[1:]
    decoded = json.loads(forged)
    assert (
        verify_attestation(
            decoded, public_keys=SANDBOX_KEYS, expected_parent=PARENT
        ).kid
        == SANDBOX.kid
    )
    with pytest.raises(ProvenanceError) as caught:
        verify_attestation(forged, public_keys=SANDBOX_KEYS, expected_parent=PARENT)
    assert caught.value.reason == "malformed"
    built = draft().build()
    attestations = list(built.as_bytes())
    attestations[0] = b'{"kid":"forged",' + attestations[0][1:]
    with pytest.raises(ProvenanceError) as caught:
        verify_document_chain(
            attestations,
            built.receipts,
            expected=built.expected,
            parse_result=built.result,
            sandbox_keys=SANDBOX_KEYS,
            gateway_receipt_keys=GATEWAY_KEYS,
        )
    assert caught.value.reason == "malformed"


def test_verify_attestation_requires_done_and_the_parent() -> None:
    value = draft()
    value.parse["status"] = "killed"
    value.parse["kill_reason"] = "lease"
    killed = value.build().attestations[1]
    with pytest.raises(ProvenanceError) as caught:
        verify_attestation(killed, public_keys=SANDBOX_KEYS, expected_parent=PARENT)
    assert caught.value.reason == "not_done"
    done = draft().build().attestations[0]
    other = ParentRef(**parent(attempt=3))
    with pytest.raises(ProvenanceError) as caught:
        verify_attestation(done, public_keys=SANDBOX_KEYS, expected_parent=other)
    assert caught.value.reason == "foreign_parent"
    attestation = verify_attestation(
        done, public_keys=SANDBOX_KEYS, expected_parent=PARENT
    )
    assert attestation.kind == "inspect" and attestation.params is None


# -- the parse plan -----------------------------------------------------------


def _parse(value: Draft) -> tuple[Any, bytes]:
    built = value.build()
    index = 1 if value.inspect else 0
    attestation = verify_attestation(
        built.attestations[index], public_keys=SANDBOX_KEYS, expected_parent=PARENT
    )
    return attestation, built.result


def test_the_plan_is_read_only_from_a_done_parse() -> None:
    built = draft().build()
    inspect = verify_attestation(
        built.attestations[0], public_keys=SANDBOX_KEYS, expected_parent=PARENT
    )
    with pytest.raises(ProvenanceError) as caught:
        read_parse_plan(inspect, built.result)
    assert caught.value.reason == "not_done"


def test_the_plan_bytes_must_be_the_attested_ones() -> None:
    attestation, result = _parse(draft())
    for data in (result + b" ", result[:-1] + b"]"):
        with pytest.raises(ProvenanceError) as caught:
            read_parse_plan(attestation, data)
        assert caught.value.reason == "link_mismatch"


def test_a_plan_without_result_json_is_refused() -> None:
    value = draft(inspect=False)
    value.parse["outputs"] = [file("document.v1.json.gz", FINAL)]
    attestation, result = _parse(value)
    with pytest.raises(ProvenanceError) as caught:
        read_parse_plan(attestation, result)
    assert caught.value.reason == "outputs_invalid"


@pytest.mark.parametrize(
    "result",
    [
        b"{not json",
        b"[" + b"1," * 60 + b"1]",
        canonicalize({"v": 1, "ocr_pages": [1] * 51}),
        b'{"v": true}',
    ],
)
def test_an_undecodable_or_oversized_plan_is_refused(result: bytes) -> None:
    value = draft(inspect=False)
    attestation, _ = _parse(value)
    record_ = attestation.record
    outputs = tuple(
        o.model_copy(update={"size_bytes": len(result), "sha256": sha(result)})
        if o.name == "result.json"
        else o
        for o in record_.outputs
    )
    forged = type(attestation)(record_.model_copy(update={"outputs": outputs}))
    with pytest.raises(ProvenanceError) as caught:
        read_parse_plan(forged, result)
    assert caught.value.reason == "result_invalid"


def test_the_parse_record_without_caps_has_no_plan() -> None:
    attestation, result = _parse(draft(inspect=False))
    forged = type(attestation)(attestation.record.model_copy(update={"caps": None}))
    with pytest.raises(ProvenanceError):
        read_parse_plan(forged, result)


# -- packaging ----------------------------------------------------------------


def test_importing_the_verifier_needs_no_extra_and_performs_no_io() -> None:
    script = (
        "import sys, pydantic\n"
        "class _Warm(pydantic.BaseModel):\n"
        "    x: int = 0\n"
        "events = []\n"
        "def hook(event, args):\n"
        "    if event == 'open' and not str(args[0]).endswith(('.py', '.pyc')):\n"
        "        events.append((event, str(args[0])))\n"
        "    elif event.split('.')[0] in {'socket', 'subprocess', 'shutil'}:\n"
        "        events.append((event,))\n"
        "sys.addaudithook(hook)\n"
        "import doctools_m8.provenance\n"
        "assert not events, events\n"
        "assert 'ai_sdk_m8' not in sys.modules\n"
        "assert 'cryptography' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-I", "-c", script], cwd=ROOT, check=True)


def test_no_cryptography_import_outside_ai_sdk_m8_signed() -> None:
    sources = sorted((ROOT / "doctools_m8").rglob("*.py"))
    assert sources
    for source in sources:
        text = source.read_text(encoding="utf-8")
        assert not CRYPTO_IMPORT.search(text), source


def test_the_reason_set_is_closed() -> None:
    assert len(REASONS) == 22
    assert ChainExpectations.__dataclass_fields__.keys() >= {
        "expected_parent",
        "source_sha256",
        "expected_object_id",
        "expected_ocr_enabled",
        "expected_profile_key",
        "expected_ocr_options_hash",
        "expected_execution_identity",
        "expected_gateway_iss",
    }
    assert hashlib.sha256(OCR_JSON).hexdigest() == sha(OCR_JSON)
