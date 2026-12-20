"""Signed document-run chains for the provenance verifier's tests (T42a)."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any

from ai_sdk_m8.jobcontext import OcrReceiptPayload
from ai_sdk_m8.signed import (
    Domain,
    canonicalize,
    derive_kid,
    generate_seed,
    public_key_from_seed,
    sign_object,
)

from doctools_m8.provenance import ChainExpectations, ParentRef
from doctools_m8.sandbox.status import Runtime, Signer, StatusRecord, encode_status
from tests.sandbox_support import SMALL_CAPS


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


SANDBOX = Signer(generate_seed())
SANDBOX_KEYS = {SANDBOX.kid: SANDBOX.public_key}
GATEWAY_SEED = generate_seed()
GATEWAY_KID = derive_kid(public_key_from_seed(GATEWAY_SEED))
GATEWAY_KEYS = {GATEWAY_KID: public_key_from_seed(GATEWAY_SEED)}

SOURCE = sha(b"%PDF-1.7 the source")
PARTIAL = b"\x1f\x8b the partial envelope"
OCR_JSON = b'{"pages":[]}'
FINAL = b"\x1f\x8b the final envelope"
ISS = "ai-gateway/7f9c1d2e-3b4a-4c5d-8e6f-0a1b2c3d4e5f"
OBJECT_ID = "obj-1"
PROFILE = "ocr-default"
OPTIONS_HASH = "c" * 64
EXECUTION_IDENTITY = "e" * 32
EXECUTION_ID = "5d3a0c6c-0a4c-4f62-9d2a-0b2a4b2e6c41"

RUNTIME = Runtime(
    doctools_version="0.1.0",
    parser_versions={"pypdfium2": "5.15.2"},
    declared_image_ref="registry/sandbox@sha256:" + "a" * 64,
    build_manifest_sha256="b" * 64,
)


def file(name: str, data: bytes) -> dict[str, Any]:
    return {"name": name, "size_bytes": len(data), "sha256": sha(data)}


def uuid(n: int) -> str:
    return f"{n:08x}-0a4c-4f62-9d2a-5d3a0c6c6c41"


def parent(attempt: int = 2) -> dict[str, Any]:
    return {"type": "document_run", "id": "run-1", "attempt": attempt}


def record(kind: str, ordinal: int, **fields: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "kid": SANDBOX.kid,
        "status": "done",
        "claim_token": f"{ordinal:032x}",
        "invocation_id": uuid(ordinal),
        "parent": parent(),
        "ordinal": ordinal,
        "kind": kind,
        "caps": dict(SMALL_CAPS),
        "inputs": [file("in.pdf", b"%PDF-1.7 the source")],
        "outputs": [],
        "streams": {"stdout_bytes": 0, "stderr_bytes": 0, "truncated": False},
        "produced_at": "2026-12-05T10:00:00Z",
        "claimed_at": 1_800_000_000 + ordinal * 10,
        "completed_at": 1_800_000_005 + ordinal * 10,
        "runtime": RUNTIME.model_dump(mode="json"),
    }
    body.update(fields)
    return body


@dataclass
class Draft:
    """A chain still editable; :meth:`build` signs it."""

    ocr: bool
    parse: dict[str, Any]
    result: dict[str, Any]
    inspect: dict[str, Any] | None = None
    merge: dict[str, Any] | None = None
    receipt: dict[str, Any] | None = None
    others: list[dict[str, Any]] = field(default_factory=list)
    expect: dict[str, Any] = field(default_factory=dict)
    result_digest_follows: bool = True

    def records(self) -> list[dict[str, Any]]:
        stages = [self.inspect, self.parse, self.merge, *self.others]
        return [stage for stage in stages if stage is not None]

    def result_bytes(self) -> bytes:
        return canonicalize(self.result)

    def build(self) -> Built:
        if self.result_digest_follows:
            outputs = self.parse["outputs"]
            for item in outputs:
                if item["name"] == "result.json":
                    item.update(file("result.json", self.result_bytes()))
        signed = [
            SANDBOX.sign(StatusRecord.model_validate_json(canonicalize(body)))
            for body in self.records()
        ]
        receipts = []
        if self.receipt is not None:
            payload = OcrReceiptPayload.model_validate(self.receipt)
            receipts.append(
                sign_object(payload, domain=Domain.OCR_RECEIPT, seed=GATEWAY_SEED)
            )
        return Built(
            attestations=signed,
            receipts=receipts,
            result=self.result_bytes(),
            expected=ChainExpectations(**self.expect),
        )


@dataclass
class Built:
    attestations: list[dict[str, object]]
    receipts: list[str]
    result: bytes
    expected: ChainExpectations

    def as_bytes(self) -> list[bytes]:
        return [encode_status(item) for item in self.attestations]


def draft(
    *,
    ocr: bool = True,
    inspect: bool = True,
    pages: int = 3,
    ocr_pages: tuple[int, ...] | None = None,
    first: int = 1,
    ocr_enabled: bool | None = None,
) -> Draft:
    """A valid chain: ``inspect`` (optional) → ``parse`` → ``merge`` if ``ocr``."""
    enabled = ocr if ocr_enabled is None else ocr_enabled
    # Amendment A3: with OCR the attested plan is every page.
    every = tuple(range(1, pages + 1))
    plan = list(every if ocr_pages is None else ocr_pages) if (ocr or enabled) else []
    ordinal = first
    stage_inspect = None
    if inspect:
        stage_inspect = record(
            "inspect", ordinal, outputs=[file("result.json", b'{"inspect":1}')]
        )
        ordinal += 1
    envelope = file("document.partial.v1.json.gz", PARTIAL) if ocr else None
    stage_parse = record(
        "parse",
        ordinal,
        params={"object_id": OBJECT_ID, "ocr_enabled": enabled},
        outputs=[
            file("result.json", b""),
            envelope or file("document.v1.json.gz", FINAL),
        ],
    )
    result = {
        "v": 1,
        "kind": "parse",
        "status": "ok",
        "format": "pdf",
        "parser": "pypdfium2",
        "parser_version": "5.15.2",
        "parse_revision": "d" * 64,
        "source_sha256": SOURCE,
        "pages": pages,
        "ocr_pages": plan,
    }
    expect: dict[str, Any] = {
        "expected_parent": ParentRef(**parent()),
        "source_sha256": SOURCE,
        "expected_object_id": OBJECT_ID,
        "expected_ocr_enabled": enabled,
        "expected_gateway_iss": ISS,
        "expected_profile_key": PROFILE,
        "expected_ocr_options_hash": OPTIONS_HASH,
        "expected_execution_identity": EXECUTION_IDENTITY,
    }
    built = Draft(
        ocr=ocr, parse=stage_parse, result=result, inspect=stage_inspect, expect=expect
    )
    if ocr:
        built.merge = record(
            "merge",
            ordinal + 1,
            params={
                "ocr_execution": {
                    "profile_key": PROFILE,
                    "execution_identity": EXECUTION_IDENTITY,
                    "ocr_options_hash": OPTIONS_HASH,
                    "execution_id": EXECUTION_ID,
                }
            },
            inputs=[
                file("in.document.partial.v1.json.gz", PARTIAL),
                file("in.ocr.json", OCR_JSON),
            ],
            outputs=[
                file("result.json", b'{"merge":1}'),
                file("document.v1.json.gz", FINAL),
            ],
        )
        built.receipt = {
            "kid": GATEWAY_KID,
            "iss": ISS,
            "execution_id": EXECUTION_ID,
            "job_ref": "run-1",
            "attempt": 2,
            "azp": "media-worker",
            "profile_key": PROFILE,
            "input_sha256": SOURCE,
            "ocr_options_hash": OPTIONS_HASH,
            "execution_identity": EXECUTION_IDENTITY,
            "result_sha256": sha(OCR_JSON),
            "produced_at": 1_800_000_100,
        }
    return built


def clone(value: Draft) -> Draft:
    return copy.deepcopy(value)
