"""The signed status record: C-03 structured form, atomic root-owned write."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest
from ai_sdk_m8.signed import (
    Domain,
    SignatureInvalidError,
    generate_seed,
    verify_object,
    write_seed_file,
)
from pydantic import BaseModel, ConfigDict

from doctools_m8.artifact import OcrExecution
from doctools_m8.sandbox.custody import FileDigest
from doctools_m8.sandbox.fsutil import O_DIR
from doctools_m8.sandbox.launch import Streams
from doctools_m8.sandbox.manifest import MergeParams, ParentRef, ParseParams
from doctools_m8.sandbox.settings import Caps
from doctools_m8.sandbox.status import (
    Runtime,
    Signer,
    StatusRecord,
    build_manifest_sha256,
    encode_status,
    write_status,
)
from tests.sandbox_support import ME, SMALL_CAPS

RUNTIME = Runtime(
    doctools_version="0.1.0",
    parser_versions={"pypdfium2": "5.15.2"},
    declared_image_ref="registry/image@sha256:" + "a" * 64,
    build_manifest_sha256="b" * 64,
)


class Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


def record(signer: Signer, **changes: object) -> StatusRecord:
    fields: dict[str, object] = {
        "kid": signer.kid,
        "status": "done",
        "claim_token": "c" * 32,
        "invocation_id": "0b2a4b2e-0a4c-4f62-9d2a-5d3a0c6c6c41",
        "parent": ParentRef(type="run", id="run-1", attempt=1),
        "ordinal": 2,
        "kind": "parse",
        "caps": Caps(**SMALL_CAPS),
        "params": ParseParams(object_id="obj-1", ocr_enabled=True),
        "inputs": (FileDigest(name="in.pdf", size_bytes=3, sha256="d" * 64),),
        "outputs": (FileDigest(name="result.json", size_bytes=2, sha256="e" * 64),),
        "streams": Streams(stdout_bytes=0, stderr_bytes=5, truncated=False),
        "produced_at": "2026-12-03T10:00:00Z",
        "claimed_at": 1_800_000_000,
        "completed_at": 1_800_000_009,
        "runtime": RUNTIME,
    }
    fields.update(changes)
    return StatusRecord.model_validate(fields)


@pytest.fixture
def signer() -> Signer:
    return Signer(generate_seed())


def verify(signed: dict[str, object], signer: Signer) -> Payload:
    return verify_object(
        signed,
        domain=Domain.SANDBOX_ATTESTATION,
        public_keys={signer.kid: signer.public_key},
        model=Payload,
    )


def test_a_status_verifies_with_the_printed_key(signer: Signer) -> None:
    signed = signer.sign(record(signer))
    payload = verify(signed, signer).model_dump()
    assert payload["typ"] == "m8.doctools.sandbox-attestation.v1"
    assert payload["params"] == {"object_id": "obj-1", "ocr_enabled": True}
    assert payload["runtime"]["declared_image_ref"].startswith("registry/")
    decoded = StatusRecord.model_validate_json(json.dumps(signed["record"]))
    assert decoded == record(signer)


def test_absent_fields_are_omitted_never_null(signer: Signer) -> None:
    bare = record(
        signer,
        status="input_invalid",
        parent=None,
        ordinal=None,
        kind=None,
        caps=None,
        params=None,
        inputs=(),
        outputs=(),
        streams=None,
        produced_at=None,
        runtime=RUNTIME.model_copy(update={"declared_image_ref": None}),
    )
    body = signer.sign(bare)["record"]
    assert isinstance(body, dict)
    for name in (
        "parent",
        "ordinal",
        "kind",
        "caps",
        "params",
        "kill_reason",
        "streams",
        "produced_at",
    ):
        assert name not in body
    assert "declared_image_ref" not in body["runtime"]  # type: ignore[operator]


def test_a_merge_record_round_trips_its_params(signer: Signer) -> None:
    execution = OcrExecution(
        profile_key="ocr-default",
        execution_identity="d" * 32,
        ocr_options_hash="c" * 64,
        execution_id="12345678-1234-4234-8234-123456789abc",
    )
    merged = record(signer, kind="merge", params=MergeParams(ocr_execution=execution))
    signed = signer.sign(merged)
    decoded = StatusRecord.model_validate_json(json.dumps(signed["record"]))
    assert decoded == merged and isinstance(decoded.params, MergeParams)


def test_a_killed_record_says_why(signer: Signer) -> None:
    killed = record(signer, status="killed", outputs=(), kill_reason="cpu")
    body = signer.sign(killed)["record"]
    assert isinstance(body, dict) and body["kill_reason"] == "cpu"
    assert verify(signer.sign(killed), signer).model_dump()["kill_reason"] == "cpu"


@pytest.mark.parametrize(
    "tamper",
    [
        lambda r: r["outputs"][0].update(sha256="0" * 64),  # substituted output
        lambda r: r["inputs"][0].update(sha256="0" * 64),  # altered input digest
        lambda r: r["parent"].update(attempt=2),  # replayed for another attempt
        lambda r: r.update(invocation_id="11111111-1111-4111-8111-111111111111"),
    ],
)
def test_any_change_fails_verification(signer: Signer, tamper: object) -> None:
    signed = signer.sign(record(signer))
    body = json.loads(json.dumps(signed["record"]))
    tamper(body)  # type: ignore[operator]
    with pytest.raises(SignatureInvalidError):
        verify({**signed, "record": body}, signer)


def test_a_record_for_another_kid_is_refused(signer: Signer) -> None:
    other = Signer(generate_seed())
    with pytest.raises(ValueError, match="another kid"):
        signer.sign(record(other))


def test_the_seed_is_read_from_its_file(tmp_path: Path) -> None:
    seed = generate_seed()
    write_seed_file(tmp_path / "seed", seed)
    assert Signer.from_file(str(tmp_path / "seed")).kid == Signer(seed).kid


def test_the_status_file_is_jcs_root_owned_and_read_only(
    tmp_path: Path, signer: Signer
) -> None:
    data = encode_status(signer.sign(record(signer)))
    assert (
        data
        == json.dumps(
            json.loads(data), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    )
    fd = os.open(tmp_path, O_DIR)
    try:
        write_status(fd, "inv", data, os.getgid(), ME)
        write_status(fd, "inv", data, os.getgid(), ME)  # replace is atomic
    finally:
        os.close(fd)
    info = (tmp_path / "inv").stat()
    assert stat.S_IMODE(info.st_mode) == 0o440 and info.st_nlink == 1
    assert sorted(os.listdir(tmp_path)) == ["inv"]


def test_the_build_manifest_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "build.json").write_bytes(b'{"lock":"x"}')
    assert (
        build_manifest_sha256(str(tmp_path / "build.json"))
        == hashlib.sha256(b'{"lock":"x"}').hexdigest()
    )
    with pytest.raises(ValueError, match="build manifest"):
        build_manifest_sha256(str(tmp_path / "missing.json"))
    monkeypatch.chdir(tmp_path)
    assert build_manifest_sha256("build.json")
