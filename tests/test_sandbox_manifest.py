"""The untrusted job.json: bounded read, keyed vs unkeyable, closed rules."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import pytest

from doctools_m8.sandbox import manifest as manifest_module
from doctools_m8.sandbox.fsutil import O_DIR
from doctools_m8.sandbox.manifest import (
    Keyed,
    MergeParams,
    ParseParams,
    Unkeyable,
    decode_manifest,
    media_type_of,
    read_manifest,
)
from tests.sandbox_support import OCR_EXECUTION, manifest

INV = str(uuid.uuid4())


def decode(body: Any, parent: str = "run-1", inv: str = INV) -> Keyed | Unkeyable:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    return decode_manifest(raw, parent, inv)


def test_a_valid_manifest_is_keyed() -> None:
    result = decode(manifest(invocation_id=INV))
    assert isinstance(result, Keyed) and result.problem is None
    assert result.manifest is not None and result.manifest.kind == "parse"
    assert result.parent == result.manifest.parent
    assert result.manifest.params == ParseParams(object_id="obj-1", ocr_enabled=True)


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"[]",
        b'{"a": 1, "a": 2}',
        b"{" + b'"k":' * 10 + b"1" + b"}" * 10,
        json.dumps({"parent": "x", "invocation_id": INV}).encode(),
        json.dumps({"parent": {"id": "other"}, "invocation_id": INV}).encode(),
        json.dumps({"parent": {"id": "run-1"}, "invocation_id": "other"}).encode(),
        b'{"s": "' + b"x" * 600 + b'"}',
    ],
)
def test_unkeyable_entries_are_never_claimed(raw: bytes) -> None:
    assert isinstance(decode(raw), Unkeyable)


def keyed_problem(**changes: Any) -> str:
    body = manifest(invocation_id=INV)
    body.update(changes)
    result = decode(body)
    assert isinstance(result, Keyed) and result.manifest is None
    assert result.problem is not None
    return result.problem


@pytest.mark.parametrize(
    ("changes", "where"),
    [
        ({"v": 2}, "v"),
        ({"kind": "exec"}, "kind"),
        ({"unknown": 1}, "unknown"),
        ({"inputs": ["in.docx"]}, "allowlisted"),
        ({"inputs": ["in.pdf", "in.txt"]}, "exactly one input"),
        ({"inputs": ["../etc/passwd"]}, "allowlisted"),
        ({"params": None}, "parse takes ParseParams"),
        ({"params": {"ocr_execution": OCR_EXECUTION}}, "parse takes ParseParams"),
        ({"params": {"object_id": "obj-1"}}, "params"),
        ({"params": {"object_id": "obj-1", "ocr_enabled": 1}}, "params"),
        ({"params": {"object_id": "a b", "ocr_enabled": True}}, "params"),
        ({"params": {"object_id": "o", "ocr_enabled": True, "x": 1}}, "params"),
        ({"kind": "inspect"}, "inspect takes no params"),
        ({"envelope": {"object_id": "obj-1"}}, "envelope"),
        ({"lease_seconds": 0}, "lease_seconds"),
        ({"ordinal": "1"}, "ordinal"),
        ({"ordinal": True}, "ordinal"),
        ({"produced_at": "yesterday"}, "produced_at"),
        ({"requested_caps": {"max_pages": 1}}, "requested_caps"),
    ],
)
def test_keyed_rule_breaks_end_input_invalid(
    changes: dict[str, Any], where: str
) -> None:
    assert where in keyed_problem(**changes)


def test_a_broken_parent_type_keeps_no_parent() -> None:
    body = manifest(invocation_id=INV)
    body["parent"]["type"] = "Not A Type"
    result = decode(body)
    assert (
        isinstance(result, Keyed) and result.parent is None and result.manifest is None
    )


def test_merge_takes_exactly_its_two_inputs_and_the_receipt_s_fields() -> None:
    inputs = ("in.ocr.json", "in.document.partial.v1.json.gz")
    result = decode(manifest(kind="merge", invocation_id=INV, inputs=inputs))
    assert isinstance(result, Keyed) and result.manifest is not None
    assert isinstance(result.manifest.params, MergeParams)
    assert (
        result.manifest.params.ocr_execution.execution_id
        == (OCR_EXECUTION["execution_id"])
    )
    merge = {"kind": "merge", "params": {"ocr_execution": OCR_EXECUTION}}
    assert "merge takes exactly" in keyed_problem(**merge, inputs=["in.ocr.json"])
    receipt = [*inputs, "in.ocr-receipt.txt"]
    assert "inputs" in keyed_problem(**merge, inputs=receipt)
    assert "merge takes MergeParams" in keyed_problem(kind="merge", inputs=list(inputs))
    bad = dict(OCR_EXECUTION, execution_id="not-a-uuid")
    assert "params" in keyed_problem(
        kind="merge", inputs=list(inputs), params={"ocr_execution": bad}
    )


def test_ffprobe_takes_one_allowlisted_media_input() -> None:
    body = manifest(kind="ffprobe", invocation_id=INV, inputs=("in.mkv",))
    result = decode(body)
    assert isinstance(result, Keyed) and result.manifest is not None
    assert "allowlisted" in keyed_problem(
        kind="ffprobe", inputs=["in.pdf"], params=None
    )
    assert "ffprobe takes no params" in keyed_problem(kind="ffprobe", inputs=["in.mkv"])


def test_media_types() -> None:
    assert media_type_of("in.pdf") == "application/pdf"
    assert media_type_of("in.csv") == "text/csv"


def entry(tmp_path: Path, data: bytes | None = None, kind: str = "file") -> int:
    path = tmp_path / "run-1" / INV
    path.mkdir(parents=True)
    target = path / "job.json"
    if kind == "fifo":
        os.mkfifo(target)
    elif kind == "symlink":
        (tmp_path / "real.json").write_bytes(data or b"{}")
        target.symlink_to(tmp_path / "real.json")
    elif data is not None:
        target.write_bytes(data)
    return os.open(path, O_DIR)


def test_read_manifest_reads_a_bounded_regular_file(tmp_path: Path) -> None:
    fd = entry(tmp_path, json.dumps(manifest(invocation_id=INV)).encode())
    try:
        assert isinstance(read_manifest(fd, "run-1", INV, 64 * 1024), Keyed)
        assert isinstance(read_manifest(fd, "run-1", INV, 16), Unkeyable)
    finally:
        os.close(fd)


@pytest.mark.parametrize("kind", ["fifo", "symlink", "missing"])
def test_read_manifest_never_blocks_or_follows(tmp_path: Path, kind: str) -> None:
    fd = entry(tmp_path, None, kind)
    try:
        result = read_manifest(fd, "run-1", INV, 64 * 1024)
        assert isinstance(result, Unkeyable) and result.reason.startswith("unreadable")
    finally:
        os.close(fd)


def test_read_manifest_reports_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fd = entry(tmp_path, b"{}")

    def denied(*args: object, **kwargs: object) -> bytes:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(manifest_module, "read_capped", denied)
    try:
        result = read_manifest(fd, "run-1", INV, 64)
        assert isinstance(result, Unkeyable) and "Permission denied" in result.reason
    finally:
        os.close(fd)


def test_a_one_gib_manifest_is_refused_unread(tmp_path: Path) -> None:
    path = tmp_path / "run-1" / INV
    path.mkdir(parents=True)
    with open(path / "job.json", "wb") as fh:
        fh.truncate(1 << 30)  # sparse: 1 GiB without writing it
    fd = os.open(path, O_DIR)
    try:
        result = read_manifest(fd, "run-1", INV, 64 * 1024)
        assert isinstance(result, Unkeyable) and "too_large" in result.reason
    finally:
        os.close(fd)
