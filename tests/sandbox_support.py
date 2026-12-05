"""Shared helpers for the sandbox tests: settings, volumes and inbox entries."""

from __future__ import annotations

import json
import os
import signal
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from doctools_m8.sandbox import launch
from doctools_m8.sandbox.layout import Identity, provision
from doctools_m8.sandbox.procs import Reaper
from doctools_m8.sandbox.settings import BrokerConfig, Caps, SandboxSettings

ROOT = os.getuid() == 0
BROKER_UID = 4242 if ROOT else os.getuid()
BROKER_GID = 4242 if ROOT else os.getgid()
ME = Identity(os.getuid(), os.getgid())

SMALL_CAPS = {
    "max_pages": 50,
    "max_render_pixels": 1_000_000,
    "max_text_bytes": 1_000_000,
    "max_output_bytes": 4_000_000,
    "max_output_files": 4,
    "cpu_seconds": 30,
    "memory_bytes": 1 << 30,
    "nproc": 16,
    "max_stream_bytes": 4096,
    "max_input_bytes": 1_000_000,
}


def broker(name: str = "alpha", **overrides: Any) -> BrokerConfig:
    fields: dict[str, Any] = {
        "name": name,
        "uid": BROKER_UID,
        "gid": BROKER_GID,
        "parent_types": ("run",),
        "volume_bytes": 1 << 50,
        "volume_inodes": 1 << 40,
    }
    fields.update(overrides)
    return BrokerConfig.model_validate(fields)


def settings(*brokers: BrokerConfig, **overrides: Any) -> SandboxSettings:
    fields: dict[str, Any] = {
        "brokers": brokers or (broker(),),
        "ceilings": Caps(**SMALL_CAPS),
        "volume_reserve_bytes": 0,
        "volume_reserve_inodes": 0,
        "output_overshoot_bytes": 1024,
        "output_overshoot_inodes": 8,
    }
    fields.update(overrides)
    return SandboxSettings.model_validate(fields)


def volume(work: Path, config: SandboxSettings) -> None:
    for entry in config.brokers:
        (work / entry.name).mkdir(parents=True, exist_ok=True)
        provision(str(work), entry, ME)


OCR_EXECUTION: Final = {
    "profile_key": "ocr-default",
    "execution_identity": "d" * 32,
    "ocr_options_hash": "c" * 64,
    "execution_id": "12345678-1234-4234-8234-123456789abc",
}
PARAMS: Final[dict[str, dict[str, Any]]] = {
    "parse": {"object_id": "obj-1", "ocr_enabled": True},
    "merge": {"ocr_execution": OCR_EXECUTION},
}
"""Amendment A2's ``params`` per kind; ``inspect`` and ``ffprobe`` take none."""


def manifest(
    *,
    kind: str = "parse",
    parent_id: str = "run-1",
    invocation_id: str | None = None,
    ordinal: int = 1,
    inputs: tuple[str, ...] = ("in.txt",),
    caps: Mapping[str, int] | None = None,
    lease_seconds: int = 60,
    **extra: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "v": 1,
        "parent": {"type": "run", "id": parent_id, "attempt": 1},
        "invocation_id": invocation_id or str(uuid.uuid4()),
        "ordinal": ordinal,
        "kind": kind,
        "inputs": list(inputs),
        "requested_caps": dict(caps or SMALL_CAPS),
        "lease_seconds": lease_seconds,
        "produced_at": "2026-12-03T10:00:00Z",
    }
    params = PARAMS.get(kind)
    if params is not None:
        body["params"] = params
    body.update(extra)
    return body


def submit(
    work: Path,
    broker_name: str,
    body: Mapping[str, Any],
    files: Mapping[str, bytes],
    *,
    raw: bytes | None = None,
) -> Path:
    """Write one inbox entry the way a broker does."""
    parent = body["parent"]["id"] if isinstance(body.get("parent"), dict) else "x"
    entry = work / broker_name / "inbox" / str(parent) / str(body["invocation_id"])
    entry.mkdir(parents=True)
    os.chmod(entry, 0o700)
    (entry / "job.json").write_bytes(
        raw if raw is not None else json.dumps(body).encode()
    )
    for name, data in files.items():
        (entry / name).write_bytes(data)
    return entry


def converge_group(groups: list[int]) -> launch.Converge:
    """
    Kill the child's process group until it is gone; reap as the subreaper would.

    Real kill-by-uid convergence would kill every process of the test
    runner's uid; the filter denies ``setsid``/``setpgid``, so every
    descendant stays in the child's group.
    """

    def converge(uid: int, *, rounds: int, reaper: Reaper, pause: float) -> bool:
        for _ in range(rounds):
            reaper.reap()
            try:
                os.killpg(groups[0], signal.SIGKILL)
            except ProcessLookupError:
                reaper.reap()
                return True
            time.sleep(0.01)
        return False  # pragma: no cover - a group that never dies

    return converge


def group_launch(spec: launch.ChildSpec, reaper: Reaper) -> launch.ChildRun:
    """:func:`launch.run_child`, converging on the child's process group."""
    groups: list[int] = []
    real_start = launch._start

    def start(child: launch.ChildSpec):  # type: ignore[no-untyped-def]
        process = real_start(child)
        groups.append(process.pid)
        return process

    launch._start = start  # type: ignore[assignment]
    try:
        return launch.run_child(spec, reaper, converge_fn=converge_group(groups))
    finally:
        launch._start = real_start  # type: ignore[assignment]
