"""
The shared harness of the privileged suites (``tests/docker/run-privileged.sh``).

Root with exactly the D-25 capabilities: a :class:`Deployment` provisions
broker volumes and runs a real :class:`Supervisor`; :func:`as_broker` acts as
a broker uid; :func:`hostile` replaces only a child's argv.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai_sdk_m8.signed import Domain, generate_seed, verify_object
from pydantic import BaseModel, ConfigDict

from doctools_m8.sandbox import seccomp, startup
from doctools_m8.sandbox.launch import ChildRun, ChildSpec, run_child
from doctools_m8.sandbox.layout import Identity, provision
from doctools_m8.sandbox.procs import Reaper, pids_of_uid, sysvipc_owned_by
from doctools_m8.sandbox.settings import SandboxSettings
from doctools_m8.sandbox.status import Runtime, Signer
from doctools_m8.sandbox.supervisor import Hooks, Supervisor
from tests.sandbox_support import BROKER_GID, BROKER_UID, SMALL_CAPS, broker, manifest

PRIVILEGED = os.getuid() == 0 and os.environ.get("DOCTOOLS_SANDBOX_PRIVILEGED") == "1"
ROOT = Identity(0, 0)
ALPHA = (BROKER_UID, BROKER_GID)
BETA = broker("beta", uid=4343, gid=4343, parent_types=("job",))
VOLUMES = Path("/work")
"""
Separate mounts: tmpfs at /work/alpha (8 MiB) and /work/beta (64 MiB), a
named volume on the Docker data root (ext4 or xfs) at /work/gamma and, when
the runner provides one, a dedicated xfs filesystem at /work/delta.
"""
STORE_TYPES = frozenset({"tmpfs", "ext4", "xfs", "btrfs", "overlay"})
CAPS = dict(SMALL_CAPS, memory_bytes=1 << 31)
SIGNER = Signer(generate_seed())
RUNTIME = Runtime(
    doctools_version="0.1.0",
    parser_versions={"pypdfium2": "test"},
    declared_image_ref=None,
    build_manifest_sha256="b" * 64,
)
Launch = Callable[[ChildSpec, Reaper], ChildRun]


class Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


def as_broker(fn: Callable[[], object], who: tuple[int, int] = ALPHA) -> Any:
    """Run ``fn`` in a child with a broker's ``(uid, gid)``; return its JSON value."""
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the forked broker reports through the pipe
        os.close(read_end)
        payload: dict[str, object] = {"error": "unset"}
        try:
            os.setgroups([])
            os.setgid(who[1])
            os.setuid(who[0])
            os.umask(0o077)
            payload = {"value": fn()}
        except BaseException as exc:  # noqa: BLE001 - reported to the parent
            payload = {"error": repr(exc)}
        finally:
            os.write(write_end, json.dumps(payload).encode())
            os._exit(0)
    os.close(write_end)
    data = b""
    while chunk := os.read(read_end, 65536):
        data += chunk
    os.close(read_end)
    os.waitpid(pid, 0)
    result = json.loads(data)
    if "error" in result:
        raise AssertionError(f"broker step failed: {result['error']}")
    return result["value"]


def errno_of(operation: Callable[[], object]) -> int:
    try:
        operation()
    except OSError as exc:
        return exc.errno or -1
    return 0


def residue(ids: range) -> list[str]:
    """Every inode an attempt uid or gid owns, on every writable store mount."""
    with open("/proc/self/mountinfo", encoding="utf-8") as handle:
        mounts = startup.parse_mountinfo(handle.read())
    found: list[str] = []
    for mount in mounts:
        if not mount.writable or mount.fstype not in STORE_TYPES:
            continue
        for directory, subdirectories, files in os.walk(mount.mount_point):
            for name in subdirectories + files:
                path = os.path.join(directory, name)
                info = os.lstat(path)
                if info.st_uid in ids or info.st_gid in ids:
                    found.append(path)
    return found


class Deployment:
    def __init__(
        self, root: Path, work: Path, config: SandboxSettings, launch: Launch | None
    ) -> None:
        self.root = root
        self.work = work
        self.config = config
        self.brokers = {entry.name: entry for entry in config.brokers}
        for entry in config.brokers:
            (work / entry.name).mkdir(parents=True, exist_ok=True)
            provision(str(work), entry, ROOT)
        self.alpha = work / "alpha"
        self.broker = config.brokers[0]
        self.events: list[dict[str, object]] = []
        self.specs: list[ChildSpec] = []

        def recorded(spec: ChildSpec, reaper: Reaper) -> ChildRun:
            self.specs.append(spec)
            return (launch or run_child)(spec, reaper)

        self.sup = Supervisor(
            config,
            signer=SIGNER,
            runtime=RUNTIME,
            me=ROOT,
            install_filter=seccomp.install(seccomp.load_program()),
            work_root=str(work),
            hooks=Hooks(launch=recorded, log=self.events.append),
        )

    def who(self, name: str) -> tuple[int, int]:
        return self.brokers[name].uid, self.brokers[name].gid

    def submit(
        self, files: dict[str, bytes], *, broker: str = "alpha", **fields: Any
    ) -> str:
        parent_type = fields.pop("parent_type", self.brokers[broker].parent_types[0])
        body = manifest(caps=fields.pop("caps", CAPS), **fields)
        body["parent"]["type"] = parent_type
        entry = self.entry(str(body["invocation_id"]), broker, body["parent"]["id"])

        def write() -> None:
            entry.mkdir(parents=True)
            (entry / "job.json").write_bytes(json.dumps(body).encode())
            for name, data in files.items():
                (entry / name).write_bytes(data)

        as_broker(write, self.who(broker))
        return str(body["invocation_id"])

    def entry(
        self, invocation_id: str, broker: str = "alpha", parent_id: str = "run-1"
    ) -> Path:
        return self.work / broker / "inbox" / parent_id / invocation_id

    def status(self, invocation_id: str, broker: str = "alpha") -> dict[str, Any]:
        path = self.work / broker / ".status" / invocation_id
        signed = json.loads(path.read_bytes())
        verify_object(
            signed,
            domain=Domain.SANDBOX_ATTESTATION,
            public_keys={SIGNER.kid: SIGNER.public_key},
            model=Payload,
        )
        return dict(signed["record"])

    def output(
        self, invocation_id: str, name: str = "result.json", broker: str = "alpha"
    ) -> bytes:
        return (self.work / broker / ".out" / invocation_id / name).read_bytes()

    def state(self, broker: str) -> dict[str, Any]:
        return dict(
            json.loads((self.work / broker / ".admission" / "state.json").read_bytes())
        )

    def contained(self) -> None:
        """No attempt uid kept a process, an IPC object, a tree or a single inode."""
        for spec in self.specs:
            assert pids_of_uid(spec.uid) == []
            assert sysvipc_owned_by(spec.uid) == []
        for name in self.brokers:
            assert os.listdir(self.work / name / ".exec") == []
        assert residue(self.config.attempt_ids) == []


def wipe(volume: Path, who: tuple[int, int]) -> None:
    """Empty a reused volume: the inbox as its broker, the rest as root (owner)."""
    inbox = volume / "inbox"

    def remove(entry: Path) -> None:
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()

    as_broker(lambda: [remove(entry) for entry in inbox.iterdir()], who)
    for tree in volume.iterdir():
        if tree.name == "inbox":
            continue
        for directory, _, _ in os.walk(tree):
            os.chown(directory, 0, 0)
            os.chmod(directory, 0o700)
        shutil.rmtree(tree)


def hostile(code: str, *args: object) -> Launch:
    """The real launcher, running ``code`` (with ``args``) instead of the child module."""

    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        argv = [sys.executable, "-I", "-B", "-c", code, *map(str, args)]
        return run_child(dataclasses.replace(spec, argv=argv), reaper)

    return launch
