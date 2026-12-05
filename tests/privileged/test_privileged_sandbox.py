"""
The sandbox under real containment: root with exactly the D-25 capabilities.

Run by ``tests/docker/run-privileged.sh`` inside the test image
(``--read-only --network none --ipc none --cap-drop ALL`` plus the five
D-25 capabilities, ``no-new-privileges``); skipped everywhere else. Attempt
uids, kill-by-uid convergence, the ``/proc/sysvipc`` audit and the
supplementary-group drop are all real. Hostile children replace only the
child's argv: its uid, rlimits, filter, watchdog and convergence are the
supervisor's.
"""

from __future__ import annotations

import ctypes
import dataclasses
import errno
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from ai_sdk_m8.signed import (
    Domain,
    derive_kid,
    generate_seed,
    public_key_from_seed,
    sign_object,
    verify_object,
    write_seed_file,
)
from pydantic import BaseModel, ConfigDict

from doctools_m8._jcs import canonicalize
from doctools_m8.sandbox import seccomp, startup
from doctools_m8.sandbox import supervisor as supervisor_module
from doctools_m8.sandbox.custody import discard_tree
from doctools_m8.sandbox.launch import ChildRun, ChildSpec, run_child
from doctools_m8.sandbox.layout import Identity, provision
from doctools_m8.sandbox.procs import Reaper, pids_of_uid, sysvipc_owned_by
from doctools_m8.sandbox.settings import BrokerConfig, Caps, SandboxSettings
from doctools_m8.sandbox.status import Runtime, Signer
from doctools_m8.sandbox.supervisor import ContainmentFailed, Hooks, Supervisor
from tests.pdf_factory import make_pdf
from tests.sandbox_support import (
    BROKER_GID,
    BROKER_UID,
    SMALL_CAPS,
    broker,
    manifest,
    settings,
)

PRIVILEGED = os.getuid() == 0 and os.environ.get("DOCTOOLS_SANDBOX_PRIVILEGED") == "1"
pytestmark = pytest.mark.skipif(
    not PRIVILEGED, reason="needs the D-25 container (tests/docker/run-privileged.sh)"
)

ROOT = Identity(0, 0)
ALPHA = (BROKER_UID, BROKER_GID)
BETA = broker("beta", uid=4343, gid=4343, parent_types=("job",))
VOLUMES = Path("/work")
"""Separate tmpfs mounts at /work/alpha (8 MiB) and /work/beta (64 MiB)."""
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


@pytest.fixture(scope="module", autouse=True)
def subreaper() -> None:
    """Orphans come back to the test process, as they do to the PID 1 supervisor."""
    if PRIVILEGED:
        libc = ctypes.CDLL(None, use_errno=True)
        assert libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER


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
            install_filter=seccomp.install(seccomp.export_bpf()),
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


def _wipe(volume: Path, who: tuple[int, int]) -> None:
    """Empty a reused volume: the inbox as its broker, the rest as root (owner)."""
    inbox = volume / "inbox"
    as_broker(lambda: [shutil.rmtree(entry) for entry in inbox.iterdir()], who)
    for tree in volume.iterdir():
        if tree.name == "inbox":
            continue
        for directory, _, _ in os.walk(tree):
            os.chown(directory, 0, 0)
            os.chmod(directory, 0o700)
        shutil.rmtree(tree)


@pytest.fixture
def deploy() -> Iterator[Callable[..., Deployment]]:
    made: list[Deployment] = []
    root = Path(tempfile.mkdtemp(dir="/tmp"))
    os.chmod(root, 0o755)  # the broker traverses to its inbox

    def factory(
        launch: Launch | None = None,
        *,
        brokers: tuple[BrokerConfig, ...] = (broker(),),
        volumes: bool = False,
        **overrides: Any,
    ) -> Deployment:
        if volumes and not all(os.path.ismount(VOLUMES / b.name) for b in brokers):
            pytest.skip("needs the /work/<broker> tmpfs volumes of the runner")
        config = settings(*brokers, ceilings=Caps(**CAPS), **overrides)
        work = VOLUMES if volumes else root / "work"
        made.append(Deployment(root, work, config, launch))
        return made[-1]

    yield factory
    for deployment in made:
        deployment.sup.close()
        if deployment.work == VOLUMES:
            for entry in deployment.config.brokers:
                _wipe(VOLUMES / entry.name, (entry.uid, entry.gid))
    shutil.rmtree(root, ignore_errors=True)


def hostile(code: str, *args: object) -> Launch:
    """The real launcher, running ``code`` (with ``args``) instead of the child module."""

    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        argv = [sys.executable, "-I", "-B", "-c", code, *map(str, args)]
        return run_child(dataclasses.replace(spec, argv=argv), reaper)

    return launch


# -- the genuine child -------------------------------------------------------------


def test_inspect_parse_and_merge_end_to_end(deploy: Callable[..., Deployment]) -> None:
    d = deploy()
    pdf = make_pdf(
        d.root / "src.pdf", [[("Title", 20), ("Hello world", 10)], "scan"]
    ).read_bytes()
    inspected = d.submit({"in.pdf": pdf}, kind="inspect", inputs=("in.pdf",))
    assert d.sup.turn()
    assert d.status(inspected)["status"] == "done"
    assert json.loads(d.output(inspected))["inspection"]["page_count"] == 2

    parsed = d.submit({"in.pdf": pdf}, kind="parse", inputs=("in.pdf",), ordinal=2)
    assert d.sup.turn()
    assert d.status(parsed)["status"] == "done"
    assert json.loads(d.output(parsed))["ocr_pages"] == [2]
    entry = d.alpha / ".out" / parsed
    info = entry.stat()
    assert (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) == (
        0,
        BROKER_GID,
        0o550,
    )
    for path in entry.iterdir():
        info = path.lstat()
        assert (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) == (
            0,
            BROKER_GID,
            0o440,
        )

    ocr = canonicalize(
        {
            "pages": [
                {"index": 1, "width_px": 612, "height_px": 792, "markdown": "OCR text"}
            ]
        }
    )
    seed = generate_seed()
    receipt = {
        "v": 1,
        "typ": "m8.ai.ocr-receipt.v1",
        "kid": derive_kid(public_key_from_seed(seed)),
        "iss": "ai-gateway/12345678-1234-4234-8234-123456789012",
        "execution_id": "12345678-1234-4234-8234-123456789abc",
        "capability": "ocr",
        "job_ref": "run-1",
        "attempt": 1,
        "azp": "media-service",
        "profile_key": "ocr-default",
        "input_sha256": hashlib.sha256(pdf).hexdigest(),
        "ocr_options_hash": "c" * 64,
        "execution_identity": "d" * 32,
        "result_sha256": hashlib.sha256(ocr).hexdigest(),
        "produced_at": 1,
    }
    merged = d.submit(
        {
            "in.document.partial.v1.json.gz": d.output(
                parsed, "document.partial.v1.json.gz"
            ),
            "in.ocr.json": ocr,
            "in.ocr-receipt.txt": sign_object(
                receipt, domain=Domain.OCR_RECEIPT, seed=seed
            ).encode(),
        },
        kind="merge",
        inputs=("in.document.partial.v1.json.gz", "in.ocr-receipt.txt", "in.ocr.json"),
        ordinal=3,
    )
    assert d.sup.turn()
    assert d.status(merged)["status"] == "done"
    assert json.loads(d.output(merged))["ocr_pages"] == [2]
    assert sorted(os.listdir(d.alpha / ".claims")) == sorted(
        [inspected, parsed, merged]
    )
    assert len({spec.uid for spec in d.specs}) == 3  # a fresh attempt uid each time
    d.contained()


def test_the_broker_cannot_alter_what_the_supervisor_wrote(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy()
    invocation_id = d.submit({"in.txt": b"hello\n"}, kind="inspect")
    assert d.sup.turn()
    alpha = d.alpha

    def tamper() -> dict[str, int]:
        claim = alpha / ".claims" / invocation_id
        status = alpha / ".status" / invocation_id
        entry = alpha / ".out" / invocation_id
        return {
            "unlink claim": errno_of(lambda: os.unlink(claim)),
            "write claim": errno_of(lambda: open(claim, "ab").close()),
            "forge claim": errno_of(
                lambda: open(alpha / ".claims" / "forged", "xb").close()
            ),
            "write status": errno_of(lambda: open(status, "ab").close()),
            "unlink status": errno_of(lambda: os.unlink(status)),
            "chmod outbox": errno_of(lambda: os.chmod(entry, 0o777)),
            "write output": errno_of(lambda: open(entry / "result.json", "ab").close()),
            "unlink output": errno_of(lambda: os.unlink(entry / "result.json")),
            "rename outbox": errno_of(
                lambda: os.rename(entry, alpha / ".out" / "moved")
            ),
            "admission state": errno_of(
                lambda: open(alpha / ".admission" / "state.json", "ab").close()
            ),
            "list exec": errno_of(lambda: os.listdir(alpha / ".exec")),
        }

    denied = as_broker(tamper)
    assert all(code in (1, 13) for code in denied.values()), denied  # EPERM / EACCES
    readable = as_broker(
        lambda: [
            len((alpha / ".out" / invocation_id / "result.json").read_bytes()),
            len((alpha / ".status" / invocation_id).read_bytes()),
        ]
    )
    assert all(readable)


# -- hostile children ----------------------------------------------------------------


def test_a_hanging_child_is_killed_at_its_lease(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(hostile("import time; time.sleep(600)"))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect", lease_seconds=1)
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "killed"
    d.contained()


def test_memory_growth_stops_at_the_address_space_cap(
    deploy: Callable[..., Deployment],
) -> None:
    code = "chunks = []\nwhile True:\n    chunks.append(bytearray(16 << 20))\n"
    d = deploy(hostile(code))
    invocation_id = d.submit(
        {"in.txt": b"x"}, kind="inspect", caps=dict(CAPS, memory_bytes=256 << 20)
    )
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "failed"
    d.contained()


OUTLIVING = """
import json, os, time
pid = os.fork()
if pid == 0:
    try:
        os.setsid()
        escaped = True
    except PermissionError:
        escaped = False
    if os.fork() == 0:
        time.sleep(600)
    os._exit(17 if escaped else 0)
_, status = os.waitpid(pid, 0)
open("result.json", "w").write(json.dumps({"setsid_denied": os.waitstatus_to_exitcode(status) == 0}))
"""


def test_a_descendant_that_outlives_the_child_is_killed(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(hostile(OUTLIVING))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "done"
    assert json.loads(d.output(invocation_id)) == {"setsid_denied": True}
    d.contained()


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        ("inspect", "import os; os.symlink('/etc/passwd', 'result.json')"),
        ("inspect", "import os; os.mkfifo('result.json')"),
        ("inspect", "import os; os.mkdir('result.json')"),
        (
            "parse",
            "import os\nopen('result.json', 'w').write('{}')\n"
            "os.link('result.json', 'document.v1.json.gz')",
        ),
        ("inspect", "open('result.json', 'w').write('{}'); open('extra', 'w').close()"),
    ],
    ids=["symlink", "fifo", "directory", "hardlink", "not-allowlisted"],
)
def test_hostile_outputs_are_output_invalid(
    deploy: Callable[..., Deployment], kind: str, code: str
) -> None:
    d = deploy(hostile(code))
    invocation_id = d.submit({"in.txt": b"x"}, kind=kind)
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert record["status"] == "output_invalid" and record["outputs"] == []
    assert os.listdir(d.alpha / ".out") == []
    d.contained()


def test_ten_thousand_files_trip_the_watchdog(
    deploy: Callable[..., Deployment],
) -> None:
    code = "import time\nfor i in range(10000):\n    open(f'f{i}', 'w').close()\ntime.sleep(600)"
    d = deploy(hostile(code))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "killed"
    d.contained()


def test_a_stream_flood_is_bounded(deploy: Callable[..., Deployment]) -> None:
    code = (
        "import sys\nsys.stdout.buffer.write(b'x' * (8 << 20))\n"
        "sys.stderr.buffer.write(b'y' * (8 << 20))\nopen('result.json', 'w').write('{}')"
    )
    d = deploy(hostile(code))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert record["status"] == "done"
    assert record["streams"] == {
        "stdout_bytes": CAPS["max_stream_bytes"],
        "stderr_bytes": CAPS["max_stream_bytes"],
        "truncated": True,
    }


FLOOD = """
import os, sys
line = sys.argv[1][::-1].encode() + b"\\n"
block = line * (65536 // len(line))
for fd in (1, 2):
    sent = 0
    while sent < 1 << 30:
        sent += os.write(fd, block)
open("result.json", "w").write("{}")
"""
REVERSED_CANARY = "f3d7-yranac-doolf"
"""Reversed here, so only a leaked stream can spell it; the runner greps for it."""


def test_a_gibibyte_flood_never_reaches_the_supervisor_streams(
    deploy: Callable[..., Deployment], capfd: pytest.CaptureFixture[str]
) -> None:
    d = deploy(hostile(FLOOD, REVERSED_CANARY))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert record["status"] == "done"
    assert record["streams"] == {
        "stdout_bytes": CAPS["max_stream_bytes"],
        "stderr_bytes": CAPS["max_stream_bytes"],
        "truncated": True,
    }
    out, err = capfd.readouterr()  # the supervisor's fds 1 and 2: the container log
    canary = REVERSED_CANARY[::-1]
    assert canary not in out and canary not in err
    d.contained()


IPC = """
import ctypes, json
libc = ctypes.CDLL(None, use_errno=True)
def errno_of(name, *args):
    function = getattr(libc, name)
    return ctypes.get_errno() if function(*args) == -1 else 0
result = {
    "shmget": errno_of("shmget", 0, 4096, 0o1600),
    "msgget": errno_of("msgget", 0, 0o1600),
    "semget": errno_of("semget", 0, 1, 0o1600),
    "mq_open": errno_of("mq_open", b"/doctools", 0o102, 0o600, None),
    "unshare": errno_of("unshare", 0x10000000),
    "setns": errno_of("setns", 0, 0),
}
open("result.json", "w").write(json.dumps(result))
"""


def test_ipc_and_namespaces_are_denied(deploy: Callable[..., Deployment]) -> None:
    d = deploy(hostile(IPC))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "done"
    assert json.loads(d.output(invocation_id)) == {
        "shmget": 1,
        "msgget": 1,
        "semget": 1,
        "mq_open": 1,
        "unshare": 1,
        "setns": 1,
    }
    d.contained()


SECRETS = """
import json, os, sys
def errno_of(operation):
    try:
        operation()
    except OSError as exc:
        return exc.errno
    return 0
seed, inbox, admission = sys.argv[1:4]
result = {
    "environ of pid 1": errno_of(lambda: open("/proc/1/environ", "rb").read()),
    "attestation seed": errno_of(lambda: open(seed, "rb").read()),
    "broker inbox": errno_of(lambda: os.listdir(inbox)),
    "admission lock": errno_of(lambda: open(admission, "rb").read()),
    "groups": os.getgroups(),
}
open("result.json", "w").write(json.dumps(result))
"""


def test_the_child_reads_no_secret(deploy: Callable[..., Deployment]) -> None:
    holder: list[Deployment] = []

    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        d = holder[0]
        argv = [
            sys.executable,
            "-I",
            "-B",
            "-c",
            SECRETS,
            str(d.root / "seed"),
            str(d.alpha / "inbox"),
            str(d.alpha / ".admission" / "lock"),
        ]
        return run_child(dataclasses.replace(spec, argv=argv), reaper)

    d = deploy(launch)
    holder.append(d)
    write_seed_file(d.root / "seed", generate_seed())
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    result = json.loads(d.output(invocation_id))
    assert result == {
        "environ of pid 1": 13,
        "attestation seed": 13,
        "broker inbox": 13,
        "admission lock": 13,
        "groups": [],
    }


# -- concurrency and start-up ----------------------------------------------------------


def test_two_supervisors_claim_an_invocation_once(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy()
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    go_read, go_write = os.pipe()
    pids = []
    for _ in range(2):
        pid = os.fork()
        if pid == 0:  # pragma: no cover - each replica reports by exit code
            code = 2
            try:
                os.close(go_write)
                os.read(go_read, 1)
                replica = Supervisor(
                    d.config,
                    signer=SIGNER,
                    runtime=RUNTIME,
                    me=ROOT,
                    install_filter=seccomp.install(seccomp.export_bpf()),
                    work_root=str(d.work),
                    hooks=Hooks(log=lambda event: None),
                )
                code = 1 if replica.serve(d.broker) else 0
            finally:
                os._exit(code)
        pids.append(pid)
    os.close(go_read)
    os.write(go_write, b"go")
    os.close(go_write)
    codes = [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in pids]
    assert sorted(codes) == [0, 1]
    assert os.listdir(d.alpha / ".claims") == [invocation_id]
    assert d.status(invocation_id)["status"] == "done"


def test_the_container_passes_the_start_up_assertions(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy()
    startup.assert_capabilities()
    architecture = seccomp.native_architecture()
    startup.seccomp_self_test(
        seccomp.install(seccomp.export_bpf(architecture)), architecture
    )
    startup.lock_self_test(str(d.alpha / ".admission" / "lock"))


def test_an_unconverged_attempt_stops_the_supervisor(
    deploy: Callable[..., Deployment],
) -> None:
    def never_converges(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        return run_child(spec, reaper, converge_fn=lambda uid, **kwargs: False)

    d = deploy(never_converges)
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    with pytest.raises(ContainmentFailed):
        d.sup.turn()
    assert d.status(invocation_id)["status"] == "containment_failed"


def test_a_fresh_uid_per_attempt_has_no_supplementary_group(
    deploy: Callable[..., Deployment],
) -> None:
    code = "import json, os\nopen('result.json', 'w').write(json.dumps([os.getuid(), os.getgid(), os.getgroups()]))"
    d = deploy(hostile(code))
    first = d.submit({"in.txt": b"x"}, kind="inspect")
    second = d.submit({"in.txt": b"x"}, kind="inspect", parent_id="run-2")
    assert d.sup.turn() and d.sup.turn()
    uids = [json.loads(d.output(name)) for name in (first, second)]
    for uid, gid, groups in uids:
        assert uid == gid and uid in d.config.attempt_ids and groups == []
    assert uids[0][0] != uids[1][0]
    assert str(uuid.UUID(first)) == first


# -- the child's reach -----------------------------------------------------------------

ERRNO_OF = """
import json, os, sys
def errno_of(operation):
    try:
        operation()
    except OSError as exc:
        return exc.errno
    return 0
"""

CONFINED = (
    ERRNO_OF
    + """
result = {
    "chmod tree": errno_of(lambda: os.chmod("..", 0o700)),
    "chown tree": errno_of(lambda: os.chown("..", os.getuid(), os.getgid())),
    "create beside out": errno_of(lambda: open("../escape", "x").close()),
    "create in in": errno_of(lambda: open("../in/escape", "x").close()),
    "rename in": errno_of(lambda: os.rename("../in", "../moved")),
    "rename out": errno_of(lambda: os.rename("../out", "../moved")),
    "list tree": errno_of(lambda: os.listdir("..")),
    "link input": errno_of(lambda: os.link("../in/in.txt", "linked")),
    "chmod input": errno_of(lambda: os.chmod("../in/in.txt", 0o666)),
    "chown input": errno_of(lambda: os.chown("../in/in.txt", os.getuid(), -1)),
    "chown output to root": errno_of(lambda: open("result.json", "w").close() or os.chown("result.json", 0, 0)),
    "chown output to the broker": errno_of(lambda: os.chown("result.json", -1, int(sys.argv[1]))),
    "read input": len(open("../in/in.txt", "rb").read()),
}
open("result.json", "w").write(json.dumps(result))
"""
)


def test_the_child_writes_only_inside_out(deploy: Callable[..., Deployment]) -> None:
    d = deploy(hostile(CONFINED, BROKER_GID))
    invocation_id = d.submit({"in.txt": b"hello"}, kind="inspect")
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "done"
    assert json.loads(d.output(invocation_id)) == {
        "chmod tree": errno.EPERM,
        "chown tree": errno.EPERM,
        "create beside out": errno.EACCES,
        "create in in": errno.EACCES,
        "rename in": errno.EACCES,
        "rename out": errno.EACCES,
        "list tree": errno.EACCES,
        "link input": errno.EPERM,  # fs.protected_hardlinks
        "chmod input": errno.EPERM,
        "chown input": errno.EPERM,
        "chown output to root": errno.EPERM,
        "chown output to the broker": errno.EPERM,
        "read input": 5,
    }
    d.contained()


SIGNALS = (
    ERRNO_OF
    + """
import signal
supervisor = int(sys.argv[1])
result = {
    "kill the supervisor": errno_of(lambda: os.kill(supervisor, signal.SIGKILL)),
    "terminate pid 1": errno_of(lambda: os.kill(1, signal.SIGTERM)),
    "probe the supervisor": errno_of(lambda: os.kill(supervisor, 0)),
    "stop the parent": errno_of(lambda: os.kill(os.getppid(), signal.SIGSTOP)),
}
open("result.json", "w").write(json.dumps(result))
"""
)


def test_the_child_cannot_signal_the_supervisor(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(hostile(SIGNALS, os.getpid()))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    result = json.loads(d.output(invocation_id))
    assert result == dict.fromkeys(result, errno.EPERM) and len(result) == 4


NPROC = """
import json, os, time
count, error = 0, 0
while count < 64:
    try:
        pid = os.fork()
    except OSError as exc:
        error = exc.errno
        break
    if pid == 0:
        time.sleep(600)
        os._exit(0)
    count += 1
open("result.json", "w").write(json.dumps([count, error]))
"""


def test_nproc_bounds_the_attempt(deploy: Callable[..., Deployment]) -> None:
    d = deploy(hostile(NPROC))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "done"
    count, error = json.loads(d.output(invocation_id))
    assert error == errno.EAGAIN
    assert 0 < count < CAPS["nproc"]
    d.contained()


HELD = """
import os, time
fd = os.open("result.json", os.O_WRONLY | os.O_CREAT, 0o600)
os.write(fd, b'{"first": 0}')
if os.fork() == 0:
    n = 0
    while True:
        n += 1
        os.pwrite(fd, b'{"later": %d}' % (n % 10), 0)
"""


def test_a_descriptor_held_past_the_exit_cannot_change_the_output(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(hostile(HELD))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    record = d.status(invocation_id)
    published = d.output(invocation_id)
    (output,) = record["outputs"]
    assert output["sha256"] == hashlib.sha256(published).hexdigest()
    path = d.alpha / ".out" / invocation_id / "result.json"
    info = path.stat()
    assert (info.st_uid, info.st_nlink) == (0, 1)
    d.contained()
    assert path.read_bytes() == published


RESIDUE_LEFT = (
    ERRNO_OF
    + """
import time
result = {
    "tmp": errno_of(lambda: open("/tmp/residue", "x").close()),
    "dev": errno_of(lambda: open("/dev/residue", "x").close()),
    "mqueue": errno_of(lambda: open("/dev/mqueue/residue", "x").close()),
    "shm": errno_of(lambda: open("/dev/shm/residue", "x").close()),
    "exec": errno_of(lambda: open("../../residue", "x").close()),
}
if os.fork() == 0:
    time.sleep(600)
open("result.json", "w").write(json.dumps(result))
"""
)

RESIDUE_FOUND = """
import json, os
me = os.getuid()
others = []
for name in os.listdir("/proc"):
    if name.isdigit() and int(name) != os.getpid():
        try:
            if os.stat(f"/proc/{name}").st_uid == me:
                others.append(int(name))
        except OSError:
            pass
paths = ("/tmp/residue", "/dev/residue", "/dev/mqueue/residue", "/dev/shm/residue")
found = [path for path in paths if os.path.lexists(path)]
open("result.json", "w").write(json.dumps({"processes": others, "found": found, "uid": me}))
"""


def test_a_reused_uid_finds_nothing_of_the_previous_attempt(
    deploy: Callable[..., Deployment],
) -> None:
    codes = iter([RESIDUE_LEFT, RESIDUE_FOUND])

    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        argv = [sys.executable, "-I", "-B", "-c", next(codes)]
        return run_child(dataclasses.replace(spec, argv=argv), reaper)

    d = deploy(launch, uid_count=1)
    first = d.submit({"in.txt": b"x"}, kind="inspect")
    second = d.submit({"in.txt": b"x"}, kind="inspect", parent_id="run-2")
    assert d.sup.turn()
    assert residue(d.config.attempt_ids) == []
    assert d.sup.turn()
    assert json.loads(d.output(first)) == {
        "tmp": errno.EACCES,
        "dev": errno.EACCES,
        "mqueue": errno.EACCES,
        "shm": errno.ENOENT,
        "exec": errno.EACCES,
    }
    assert json.loads(d.output(second)) == {
        "processes": [],
        "found": [],
        "uid": d.config.uid_base,
    }
    assert {spec.uid for spec in d.specs} == {d.config.uid_base}
    d.contained()


# -- the hostile broker ----------------------------------------------------------------

CANARY = b"canary-4f1d0c8e-root-only"
READ_INPUT = (
    "import hashlib, json\n"
    "data = open('../in/in.txt', 'rb').read()\n"
    "open('result.json', 'w').write(json.dumps(hashlib.sha256(data).hexdigest()))"
)


def _leaks(d: Deployment, needle: bytes) -> list[str]:
    leaks = []
    for tree in (".out", ".status", ".claims"):
        for directory, _, files in os.walk(d.alpha / tree):
            for name in files:
                if needle in Path(directory, name).read_bytes():
                    leaks.append(os.path.join(directory, name))
    return leaks


def test_a_broker_cannot_smuggle_a_root_file_in(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(hostile(READ_INPUT))
    canary = d.root / "canary"
    canary.write_bytes(CANARY)
    os.chmod(canary, 0o600)
    linked = d.submit({}, kind="inspect")
    entry = d.entry(linked)
    planted = as_broker(
        lambda: {
            "hard link": errno_of(lambda: os.link(canary, entry / "in.txt")),
            "symlink": errno_of(lambda: os.symlink(canary, entry / "in.txt")),
        }
    )
    assert planted == {"hard link": errno.EPERM, "symlink": 0}
    fifo = d.submit({}, kind="inspect", parent_id="run-2")
    as_broker(lambda: os.mkfifo(d.entry(fifo, parent_id="run-2") / "in.txt"))
    assert d.sup.turn()
    assert d.sup.turn()  # the FIFO never blocks the supervisor
    assert d.status(linked)["status"] == "input_invalid"
    assert d.status(fifo)["status"] == "input_invalid"
    assert d.specs == []  # no child ever ran
    assert _leaks(d, CANARY) == []


def test_inputs_rewritten_after_the_claim_or_the_exit_change_nothing(
    deploy: Callable[..., Deployment],
) -> None:
    original = b"the bytes the broker submitted"
    holder: list[tuple[Deployment, str]] = []

    def rewrite() -> None:
        d, invocation_id = holder[0]
        entry = d.entry(invocation_id)

        def as_the_broker() -> None:
            (entry / "in.txt").write_bytes(b"rewritten in place")
            os.unlink(entry / "in.txt")
            (entry / "in.txt").write_bytes(b"replaced")

        as_broker(as_the_broker)

    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        rewrite()  # claimed and copied, not yet started
        argv = [sys.executable, "-I", "-B", "-c", READ_INPUT]
        run = run_child(dataclasses.replace(spec, argv=argv), reaper)
        rewrite()  # exited, not yet validated
        return run

    d = deploy(launch)
    invocation_id = d.submit({"in.txt": original}, kind="inspect")
    holder.append((d, invocation_id))
    assert d.sup.turn()
    record = d.status(invocation_id)
    digest = hashlib.sha256(original).hexdigest()
    assert record["status"] == "done"
    assert record["inputs"] == [
        {"name": "in.txt", "size_bytes": len(original), "sha256": digest}
    ]
    assert json.loads(d.output(invocation_id)) == digest


def test_names_the_broker_pre_creates_are_refused(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy()
    invocation_id = str(uuid.uuid4())
    alpha = d.alpha

    def make(tree: str) -> int:
        return errno_of(lambda: os.mkdir(alpha / tree / invocation_id))

    trees = (".claims", ".status", ".out", ".exec", ".admission")
    created = as_broker(lambda: {tree: make(tree) for tree in trees})
    assert created == dict.fromkeys(trees, errno.EACCES)
    d.submit({"in.txt": b"x"}, kind="inspect", invocation_id=invocation_id)
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "done"


# -- two brokers on their own volumes --------------------------------------------------

SMALL = dict(CAPS, max_input_bytes=10_000, max_output_bytes=100_000)


def test_two_brokers_each_complete_in_their_own_volume_only(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(brokers=(broker(), BETA), volumes=True)
    mine = d.submit({"in.txt": b"a"}, kind="inspect", caps=SMALL)
    theirs = d.submit({"in.txt": b"b"}, kind="inspect", caps=SMALL, broker="beta")
    borrowed = d.submit(
        {"in.txt": b"c"}, kind="inspect", caps=SMALL, parent_type="job", parent_id="x"
    )
    assert d.sup.turn() and d.sup.turn()
    assert d.status(mine)["status"] == "done"
    assert d.status(theirs, broker="beta")["status"] == "done"
    assert d.status(borrowed)["status"] == "input_invalid"  # beta's parent type
    assert os.stat(d.work / "alpha").st_dev != os.stat(d.work / "beta").st_dev
    alpha = d.work / "alpha"
    across = as_broker(
        lambda: {
            "status": errno_of(lambda: (alpha / ".status" / mine).read_bytes()),
            "output": errno_of(
                lambda: (alpha / ".out" / mine / "result.json").read_bytes()
            ),
            "claim": errno_of(lambda: (alpha / ".claims" / mine).read_bytes()),
            "inbox": errno_of(lambda: os.listdir(alpha / "inbox")),
            "submit": errno_of(lambda: os.mkdir(alpha / "inbox" / "run-9")),
        },
        d.who("beta"),
    )
    assert across == dict.fromkeys(across, errno.EACCES)
    d.contained()


def test_one_brokers_quota_leaves_the_other_completing(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(brokers=(broker(), BETA), volumes=True, max_tombstones_per_broker=1)
    first = d.submit({"in.txt": b"a"}, kind="inspect", caps=SMALL)
    assert d.sup.turn()
    refused = d.submit({"in.txt": b"a"}, kind="inspect", caps=SMALL, parent_id="r2")
    theirs = d.submit({"in.txt": b"b"}, kind="inspect", caps=SMALL, broker="beta")
    assert d.sup.turn()
    assert d.status(first)["status"] == "done"
    assert d.status(theirs, broker="beta")["status"] == "done"
    assert not (d.alpha / ".claims" / refused).exists()
    assert not (d.alpha / ".status" / refused).exists()
    assert "quota_exceeded" in json.dumps(d.state("alpha"))
    d.contained()


def test_one_brokers_capacity_leaves_the_other_completing(
    deploy: Callable[..., Deployment],
) -> None:
    # alpha's 8 MiB volume cannot hold a ceiling reservation (inputs and
    # outputs twice: about 10 MB); beta's 64 MiB volume can.
    d = deploy(brokers=(broker(), BETA), volumes=True)
    refused = d.submit({"in.txt": b"a"}, kind="inspect")
    theirs = d.submit({"in.txt": b"b"}, kind="inspect", broker="beta")
    assert d.sup.turn()
    assert not (d.alpha / ".claims" / refused).exists()
    assert "capacity_exhausted" in json.dumps(d.state("alpha"))
    assert d.status(theirs, broker="beta")["status"] == "done"
    d.contained()


def test_a_crowded_inbox_never_starves_another_broker(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(brokers=(broker(), BETA), volumes=True, scan_max_entries=8)
    inbox = d.alpha / "inbox" / "run-1"

    def crowd() -> None:
        for _ in range(500):  # never claimable: left to the broker's deadline
            entry = inbox / str(uuid.uuid4())
            entry.mkdir(parents=True)
            (entry / "job.json").write_bytes(b"not json")

    as_broker(crowd)
    theirs = d.submit({"in.txt": b"b"}, kind="inspect", caps=SMALL, broker="beta")
    assert d.sup.turn()
    assert d.status(theirs, broker="beta")["status"] == "done"
    assert os.listdir(d.alpha / ".claims") == []


def test_peak_disk_stays_within_the_reservation(
    deploy: Callable[..., Deployment], monkeypatch: pytest.MonkeyPatch
) -> None:
    near_cap = int(CAPS["max_output_bytes"] * 0.9)
    code = f"open('result.json', 'w').write('\"' + 'x' * {near_cap} + '\"')"
    d = deploy(hostile(code), brokers=(broker(), BETA), volumes=True)
    volume = d.work / "beta"

    def used() -> tuple[int, int]:
        info = os.statvfs(volume)
        return (
            (info.f_blocks - info.f_bfree) * info.f_frsize,
            info.f_files - info.f_ffree,
        )

    peaks: list[tuple[int, int]] = []

    def measured(exec_fd: int, invocation_id: str, me: Identity) -> bool:
        peaks.append(used())  # inputs and outputs are both still held twice
        return discard_tree(exec_fd, invocation_id, me)

    monkeypatch.setattr(supervisor_module, "discard_tree", measured)
    before = used()
    near_input = b"i" * int(CAPS["max_input_bytes"] * 0.9)
    invocation_id = d.submit({"in.txt": near_input}, kind="inspect", broker="beta")
    assert d.sup.turn()
    assert d.status(invocation_id, broker="beta")["status"] == "done"
    claim = json.loads((volume / ".claims" / invocation_id).read_bytes())
    (peak,) = peaks
    grown = (peak[0] - before[0], peak[1] - before[1])
    assert grown[0] >= 2 * len(near_input) + 2 * near_cap  # the copies are all there
    assert grown[0] <= claim["reservation"]["bytes"]
    assert grown[1] <= claim["reservation"]["inodes"]
