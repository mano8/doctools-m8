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
from doctools_m8.sandbox.launch import ChildRun, ChildSpec, run_child
from doctools_m8.sandbox.layout import Identity, provision
from doctools_m8.sandbox.procs import Reaper, pids_of_uid, sysvipc_owned_by
from doctools_m8.sandbox.settings import Caps, SandboxSettings
from doctools_m8.sandbox.status import Runtime, Signer
from doctools_m8.sandbox.supervisor import ContainmentFailed, Supervisor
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


def as_broker(fn: Callable[[], object]) -> Any:
    """Run ``fn`` in a child with the broker's uid/gid; return its JSON value."""
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the forked broker reports through the pipe
        os.close(read_end)
        payload: dict[str, object] = {"error": "unset"}
        try:
            os.setgroups([])
            os.setgid(BROKER_GID)
            os.setuid(BROKER_UID)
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


class Deployment:
    def __init__(
        self, root: Path, config: SandboxSettings, launch: Launch | None
    ) -> None:
        self.root = root
        self.work = root / "work"
        self.alpha = self.work / "alpha"
        self.alpha.mkdir(parents=True)
        self.config = config
        self.broker = config.brokers[0]
        provision(str(self.work), self.broker, ROOT)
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
            work_root=str(self.work),
            launch=recorded,
            log=self.events.append,
        )

    def submit(self, files: dict[str, bytes], **fields: Any) -> str:
        body = manifest(caps=fields.pop("caps", CAPS), **fields)
        entry = (
            self.alpha
            / "inbox"
            / str(body["parent"]["id"])
            / str(body["invocation_id"])
        )

        def write() -> None:
            entry.mkdir(parents=True)
            (entry / "job.json").write_bytes(json.dumps(body).encode())
            for name, data in files.items():
                (entry / name).write_bytes(data)

        as_broker(write)
        return str(body["invocation_id"])

    def status(self, invocation_id: str) -> dict[str, Any]:
        signed = json.loads((self.alpha / ".status" / invocation_id).read_bytes())
        verify_object(
            signed,
            domain=Domain.SANDBOX_ATTESTATION,
            public_keys={SIGNER.kid: SIGNER.public_key},
            model=Payload,
        )
        return dict(signed["record"])

    def output(self, invocation_id: str, name: str = "result.json") -> bytes:
        return (self.alpha / ".out" / invocation_id / name).read_bytes()

    def contained(self) -> None:
        """No attempt uid kept a process or an IPC object; no private tree is left."""
        for spec in self.specs:
            assert pids_of_uid(spec.uid) == []
            assert sysvipc_owned_by(spec.uid) == []
        assert os.listdir(self.alpha / ".exec") == []


@pytest.fixture
def deploy() -> Iterator[Callable[..., Deployment]]:
    made: list[Deployment] = []
    root = Path(tempfile.mkdtemp(dir="/tmp"))
    os.chmod(root, 0o755)  # the broker traverses to its inbox

    def factory(launch: Launch | None = None, **overrides: Any) -> Deployment:
        config = settings(broker(), ceilings=Caps(**CAPS), **overrides)
        made.append(Deployment(root, config, launch))
        return made[-1]

    yield factory
    for deployment in made:
        deployment.sup.close()
    shutil.rmtree(root, ignore_errors=True)


def hostile(code: str) -> Launch:
    """The real launcher, running ``code`` instead of the child module."""

    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        argv = [sys.executable, "-I", "-B", "-c", code]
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
                    log=lambda event: None,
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
