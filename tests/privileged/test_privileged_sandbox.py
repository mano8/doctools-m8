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

import dataclasses
import errno
import gzip
import hashlib
import json
import os
import stat
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest
from ai_sdk_m8.signed import generate_seed, write_seed_file

from doctools_m8._jcs import canonicalize
from doctools_m8.sandbox import seccomp, startup
from doctools_m8.sandbox import supervisor as supervisor_module
from doctools_m8.sandbox.custody import discard_tree
from doctools_m8.sandbox.launch import ChildRun, ChildSpec, run_child
from doctools_m8.sandbox.layout import Identity
from doctools_m8.sandbox.procs import Reaper
from doctools_m8.sandbox.supervisor import ContainmentFailed, Hooks, Supervisor
from tests.pdf_factory import make_pdf
from tests.privileged.harness import (
    BETA,
    CAPS,
    PRIVILEGED,
    ROOT,
    RUNTIME,
    SIGNER,
    VOLUMES,
    Deployment,
    as_broker,
    errno_of,
    hostile,
    residue,
)
from tests.sandbox_support import BROKER_GID, OCR_EXECUTION, broker

pytestmark = pytest.mark.skipif(
    not PRIVILEGED, reason="needs the D-25 container (tests/docker/run-privileged.sh)"
)


# -- the genuine child -------------------------------------------------------------


EXPECTED_MERGE = ("parse_revision", "source_sha256", "ocr_pages", "missing_pages")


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
    parsed_result = json.loads(d.output(parsed))
    assert parsed_result["ocr_pages"] == [1, 2]
    # One envelope: the partial, since OCR is enabled (A3: every page).
    assert sorted(os.listdir(d.alpha / ".out" / parsed)) == [
        "document.partial.v1.json.gz",
        "result.json",
    ]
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
                {"index": i, "width_px": 612, "height_px": 792, "markdown": "OCR text"}
                for i in (0, 1)
            ]
        }
    )
    # Amendment A2: the receipt stays with the broker; the merge takes D-47's
    # two inputs and the receipt's four fields as params.
    merged = d.submit(
        {
            "in.document.partial.v1.json.gz": d.output(
                parsed, "document.partial.v1.json.gz"
            ),
            "in.ocr.json": ocr,
        },
        kind="merge",
        inputs=("in.document.partial.v1.json.gz", "in.ocr.json"),
        ordinal=3,
    )
    assert d.sup.turn()
    record = d.status(merged)
    assert record["status"] == "done"
    assert record["params"] == {"ocr_execution": OCR_EXECUTION}
    merge_result = json.loads(d.output(merged))
    assert merge_result["status"] == "ok"
    assert {key: merge_result[key] for key in EXPECTED_MERGE} == {
        "parse_revision": parsed_result["parse_revision"],
        "source_sha256": hashlib.sha256(pdf).hexdigest(),
        "ocr_pages": [1, 2],
        "missing_pages": [],
    }
    final = json.loads(gzip.decompress(d.output(merged, "document.v1.json.gz")))
    assert (final["partial"], final["ocr_execution"]) == (False, OCR_EXECUTION)
    assert final["counts"]["ocr_pages"] == 2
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
    record = d.status(invocation_id)
    assert (record["status"], record["kill_reason"]) == ("killed", "lease")
    d.contained()


LIMITS = """
import json, resource
limits = [resource.getrlimit(resource.RLIMIT_CORE), resource.getrlimit(resource.RLIMIT_CPU)]
open("result.json", "w").write(json.dumps(limits))
"""


def test_the_child_runs_at_core_one_and_the_cpu_pair(
    deploy: Callable[..., Deployment],
) -> None:
    # Core 1, never 0: the host's piped core_pattern handler gets nothing.
    d = deploy(hostile(LIMITS))
    invocation_id = d.submit({"in.txt": b"x"}, kind="inspect")
    assert d.sup.turn()
    assert d.status(invocation_id)["status"] == "done"
    seconds = CAPS["cpu_seconds"]
    assert json.loads(d.output(invocation_id)) == [[1, 1], [seconds, seconds + 1]]
    d.contained()


def test_a_spinning_child_is_killed_at_its_cpu_cap(
    deploy: Callable[..., Deployment],
) -> None:
    # RLIMIT_CPU's soft limit sends SIGXCPU at the cap: killed, for "cpu".
    d = deploy(hostile("while True:\n    pass"))
    invocation_id = d.submit(
        {"in.txt": b"x"}, kind="inspect", caps=dict(CAPS, cpu_seconds=1)
    )
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert (record["status"], record["kill_reason"]) == ("killed", "cpu")
    d.contained()


def test_a_child_ignoring_sigxcpu_dies_at_the_hard_limit(
    deploy: Callable[..., Deployment],
) -> None:
    # The hard limit, one second later, is SIGKILL: an ordinary failure.
    code = "import signal\nsignal.signal(signal.SIGXCPU, signal.SIG_IGN)\nwhile True:\n    pass"
    d = deploy(hostile(code))
    invocation_id = d.submit(
        {"in.txt": b"x"}, kind="inspect", caps=dict(CAPS, cpu_seconds=1)
    )
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert record["status"] == "failed" and "kill_reason" not in record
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
    record = d.status(invocation_id)
    assert (record["status"], record["kill_reason"]) == ("killed", "output_files")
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
                    install_filter=seccomp.install(seccomp.load_program()),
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
        seccomp.install(seccomp.load_program(architecture)), architecture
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


# -- storage ------------------------------------------------------------------------

FILLER = ".fill"
"""A broker's own file in its inbox: no parent id, so the scanner never opens it."""


def fill(volume: Path, room: int) -> int:
    """As the broker: write into the inbox until the volume is full, then free ``room``."""
    fd = os.open(volume / "inbox" / FILLER, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    written = 0
    try:
        for size in (1 << 20, 1 << 12, 1):
            chunk = b"f" * size
            while True:
                try:
                    written += os.write(fd, chunk)
                except OSError as exc:
                    if exc.errno != errno.ENOSPC:
                        raise
                    break
        os.ftruncate(fd, written - room)
    finally:
        os.close(fd)
    return written


@pytest.mark.parametrize("room", [0, 16 << 10], ids=["no-room", "room-for-a-status"])
def test_a_broker_filling_its_volume_fails_only_its_own_invocation(
    deploy: Callable[..., Deployment], room: int
) -> None:
    # The child writes a 60 kB result; once it has exited, the broker fills
    # its own volume (§5.1: outside every reservation) so that publishing
    # fails. With no room left the status cannot be written either.
    child = hostile("open('result.json', 'w').write('\"' + 'x' * 60_000 + '\"')")
    filled: list[int] = []

    def launch(spec: ChildSpec, reaper: Reaper) -> ChildRun:
        run = child(spec, reaper)
        if not filled:
            filled.append(as_broker(lambda: fill(VOLUMES / "alpha", room)))
        return run

    d = deploy(launch, brokers=(broker(), BETA), volumes=True)
    victim = d.submit({"in.txt": b"a"}, kind="inspect", caps=SMALL)
    pending = d.submit({"in.txt": b"b"}, kind="inspect", caps=SMALL, parent_id="run-2")
    first = d.submit({"in.txt": b"c"}, kind="inspect", caps=SMALL, broker="beta")
    assert d.sup.turn()  # alpha's victim, then beta's first
    assert filled and d.status(first, broker="beta")["status"] == "done"
    assert not (d.alpha / ".out" / victim).exists()  # nothing published
    if room:
        record = d.status(victim)
        assert (record["status"], record["outputs"]) == ("storage_exhausted", [])
    else:
        assert not (d.alpha / ".status" / victim).exists()
        assert any(e["event"] == "status_unwritten" for e in d.events)

    # alpha's next invocation is refused while its volume stays full; beta
    # keeps admitting and completing; the victim is never run again.
    second = d.submit({"in.txt": b"d"}, kind="inspect", caps=SMALL, broker="beta")
    d.sup.turn()
    assert d.status(second, broker="beta")["status"] == "done"
    assert not (d.alpha / ".claims" / pending).exists()
    assert any(
        e == {"event": "refused", "broker": "alpha", "reason": "capacity_exhausted"}
        for e in d.events
    )
    as_broker(lambda: (VOLUMES / "alpha" / "inbox" / FILLER).unlink())
    assert d.sup.turn()
    assert d.status(pending)["status"] == "done"
    assert len(d.specs) == 4  # victim, first, second, pending: no replay
    assert (d.alpha / ".claims" / victim).exists()  # its tombstone
    d.contained()


DISK_BROKERS = {
    "beta": BETA,
    "gamma": broker("gamma", uid=4444, gid=4444, parent_types=("gamma",)),
    "delta": broker("delta", uid=4545, gid=4545, parent_types=("delta",)),
}
# A done parse publishes exactly one envelope beside its result (A2).
PARSE_OUTPUTS = ("result.json", "document.partial.v1.json.gz")
WRITE_OUTPUTS = """
import sys
for name in sys.argv[2:]:
    open(name, "wb").write(b"o" * int(sys.argv[1]))
"""


def allocated(volume: Path) -> tuple[int, int]:
    """Bytes allocated to every inode on the volume, directories included; inodes."""
    total, inodes = os.lstat(volume).st_blocks * 512, 1
    for directory, subdirectories, files in os.walk(volume):
        for name in subdirectories + files:
            total += os.lstat(os.path.join(directory, name)).st_blocks * 512
            inodes += 1
    return total, inodes


def used(volume: Path) -> tuple[int, int] | None:
    """What ``statvfs`` shows in use, for a volume no one else writes to."""
    info = os.statvfs(volume)
    if info.f_blocks * info.f_frsize > 1 << 30:
        return None  # a named volume: the Docker data root, shared with the host
    return (info.f_blocks - info.f_bfree) * info.f_frsize, info.f_files - info.f_ffree


@pytest.mark.parametrize("name", DISK_BROKERS, ids=["tmpfs", "data-root", "xfs"])
def test_peak_disk_stays_within_the_reservation(
    deploy: Callable[..., Deployment], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # The worst case the caps allow: the input and every output end one byte
    # into a block, and on ext4 or xfs every directory takes space.
    if not os.path.ismount(VOLUMES / name):
        pytest.skip(f"the runner provides no /work/{name}")
    block = os.statvfs(VOLUMES / name).f_frsize
    blocks_each = (CAPS["max_output_bytes"] // len(PARSE_OUTPUTS) - 1) // block
    each = blocks_each * block + 1
    size = (CAPS["max_input_bytes"] - 1) // block * block + 1
    d = deploy(
        hostile(WRITE_OUTPUTS, each, *PARSE_OUTPUTS),
        brokers=(DISK_BROKERS[name],),
        volumes=True,
    )
    volume = d.work / name
    peaks: list[tuple[tuple[int, int], tuple[int, int] | None]] = []

    def measured(exec_fd: int, invocation_id: str, me: Identity) -> bool:
        # Every copy is still there: the inbox entry and the private tree,
        # the outbox, the claim and the status.
        peaks.append((allocated(volume), used(volume)))
        return discard_tree(exec_fd, invocation_id, me)

    monkeypatch.setattr(supervisor_module, "discard_tree", measured)
    before = (allocated(volume), used(volume))
    invocation_id = d.submit(
        {"in.pdf": b"i" * size},
        broker=name,
        kind="parse",
        inputs=("in.pdf",),
        parent_id=f"{name}-run",
    )
    assert d.sup.turn()
    assert d.status(invocation_id, broker=name)["status"] == "done"
    reservation = json.loads((volume / ".claims" / invocation_id).read_bytes())[
        "reservation"
    ]
    ((walked, seen),) = peaks
    grown = (walked[0] - before[0][0], walked[1] - before[0][1])
    assert grown[0] >= 2 * size + 2 * len(PARSE_OUTPUTS) * each  # all there
    assert grown[0] <= reservation["bytes"], (grown, reservation)
    assert grown[1] <= reservation["inodes"], (grown, reservation)
    if seen is not None and before[1] is not None:
        shown = (seen[0] - before[1][0], seen[1] - before[1][1])
        assert shown[0] <= reservation["bytes"], (shown, reservation)
        assert shown[1] <= reservation["inodes"], (shown, reservation)
