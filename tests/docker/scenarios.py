#!/usr/bin/env python3
"""
Deployment scenarios of the parser sandbox (T42), driven from the host.

Every supervisor is PID 1 of its own container (its own PID namespace),
with exactly the D-25 capabilities, a read-only root and a masked
``/dev/mqueue``; all of them share one ext4 named volume as
``/work/alpha``. A broker container (uid 4242) submits jobs and a root
observer container reads the trees. This driver uses only the standard
library and the docker CLI; the attempt processes are looked up in the
host's ``/proc``.

1. **Death and restart.** A supervisor is killed (``SIGKILL`` to PID 1)
   while its child parses a 2000-page PDF. No attempt-uid process survives
   the PID namespace. Two new replicas complete a later job and never run
   the killed one again: its claim is a tombstone. Once its lease and the
   grace have passed, they sweep its orphaned private tree, while the later
   job's status and outbox stay.
2. **Replicas racing.** Three replicas, each with its own attempt-uid
   range, share a burst of 24 jobs; a fourth whose range overlaps two live
   ones refuses to start. One replica is killed mid-burst, possibly holding
   the admission lock. Every job is claimed exactly once and completed once,
   except at most the one the killed replica was running.

    python3 tests/docker/scenarios.py [image]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

IMAGE = sys.argv[1] if len(sys.argv) > 1 else "doctools-m8-sandbox-test"
D25 = [
    "--read-only",
    "--network",
    "none",
    "--ipc",
    "none",
    "--cap-drop",
    "ALL",
    *("--cap-add CHOWN --cap-add DAC_READ_SEARCH --cap-add SETUID".split()),
    *("--cap-add SETGID --cap-add KILL".split()),
    "--security-opt",
    "no-new-privileges",
]
BROKER = {
    "name": "alpha",
    "uid": 4242,
    "gid": 4242,
    "parent_types": ["run"],
    "volume_bytes": 1 << 50,
    "volume_inodes": 1 << 40,
}
UID_BASE = 200_000
UIDS_PER_REPLICA = 100
ATTEMPT_UIDS = range(UID_BASE, UID_BASE + 4 * UIDS_PER_REPLICA)
"""Replica ``n``'s own range starts at ``UID_BASE + n * UIDS_PER_REPLICA``:
supervisors sharing a volume must hold disjoint ranges or refuse to start."""
LEASE_GRACE_SECONDS = 60
CAPS = {
    "max_pages": 2000,
    "max_render_pixels": 1_000_000,
    "max_text_bytes": 16 << 20,
    "max_output_bytes": 32 << 20,
    "max_output_files": 4,
    "cpu_seconds": 60,
    "memory_bytes": 1 << 30,
    "nproc": 16,
    "max_stream_bytes": 4096,
    "max_input_bytes": 4 << 20,
}

SUBMIT = """
import json, os, sys, uuid
from pathlib import Path
from tests.pdf_factory import make_pdf
caps = json.loads(sys.argv[1])
ids = []
for job in json.loads(sys.argv[2]):
    invocation_id = str(uuid.uuid4())
    entry = Path("/work/alpha/inbox") / job["parent"] / invocation_id
    entry.mkdir(parents=True)
    if job["pages"]:
        line = [(f"Line {i} of a page with words to extract", 10) for i in range(40)]
        make_pdf(entry / "in.pdf", [line] * job["pages"])
        name = "in.pdf"
    else:
        (entry / "in.txt").write_bytes(b"hello\\n")
        name = "in.txt"
    body = {
        "v": 1,
        "parent": {"type": "run", "id": job["parent"], "attempt": 1},
        "invocation_id": invocation_id,
        "ordinal": 1,
        "kind": job["kind"],
        "inputs": [name],
        "requested_caps": caps,
        "lease_seconds": job["lease"],
        "produced_at": "2026-12-05T10:00:00Z",
    }
    if job["kind"] == "parse":
        body["params"] = {"object_id": "obj-" + invocation_id[:8], "ocr_enabled": False}
    temporary = entry / ".job.json.tmp"
    temporary.write_bytes(json.dumps(body).encode())
    os.rename(temporary, entry / "job.json")  # the manifest appears whole, last
    ids.append(invocation_id)
print(json.dumps(ids))
"""

OBSERVE = """
import json, os
root = "/work/alpha"
def records(tree):
    found = {}
    for name in sorted(os.listdir(f"{root}/{tree}")):
        if name.startswith(".tmp-"):
            continue
        with open(f"{root}/{tree}/{name}", "rb") as handle:
            data = json.loads(handle.read())
        found[name] = data.get("record", data)
    return found
print(json.dumps({
    "claims": records(".claims"),
    "status": records(".status"),
    "exec": sorted(os.listdir(f"{root}/.exec")),
    "out": sorted(os.listdir(f"{root}/.out")),
}))
"""


def docker(*args: str, stdin: str | None = None, check: bool = True) -> str:
    done = subprocess.run(
        ["docker", *args], input=stdin, capture_output=True, text=True, check=False
    )
    if check and done.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args[:2])}: {done.stderr.strip()}")
    return done.stdout


def wait_for(what: str, predicate: Callable[[], Any], timeout: float) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def attempt_pids() -> list[int]:
    """Host processes holding an attempt uid (real, effective, saved or fs)."""
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            status = Path("/proc", name, "status").read_text()
        except OSError:
            continue
        for line in status.splitlines():
            if line.startswith("Uid:"):
                if any(int(uid) in ATTEMPT_UIDS for uid in line.split()[1:5]):
                    found.append(int(name))
                break
    return found


class Deployment:
    """One shared volume, its seed, and the supervisor replicas started on it."""

    def __init__(self, label: str, keys: Path) -> None:
        self.volume = f"doctools-scenario-{label}-{os.getpid()}"
        self.seed = keys / "seed"
        self.replicas: list[str] = []
        docker("volume", "create", self.volume)

    def start(self, name: str) -> str:
        container = self.run(name, UID_BASE + len(self.replicas) * UIDS_PER_REPLICA)
        wait_for(f"{container} to start", lambda: self.started(container), 60)
        return container

    def refused(self, name: str, uid_base: int) -> str:
        """Start a replica that must refuse; the detail it gave."""
        container = self.run(name, uid_base)
        wait_for(f"{container} to exit", lambda: not self.running(container), 60)
        code = docker("inspect", "-f", "{{.State.ExitCode}}", container).strip()
        assert code == "1", code
        logs = subprocess.run(
            ["docker", "logs", container], capture_output=True, text=True, check=False
        )
        for line in logs.stderr.splitlines():  # the refusal goes to stderr
            event = json.loads(line) if line.startswith("{") else {}
            if event.get("event") == "refused":
                return str(event["detail"])
        raise AssertionError(f"{container} exited without a refusal: {logs.stderr}")

    def run(self, name: str, uid_base: int) -> str:
        container = f"{self.volume}-{name}"
        docker(
            "run",
            "-d",
            "--name",
            container,
            *D25,
            "--tmpfs",
            "/dev/mqueue:rw,nosuid,nodev,noexec,mode=755",
            "-v",
            f"{self.volume}:/work/alpha",
            "-v",
            f"{self.seed}:/run/secrets/sandbox_attestation_key:ro",
            "-e",
            f"SANDBOX_BROKERS={json.dumps([BROKER])}",
            "-e",
            "SANDBOX_BUILD_MANIFEST_FILE=/src/pyproject.toml",
            "-e",
            "SANDBOX_VOLUME_RESERVE_BYTES=0",
            "-e",
            "SANDBOX_VOLUME_RESERVE_INODES=0",
            "-e",
            "SANDBOX_GC_INTERVAL_SECONDS=1",
            "-e",
            f"WORKER_SANDBOX_UID_BASE={uid_base}",
            "-e",
            f"WORKER_SANDBOX_UID_COUNT={UIDS_PER_REPLICA}",
            IMAGE,
            "python",
            "-m",
            "doctools_m8.sandbox",
        )
        self.replicas.append(container)
        return container

    def running(self, container: str) -> bool:
        return (
            docker("inspect", "-f", "{{.State.Running}}", container).strip() == "true"
        )

    def started(self, container: str) -> bool:
        if '"event": "started"' in docker("logs", container, check=False):
            return True
        if not self.running(container):
            raise AssertionError(docker("logs", container, check=False))
        return False

    def submit(self, *jobs: dict[str, Any]) -> list[str]:
        output = docker(
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--user",
            "4242:4242",
            "--tmpfs",
            "/tmp",
            "-v",
            f"{self.volume}:/work/alpha",
            IMAGE,
            "python",
            "-",
            json.dumps(CAPS),
            json.dumps(list(jobs)),
            stdin=SUBMIT,
        )
        return list(json.loads(output))

    def observe(self) -> dict[str, Any]:
        output = docker(
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "-v",
            f"{self.volume}:/work/alpha",
            IMAGE,
            "python",
            "-",
            stdin=OBSERVE,
        )
        return dict(json.loads(output))

    def completed(self) -> list[str]:
        """Every invocation any replica reported completed, with repeats."""
        ids = []
        for container in self.replicas:
            for line in docker("logs", container, check=False).splitlines():
                if line.startswith("{"):
                    event = json.loads(line)
                    if event.get("event") == "completed":
                        ids.append(event["invocation_id"])
        return ids

    def dump(self) -> None:
        """Every replica's events, for a failed scenario."""
        for container in self.replicas:
            print(f"-- {container}", file=sys.stderr, flush=True)
            subprocess.run(
                ["docker", "logs", container], stdout=sys.stderr, stderr=sys.stderr
            )

    def close(self) -> None:
        for container in self.replicas:
            docker("rm", "-f", container, check=False)
        docker("volume", "rm", "-f", self.volume, check=False)


def job(kind: str, parent: str, *, pages: int = 0, lease: int = 60) -> dict[str, Any]:
    return {"kind": kind, "parent": parent, "pages": pages, "lease": lease}


def death_and_restart(keys: Path) -> None:
    d = Deployment("death", keys)
    try:
        first = d.start("a")
        (big,) = d.submit(job("parse", "run-1", pages=2000, lease=2))
        wait_for("the attempt child", attempt_pids, 60)
        docker("kill", first)  # SIGKILL to PID 1, mid-parse
        wait_for(
            "the attempt child to die with the namespace",
            lambda: not attempt_pids(),
            10,
        )
        seen = d.observe()
        assert big in seen["claims"] and big in seen["exec"], seen
        assert big not in seen["status"], seen
        swept_at = seen["claims"][big]["lease_until"] + LEASE_GRACE_SECONDS
        d.start("b")
        d.start("c")
        (later,) = d.submit(job("inspect", "run-2", lease=600))
        wait_for("the later job", lambda: later in d.observe()["status"], 60)
        wait_for(
            "the orphaned tree to be swept",
            lambda: big not in d.observe()["exec"],
            max(swept_at - time.time(), 0) + 30,
        )
        seen = d.observe()
        assert seen["status"][later]["status"] == "done", seen
        assert later in seen["out"], seen  # spared: its lease is far away
        assert big in seen["claims"] and big not in seen["status"], seen
        assert big not in d.completed()  # never run again
        assert not attempt_pids()
        print(
            "death and restart: the namespace took the child; no replay; "
            "the orphan swept after lease + grace, the later job spared"
        )
    except AssertionError:
        d.dump()
        raise
    finally:
        d.close()


def replicas_racing(keys: Path) -> None:
    d = Deployment("race", keys)
    try:
        first, *_ = [d.start(name) for name in ("r0", "r1", "r2")]
        # Its range meets r1's last and r2's first uids: a running holder refuses.
        detail = d.refused("r3", UID_BASE + UIDS_PER_REPLICA * 3 // 2)
        assert "a running supervisor holds attempt uids" in detail, detail
        ids = d.submit(*(job("inspect", f"run-{n}", lease=30) for n in range(24)))
        wait_for("a few completions", lambda: len(d.observe()["status"]) >= 3, 60)
        docker("kill", first)

        def settled() -> dict[str, Any] | None:
            seen = d.observe()
            missing = [i for i in ids if i not in seen["status"]]
            unclaimed = [i for i in ids if i not in seen["claims"]]
            return seen if not unclaimed and len(missing) <= 1 else None

        seen = wait_for("every job to settle", settled, 120)
        time.sleep(2)  # nothing more may appear: no replay of the orphan
        seen = d.observe()
        orphans = [i for i in ids if i not in seen["status"]]
        assert len(orphans) <= 1, orphans
        ended = {i: seen["status"][i]["status"] for i in ids if i not in orphans}
        assert set(ended.values()) == {"done"}, ended
        completed = d.completed()
        assert sorted(completed) == sorted(set(completed)), "a job completed twice"
        assert set(completed) == set(ids) - set(orphans)
        replicas = {seen["claims"][i]["replica_id"] for i in ids}
        assert len(replicas) >= 2, replicas
        assert not attempt_pids()
        print(
            f"replicas racing: an overlapping range refused; {len(ids)} jobs, "
            f"{len(replicas)} replicas claimed, {len(orphans)} orphan of the "
            "killed replica, none twice"
        )
    except AssertionError:
        d.dump()
        raise
    finally:
        d.close()


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        keys = Path(directory)
        docker(
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{keys}:/keys",
            IMAGE,
            "python",
            "-m",
            "doctools_m8.sandbox",
            "keygen",
            "/keys/seed",
        )
        replicas_racing(keys)
        death_and_restart(keys)
    return 0


if __name__ == "__main__":
    sys.exit(main())
