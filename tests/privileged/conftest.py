"""Fixtures of the privileged suites: the subreaper and the deployments."""

from __future__ import annotations

import ctypes
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from doctools_m8.sandbox.settings import BrokerConfig, Caps
from tests.privileged.harness import CAPS, PRIVILEGED, VOLUMES, Deployment, Launch, wipe
from tests.sandbox_support import broker, settings


@pytest.fixture(scope="module", autouse=True)
def subreaper() -> None:
    """Orphans come back to the test process, as they do to the PID 1 supervisor."""
    if PRIVILEGED:
        libc = ctypes.CDLL(None, use_errno=True)
        assert libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER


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
                wipe(VOLUMES / entry.name, (entry.uid, entry.gid))
    shutil.rmtree(root, ignore_errors=True)
