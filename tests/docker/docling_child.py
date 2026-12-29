"""
One Docling parse in a fresh process, for the ``[docling]`` image (``T65a``).

    python -I tests/docker/docling_child.py identity THREADS
    python -I tests/docker/docling_child.py peaks THREADS

Both build a ``DoclingParser`` with ``DoclingLimits(threads=THREADS)`` from
``DOCTOOLS_DOCLING_MODELS`` and parse the same corpus: a page of text, a
scanned page and a list page, then a ruled table. A fresh process per value
keeps torch's process-wide thread setting from leaking between values.

* ``identity`` prints the JCS of every parsed document, then fails unless
  torch ran with exactly the parser's applied threads: THREADS, or 1 on arm64. ``tests/test_docling.py``
  compares the bytes at 1 and at ``DOCLING_THREADS_MAX``.
* ``peaks`` prints, as JSON: the machine, the peak virtual size (``VmPeak``,
  what the sandbox's ``RLIMIT_AS`` bounds), the peak resident size
  (``VmHWM``), the most threads seen at once (sampled every 5 ms, the
  sampler itself not counted), and the load and parse times. The CI job
  ``docling`` runs it on x86_64 and arm64 (``T65`` decision 5, ``T65a``).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from doctools_m8._jcs import canonicalize  # noqa: E402
from doctools_m8.docling import DoclingLimits, DoclingParser  # noqa: E402
from tests.pdf_factory import make_pdf, make_table_pdf  # noqa: E402


def corpus(directory: Path) -> list[Path]:
    """The fixtures ``tests/test_docling.py`` parses, written to ``directory``."""
    text = make_pdf(
        directory / "text.pdf",
        [
            [
                ("Introduction", 20),
                ("This is the first paragraph of body text, which is long enough.", 10),
                ("It continues on another line here.", 10),
            ],
            "scan",
            [
                ("Results", 18),
                ("- first item in a list", 10),
                ("- second item in a list", 10),
            ],
        ],
    )
    rows = [
        ("Region", "Units", "Revenue"),
        ("North", "120", "4,800"),
        ("South", "95", "3,610"),
    ]
    table = make_table_pdf(
        directory / "table.pdf", "Quarterly figures", rows, "Table 1: units."
    )
    return [text, table]


def _status() -> dict[str, str]:
    lines = Path("/proc/self/status").read_text(encoding="ascii").splitlines()
    return {
        key: value.strip() for key, _, value in (line.partition(":") for line in lines)
    }


def _kib(field: str) -> int:
    return int(_status()[field].split()[0])


def identity(threads: int) -> int:
    import torch

    parser = DoclingParser(
        os.environ["DOCTOOLS_DOCLING_MODELS"], limits=DoclingLimits(threads=threads)
    )
    with tempfile.TemporaryDirectory() as directory:
        for path in corpus(Path(directory)):
            document = parser.parse(path)
            sys.stdout.buffer.write(canonicalize(document.model_dump(mode="json")))
            sys.stdout.buffer.write(b"\n")
    if torch.get_num_threads() != parser.threads:
        print(f"torch ran with {torch.get_num_threads()} threads", file=sys.stderr)
        return 1
    return 0


def peaks(threads: int) -> int:
    seen = [0]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            seen[0] = max(seen[0], int(_status()["Threads"]))
            time.sleep(0.005)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    start = time.monotonic()
    parser = DoclingParser(
        os.environ["DOCTOOLS_DOCLING_MODELS"], limits=DoclingLimits(threads=threads)
    )
    loaded = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        pages = sum(len(parser.parse(path).pages) for path in corpus(Path(directory)))
    done = time.monotonic()
    stop.set()
    sampler.join()
    report = {
        "machine": platform.machine(),
        "threads_setting": threads,
        "threads_applied": parser.threads,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "vm_peak_mib": round(_kib("VmPeak") / 1024),
        "vm_hwm_mib": round(_kib("VmHWM") / 1024),
        "threads_peak": seen[0] - 1,
        "load_seconds": round(loaded - start, 1),
        "parse_seconds": round(done - loaded, 1),
        "pages": pages,
    }
    print(json.dumps(report, sort_keys=True))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in {"identity", "peaks"}:
        print(__doc__, file=sys.stderr)
        return 2
    run = identity if argv[1] == "identity" else peaks
    return run(int(argv[2]))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
