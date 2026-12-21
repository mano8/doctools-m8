"""Package import, version parity and core-dependency boundary checks."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import doctools_m8

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports_and_exposes_version() -> None:
    """The package exports ``__version__`` and, lazily, ``render_markdown``."""
    assert doctools_m8.__all__ == ["__version__", "render_markdown"]
    from doctools_m8.markdown import render_markdown

    assert doctools_m8.render_markdown is render_markdown
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        doctools_m8.nope  # noqa: B018


def test_importing_the_package_imports_no_model() -> None:
    """``render_markdown`` loads on first use, not with the package."""
    script = (
        "import sys, doctools_m8\n"
        "assert 'doctools_m8.markdown' not in sys.modules\n"
        "assert 'pydantic' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-I", "-c", script], cwd=ROOT, check=True)


def test_version_matches_pyproject() -> None:
    """``__version__`` equals the pyproject literal."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == doctools_m8.__version__


def test_changelog_has_current_version_heading() -> None:
    """CHANGELOG.md carries a Keep a Changelog heading for the version."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    pattern = (
        rf"^## \[{re.escape(doctools_m8.__version__)}\] - \d{{4}}-\d{{2}}-\d{{2}}$"
    )
    assert re.search(pattern, text, re.MULTILINE)


def test_core_dependencies_are_pydantic_only() -> None:
    """The core wheel depends on pydantic alone."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    names = {re.split(r"[<>=!~ ]", d)[0] for d in data["project"]["dependencies"]}
    assert names == {"pydantic"}


def test_extras_match_the_scaffold_contract() -> None:
    """Each extra carries exactly the dependency set T7 ratifies."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]

    def names(extra: str) -> set[str]:
        return {re.split(r"[<>=!~ ]", d)[0] for d in extras[extra]}

    assert names("pdf") == {"pypdfium2"}
    # The floor is the release whose seed loader refuses a link, a non-regular
    # file and any group or other bit (0.3.2, T42b), below the next minor.
    sdk = ["ai-sdk-m8[jobcontext]>=0.3.2,<0.4.0"]
    assert extras["sandbox"] == sdk
    assert "pyseccomp==0.1.2" in extras["test"]
    assert extras["provenance"] == sdk
    # T65: an exact Docling pin (the pinned models' layout depends on it).
    assert extras["docling"] == ["docling==2.156.0", "pypdfium2>=4"]


CORE_MODULES = (
    "doctools_m8",
    "doctools_m8._blocks",
    "doctools_m8._jcs",
    "doctools_m8._jsonstream",
    "doctools_m8.artifact",
    "doctools_m8.chunking",
    "doctools_m8.docling_models",
    "doctools_m8.extraction",
    "doctools_m8.markdown",
    "doctools_m8.models",
    "doctools_m8.ocr",
    "doctools_m8.protocols",
    "doctools_m8.revisions",
    "doctools_m8.text",
)


def test_core_wheel_has_no_native_dependency_or_optional_import() -> None:
    """A clean interpreter can import every core module without extras
    installed, and none imports ``cryptography``, ``ai_sdk_m8`` or
    ``pypdfium2``."""
    script = (
        "import importlib, sys\n"
        f"for name in {CORE_MODULES!r}:\n"
        "    importlib.import_module(name)\n"
        "assert 'cryptography' not in sys.modules\n"
        "assert 'ai_sdk_m8' not in sys.modules\n"
        "assert 'pypdfium2' not in sys.modules\n"
        "assert 'docling' not in sys.modules\n"
        "assert 'urllib.request' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-I", "-c", script], cwd=ROOT, check=True)


def test_import_performs_no_io() -> None:
    """Importing the core modules opens no file but their own sources and
    touches no socket, process or filesystem mutation (audit events).
    Pydantic's one-time plugin discovery is warmed up first: it is the
    dependency's I/O, not this package's."""
    script = (
        "import gzip, hashlib, importlib, struct, sys, zlib, pydantic\n"
        "class _Warm(pydantic.BaseModel):\n"
        "    x: int = 0\n"
        "events = []\n"
        "def hook(event, args):\n"
        "    if event == 'open' and not str(args[0]).endswith(('.py', '.pyc')):\n"
        "        events.append((event, str(args[0])))\n"
        "    elif event.split('.')[0] in {'socket', 'subprocess', 'shutil',\n"
        "                                 'urllib', 'http', 'tempfile'}:\n"
        "        events.append((event,))\n"
        "    elif event in {'os.system', 'os.posix_spawn', 'os.exec',\n"
        "                   'os.remove', 'os.rename', 'os.mkdir'}:\n"
        "        events.append((event,))\n"
        "sys.addaudithook(hook)\n"
        f"for name in {CORE_MODULES!r}:\n"
        "    importlib.import_module(name)\n"
        "assert not events, events\n"
    )
    subprocess.run([sys.executable, "-I", "-c", script], cwd=ROOT, check=True)
