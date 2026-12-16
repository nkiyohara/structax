"""Build the Lean library once for every worker and test directory of a run."""

import shutil
import subprocess
from pathlib import Path

import pytest
from filelock import FileLock

LEAN = Path(__file__).resolve().parents[2] / "lean"


@pytest.fixture(scope="session")
def lean_library(tmp_path_factory, pytestconfig):
    if shutil.which("lake") is None:
        pytest.skip("Lean is not installed")
    base = tmp_path_factory.getbasetemp()
    if hasattr(pytestconfig, "workerinput"):
        base = base.parent
    # `tests/architecture/conftest.py` uses the same lock and marker.
    ready = base / "lean-built"
    with FileLock(LEAN / ".lake" / "structax-tests.lock", timeout=3600):
        if not ready.exists():
            subprocess.run(["lake", "--wfail", "build"], cwd=LEAN, check=True, timeout=3600)
            ready.touch()
