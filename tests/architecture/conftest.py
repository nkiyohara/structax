"""Share the warning-free Lean build across proof suites in each worker."""

import shutil
import subprocess
from pathlib import Path

import pytest

LEAN = Path(__file__).resolve().parents[2] / "lean"


@pytest.fixture(scope="session")
def lean_library():
    if shutil.which("lake") is None:
        pytest.skip("Lean is not installed")
    subprocess.run(["lake", "--wfail", "build"], cwd=LEAN, check=True, timeout=3600)
