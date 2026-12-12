"""Compile a dimension-parametric composition and reject unproved factor use."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_shared_solve_and_original_residual(tmp_path):
    if not shutil.which("lake"):
        pytest.skip("Lean is unavailable")
    root = Path(__file__).parents[2]
    path = root / "tests" / "fixtures" / "proofs" / "SharedSolve.lean"

    def check(file):
        return subprocess.run(
            ["lake", "env", "lean", str(file)],
            cwd=root / "lean",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
        )

    result = check(path)
    assert result.returncode == 0, result.stdout
    negative = tmp_path / "Invalid.lean"
    negative.write_text(path.read_text().replace("provider factor premise", "provider factor"))
    result = check(negative)
    assert result.returncode != 0 and "error" in result.stdout, result.stdout
