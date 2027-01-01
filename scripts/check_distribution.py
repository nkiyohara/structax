"""Check the sdist and wheel, then exercise proof discovery outside the checkout."""

import argparse
import os
import subprocess
import tarfile
import tempfile
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/structax"
INDEX = "interop/lean/theorem_index.json"


def check_package(names, index, metadata, version):
    info = BytesParser().parsebytes(metadata)
    if info["Name"] != "structax" or info["Version"] != version:
        raise ValueError("Distribution metadata disagrees with pyproject.toml")
    if index != (PACKAGE / INDEX).read_bytes():
        raise ValueError("Distribution theorem index differs from the checked index")
    if names.count(INDEX) != 1 or names.count("structures.py") != 1:
        raise ValueError("Expected one theorem index and one structures catalog")
    for name in names:
        if (
            Path(name).name in {"_staging.py", "legacy_ledger.toml"}
            or name.startswith("structures/")
            or any(part.startswith("_next_") for part in name.split("/"))
        ):
            raise ValueError(f"Staging file in distribution {name}")


def check_archives(directory):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    (sdist,) = directory.glob("*.tar.gz")
    (wheel,) = directory.glob("*.whl")
    with tarfile.open(sdist) as archive:
        root = f"structax-{version}/"
        prefix = root + "src/structax/"
        check_package(
            [n.removeprefix(prefix) for n in archive.getnames() if n.startswith(prefix)],
            archive.extractfile(prefix + INDEX).read(),
            archive.extractfile(root + "PKG-INFO").read(),
            version,
        )
    with ZipFile(wheel) as archive:
        prefix = "structax/"
        check_package(
            [n.removeprefix(prefix) for n in archive.namelist() if n.startswith(prefix)],
            archive.read(prefix + INDEX),
            archive.read(f"structax-{version}.dist-info/METADATA"),
            version,
        )
    return wheel


OFFLINE_CHECK = """
import os
import shutil
import sys
from pathlib import Path

os.environ["PATH"] = ""
assert not shutil.which("lean") and not shutil.which("lake")
import numpy as np
import structax as stx

assert Path(stx.__file__).is_relative_to(sys.prefix)
with stx.use_backend("numpy"):
    d, b = np.array([2., 4.]), np.array([[6., 8.], [8., -4.]])
    query = stx.solve(stx.diag(d), b)
    ordinary = stx.plan(query)
    np.testing.assert_array_equal(ordinary(query), [[3., 4.], [2., -1.]])
    assert "structax.interop.lean" not in sys.modules
    from structax.interop import lean
    try:
        lean.plan(query, lean_root=Path.cwd())
    except lean.VerificationError as error:
        assert error.reason == "checker_unavailable"
    else:
        raise AssertionError("The checker is unavailable in this installation")
    assert stx.plan(query) is ordinary
    # The wheel includes the project pins, but checking still needs a Lean process.
    project = Path(stx.__file__).parent / "interop" / "_lean"
    try:
        lean.check(ordinary, lean_root=project)
    except stx.Unsupported as error:
        assert "requires Lake and Lean" in str(error)
    else:
        raise AssertionError("A missing checker must never issue an executable")
    operator = stx.diag(np.array([2., 4.]), stx.positive_definite)
    plan = stx.plan(stx.solve(operator, np.ones(2)))
    declared = lean.theorems()
    citations = {rule.proof for rule in plan.rules_used}
    assert "Structax.Closure.inv_diagonal" in citations
    assert citations <= declared
    assert "Structax.CheckedSolve.bounds_of_solve" in declared
    print(stx.__version__, len(declared), sorted(citations))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--extensions-report", type=Path)
    args = parser.parse_args()
    wheel = check_archives(args.directory.resolve())
    with tempfile.TemporaryDirectory() as work:
        env = Path(work) / "env"
        subprocess.run(["uv", "venv", str(env)], cwd=work, check=True)
        python = env / "bin" / "python"
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), str(wheel)], cwd=work, check=True
        )
        subprocess.run([str(python), "-I", "-c", OFFLINE_CHECK], cwd=work, check=True)
        if args.extensions_report:
            subprocess.run(
                ["uv", "pip", "install", "--python", str(python), "pytest>=8", "filelock>=3.12"],
                cwd=work,
                check=True,
            )
            # The copied external packages spawn fresh interpreters outside the checkout.
            tests = ROOT / "tests/architecture"
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-m",
                    "pytest",
                    "-q",
                    f"--junitxml={args.extensions_report.resolve()}",
                    f"{tests}/test_operator_laws.py::test_minimal_non_self_adjoint_operator",
                    f"{tests}/test_operator_laws.py::test_conditional_solve_bounds_keep_column_failures",
                    f"{tests}/test_out_of_tree_extensions.py::test_external_update_and_original_residual",
                    f"{tests}/test_out_of_tree_extensions.py::test_external_joint_solve_and_selection",
                ],
                cwd=work,
                env={**os.environ, "PYTHONPATH": "", "JAX_PLATFORMS": "cpu"},
                check=True,
            )


if __name__ == "__main__":
    main()
