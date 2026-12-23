"""Retired implementation paths must stay out of the source distribution."""

import ast
import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "src" / "structax"


def _check_cutover(project):
    metadata = tomllib.loads((project / "pyproject.toml").read_text())["project"]
    if Version(metadata["version"]) < Version("0.4.0.dev0"):
        raise ValueError("The project version predates the 0.4 cutover")
    if (project / "tests/architecture/legacy_ledger.toml").exists():
        raise ValueError("The architecture exception ledger has been retired")


def test_project_cutover():
    _check_cutover(PROJECT)


def test_cutover_controls(tmp_path):
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text('[project]\nversion = "0.3.3"')
    with pytest.raises(ValueError, match="version"):
        _check_cutover(tmp_path)
    for version in ("0.4.0.dev0", "0.4.0", "0.5.0"):
        manifest.write_text(f'[project]\nversion = "{version}"')
        _check_cutover(tmp_path)
    ledger = tmp_path / "tests/architecture/legacy_ledger.toml"
    ledger.parent.mkdir(parents=True)
    ledger.touch()
    with pytest.raises(ValueError, match="ledger"):
        _check_cutover(tmp_path)


def _catalog_imports(root):
    # Switching branches leaves ignored bytecode below the former package.
    # A legacy .pyc outside __pycache__ can still be imported.
    for path in (root / "structures").rglob("*"):
        if path.is_file() and not (path.parent.name == "__pycache__" and path.suffix == ".pyc"):
            raise ValueError(f"structures must be a single file, found {path}")
    for node in ast.parse((root / "structures.py").read_text()).body:
        match node:
            case ast.Expr(value=ast.Constant(value=str())):
                continue
            case ast.ImportFrom(level=1, module=str(module), names=names) if module.startswith(
                "families."
            ) or module in {"methods", "operators", "algebra.axis_ops"}:
                yield from (name.name for name in names)
            case ast.Assign(targets=[ast.Name(id="__all__")]) | ast.FunctionDef(name="__dir__"):
                continue
            case _:
                raise ValueError(f"Implementation in the catalog at line {node.lineno}")


def test_structures_only_exports_provider_objects():
    from structax import structures

    assert sorted(_catalog_imports(ROOT)) == sorted(structures.__all__)


def test_catalog_rejects_forwarders_and_implementations(tmp_path):
    valid = "from .families.tiled import tiled_kernel\n"
    path = tmp_path / "structures.py"
    path.write_text(valid)
    assert list(_catalog_imports(tmp_path)) == ["tiled_kernel"]
    path.write_text(valid + "def extra(): pass")
    with pytest.raises(ValueError, match="Implementation"):
        list(_catalog_imports(tmp_path))
    path.write_text(valid)
    old = tmp_path / "structures"
    cache = old / "sparse" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "__init__.cpython-313.pyc").touch()
    assert list(_catalog_imports(tmp_path)) == ["tiled_kernel"]
    for leftover in (old / "__init__.pyc", old / "sparse" / "direct.py"):
        leftover.touch()
        with pytest.raises(ValueError, match="single file"):
            list(_catalog_imports(tmp_path))
        leftover.unlink()


def _staging_files(root):
    return {
        path.relative_to(root)
        for path in root.rglob("*.py")
        if path.name == "_staging.py"
        or any(part.startswith("_next_") for part in path.relative_to(root).parts)
        or "# compat(v0.4)" in path.read_text()
    }


def test_no_staged_implementations():
    assert not _staging_files(ROOT)


def test_staging_controls(tmp_path):
    (tmp_path / "library.py").write_text("class Library: pass")
    assert not _staging_files(tmp_path)
    cases = ["_staging.py", "_next_library.py", "_next_api/core.py", "alias.py"]
    for case in cases:
        path = tmp_path / case
        path.parent.mkdir(exist_ok=True)
        path.write_text("# compat(v0.4)" if case == "alias.py" else "")
    assert _staging_files(tmp_path) == set(map(Path, cases))
