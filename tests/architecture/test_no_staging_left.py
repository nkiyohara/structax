"""Retired implementation paths must stay out of the source distribution."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src" / "structax"


def _catalog_imports(root):
    if (root / "structures").exists():
        raise ValueError("structures must be a single file")
    for node in ast.parse((root / "structures.py").read_text()).body:
        match node:
            case ast.Expr(value=ast.Constant(value=str())):
                continue
            case ast.ImportFrom(level=1, module=str(module), names=names) if (
                module.startswith("families.") or module == "methods"
            ):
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
    (tmp_path / "structures").mkdir()
    with pytest.raises(ValueError, match="single file"):
        list(_catalog_imports(tmp_path))
