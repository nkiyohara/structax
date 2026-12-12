"""Small controls exercising the same detectors as the production checks."""

import ast
import subprocess
import sys
import tomllib
from graphlib import CycleError
from pathlib import Path

import pytest
from support.architecture import Inspection, dynamic_import, family_order


def inspect_source(source, module="structax.planner.helper"):
    check = Inspection(module, module.rpartition(".")[0], {"Kronecker"})
    check.visit(ast.parse(source))
    return check.sites


@pytest.mark.parametrize(
    ("allowed", "forbidden", "kind"),
    [
        ("from .. import kernels", "from .. import structures", "provider"),
        ("import numpy", "def local(): import torch as t", "framework"),
        ("x = op.shape", "if backend.name == 'torch': pass", "backend"),
        ("isinstance(op, Value)", "isinstance(op, Kronecker)", "dispatch"),
        ("match x:\n case Value(): pass", "match x:\n case Kronecker(): pass", "dispatch"),
        ("type(x).__name__ == 'Value'", "type(x).__name__ == 'Kronecker'", "dispatch"),
        ("from .. import fields", "from ..operators import Kronecker as K", "provider"),
        ("import importlib", "import importlib as lib\nlib.import_module(path)", "dynamic"),
        ("pass", "__import__('structax.structures.displacement')", "provider"),
        (
            "pass",
            "from importlib import import_module as load\nload('..structures', __package__)",
            "provider",
        ),
    ],
)
def test_paired_controls(allowed, forbidden, kind):
    assert not inspect_source(allowed)
    assert any(f":{kind}:" in site for site in inspect_source(forbidden))


def test_relative_dynamic_edge_and_parent_initializer():
    call = ast.parse("load('.rules', __name__)").body[0].value
    owner = "structax.structures.displacement"
    assert (
        dynamic_import(call, {"load": "importlib.import_module"}, owner, owner) == owner + ".rules"
    )
    assert not inspect_source("from . import fields", "structax.result")
    assert inspect_source("from . import operators", "structax.result")
    assert not inspect_source("import torch", "structax.backends.torch")


def test_family_manifest_needs_complete_acyclic_direct_edges():
    observed = {"a": {"b"}, "b": set()}
    assert family_order({"a": ["b"], "b": []}, observed) == ("b", "a")
    for invalid in ({"a": []}, {"a": [], "b": []}, {"a": ["c"], "b": []}):
        with pytest.raises(ValueError):
            family_order(invalid, observed)
    cycle = {"a": {"b"}, "b": {"a"}}
    with pytest.raises(CycleError):
        family_order(cycle, cycle)


def test_import_linter_really_follows_external_packages(tmp_path):
    config = Path(__file__).parents[2] / "pyproject.toml"
    policy = tomllib.loads(config.read_text())["tool"]["importlinter"]
    assert policy["include_external_packages"]
    package = tmp_path / "structax"
    package.mkdir()
    (tmp_path / "pyproject.toml").write_text(config.read_text())
    for path in (
        "__init__",
        "errors",
        "limits",
        "fields",
        "result",
        "backends",
        "kernels",
        "ir",
        "egraph",
        "planner/__init__",
        "planner/search",
    ):
        file = package / (path + ".py")
        file.parent.mkdir(exist_ok=True)
        file.touch()
    (package / "backends.py").write_text("import torch")
    for expected, source in [(0, "from .. import kernels"), (1, "import torch")]:
        (package / "planner/search.py").write_text(source)
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                "from importlinter.cli import lint_imports_command; lint_imports_command()",
                "--no-cache",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert process.returncode == expected, process.stdout + process.stderr
        if expected:
            assert "structax.planner.search" in process.stdout and "torch" in process.stdout


def test_ledger_allows_removal_only():
    import runpy

    compare = runpy.run_path(str(Path(__file__).parents[2] / "scripts/check_ledger.py"))[
        "additions"
    ]
    base = {"sites": {"owner:site:symbol": 2}}
    assert not compare(base, {"sites": {"owner:site:symbol": 1}})
    assert compare(base, {"sites": {"owner:site:symbol": 3}})
    assert compare(base, {"sites": {"owner:other:symbol": 1}})
    assert compare(base, {"sites": {"other:site:symbol": 1}})


def test_executable_needs_a_descriptor_and_capabilities():
    import numpy as np

    from structax import kernels as k
    from structax.backends import by_name
    from structax.backends.table import KernelTable

    def double(x):
        return 2 * x

    backend = by_name("numpy")
    native = backend.kernels
    routines = {**native, "double": double}
    data = np.array([3.0])
    np.testing.assert_array_equal(double(data), [6.0])
    with pytest.raises(ValueError, match="missing a descriptor"):
        k.Kernels(double)
    with pytest.raises(ValueError, match="capability metadata"):
        KernelTable(backend, routines, capabilities=native.capabilities)
    declaration = k.composite_kernel(
        kernel_id="tests.double", result=lambda x: (x.shape, x.dtype), flops=lambda x: x.shape[0]
    )(double)
    group = k.Kernels(declaration)
    bound = group.bind(backend)
    assert bound.supports("double")
    assert int(bound.describe("double", data)[1].flops) == 1
    np.testing.assert_array_equal(bound.table["double"](data), [6.0])
    with pytest.raises(ValueError, match="Duplicate"):
        k.Kernels.compose(group, group)
