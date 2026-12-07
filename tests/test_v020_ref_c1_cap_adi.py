"""Declarative capabilities and initialization keep rules independent of structures."""

import ast
import importlib
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

import structax as sx
from structax import kernels
from structax.backends import canonical_dtype, register_kinds, use_backend
from structax.ir import check, guard
from structax.operators import Array, Inverse, Leaf
from structax.preconditioning import solve_adi
from structax.queries import Apply
from structax.rules import default_rules, reduction, shapes

ROOT = Path(__file__).resolve().parents[1] / "src" / "structax"


@dataclass(frozen=True, repr=False, eq=False)
class CustomDiagonal(Leaf):
    """An extension supplies its structure and solve without a core type list."""

    values: Array
    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return self.values.shape[0], self.values.shape[0]

    @property
    def dtype(self):
        return canonical_dtype(self.values)

    def matvec(self, vector):
        values = self.oriented(self.values)
        return (values if vector.ndim == 1 else values[:, None]) * vector


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, CustomDiagonal),
    proof="Structax.Closure.inv_diagonal",
)
def solve_custom_diagonal(a: Inverse, vector: Array) -> Array:
    values = a.operand.oriented(a.operand.values)
    divisor = values if len(vector.shape) == 1 else values[:, None]
    valid = check(kernels.all(kernels.isfinite(values) & kernels.ne(values, 0)))
    return guard(vector / divisor, valid)


def test_custom_leaf_capability_supports_composite_solve():
    register_kinds()
    with use_backend("numpy"):
        custom = CustomDiagonal(np.array([2.0, 3.0, 4.0]))
        assert shapes.solvable.parts(custom) == (custom,)
        coefficient = sx.diag(np.array([3.0, 2.0, 5.0])) @ custom
        assert shapes.solvable.parts(coefficient) == (coefficient,)
        rhs = np.arange(1.0, 4.0)
        query = sx.solve(coefficient, rhs)
        plan = sx.plan(
            query,
            rules=default_rules.extend(solve_custom_diagonal),
            limits=sx.Limits(form=0),
        )
        assert solve_custom_diagonal in plan.rules_used
        result = plan(query)
        assert result.status == sx.Status.OK
        np.testing.assert_allclose(result.value, rhs / np.array([6.0, 6.0, 20.0]))


@pytest.mark.parametrize(
    ("factory", "solvable", "triangular"),
    [
        (lambda: sx.triangular(np.eye(3)), True, True),
        (lambda: sx.orthonormal(np.eye(3)), True, False),
        (lambda: sx.orthonormal(np.eye(3)[:, :2]), False, False),
        (lambda: sx.banded((np.ones(3), np.ones(2)), (0, 1)), True, True),
        (
            lambda: sx.banded((np.ones(2), np.ones(3), np.ones(2)), (-1, 0, 1)),
            False,
            False,
        ),
        (lambda: sx.dense(np.eye(3)), False, False),
    ],
)
def test_capabilities_respect_static_structure(factory, solvable, triangular):
    with use_backend("numpy"):
        operator = factory()
        assert operator.is_directly_solvable() is solvable
        assert operator.is_scalar_triangular() is triangular
        assert (shapes.solvable.parts(operator) is not None) is solvable


def runtime_imports(node):
    if isinstance(node, ast.If) and (
        isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
        or isinstance(node.test, ast.Attribute)
        and node.test.attr == "TYPE_CHECKING"
    ):
        for child in node.orelse:
            yield from runtime_imports(child)
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from runtime_imports(child)


@pytest.mark.parametrize("module", ["shapes", "structured", "__init__"])
def test_rules_have_no_runtime_structure_imports(module):
    forbidden = {
        "block_banded",
        "displacement",
        "hierarchical",
        "lti_ssm",
        "semiseparable",
        "sparse_direct",
        "preconditioning",
        "matrix_functions",
        "spectral_decompositions",
        "tensor_train",
        "tiled",
    }
    tree = ast.parse((ROOT / "rules" / f"{module}.py").read_text())
    for node in runtime_imports(tree):
        if module == "__init__":
            assert isinstance(node, ast.ImportFrom) and node.level == 1
        names = [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
        assert not forbidden.intersection(part for name in names for part in name.split("."))


@pytest.mark.parametrize("first", ["structax.rules", "structax.api", "structax.preconditioning"])
def test_default_rules_import_in_fresh_process(first):
    script = f"""
import importlib
importlib.import_module({first!r})
from structax.rules import default_rules, core_rules
import structax as sx
from structax.api import default_rules as api_rules
assert default_rules is sx.rules.default_rules is api_rules
from structax import ir
for name in ("ask", "check", "guard", "measure", "norm_witness", "verify"):
    assert getattr(sx.rules, name) is getattr(ir, name)
assert set(core_rules.rules) < set(default_rules.rules)
assert len(default_rules.rules) == len(set(default_rules.rules))
assert "solve_adi" in {{rule.name for rule in default_rules.rules}}
"""
    process = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert process.returncode == 0, process.stderr


@pytest.mark.parametrize("name, kind", [("numpy", "NumPy"), ("jax", "JAX"), ("torch", "Torch")])
def test_adi_is_registered_on_each_backend_instance(name, kind):
    pytest.importorskip("torch" if name == "torch" else "jax" if name == "jax" else "scipy")
    backend = getattr(importlib.import_module(f"structax.backends.{name}"), kind)()
    assert {"_adi_scan", "_adi_shift_array"} <= backend.kernels.keys()
    assert solve_adi.where is None


def test_all_default_rule_predicates_are_pure():
    from test_v020_ref_kernels_scans import test_where_predicates_never_mutate_backend_tables

    test_where_predicates_never_mutate_backend_tables()


@pytest.mark.parametrize("kind", ["triangle", "banded", "sparse"])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint"])
def test_inverse_diagonal_keeps_relative_pivot_guards(kind, orientation):
    with use_backend("numpy"):
        matrix = np.array([[1.0, 0.0], [1e20, 1.0]])
        if kind == "triangle":
            operator = sx.triangular(matrix)
        elif kind == "banded":
            operator = sx.banded((np.array([1e20]), np.ones(2)), (-1, 0))
        else:
            from structax.structures.sparse_direct.analysis import SparseTriangular

            operator = SparseTriangular(np.array([1.0, 1e20, 1.0]), (0, 1, 1), (0, 0, 1), (2, 2))
        if orientation == "transpose":
            operator = operator.T
        elif orientation == "adjoint":
            operator = operator.H
        result = sx.compute(sx.diagonal(sx.inv(operator)), check=False)
        assert result.status == sx.Status.UNRESOLVED
