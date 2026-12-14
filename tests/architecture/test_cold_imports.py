"""Import boundaries and nominal identity across clean interpreters."""

import subprocess
import sys

import pytest


def test_foundation_is_cold():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import structax
assert not any(name.startswith("structax.") for name in sys.modules)
from structax import errors, fields, result, limits
assert not {"jax", "torch", "scipy", "structax.backends", "structax.operators"} & sys.modules.keys()
assert result.Result(2., result.Status.OK, result.Diagnostics()).unwrap() == 2.
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("first", ["operators", "structures", "families.displacement.operators"])
def test_provider_identity_and_repeatable_registration(first):
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import sys, importlib
import structax as s
importlib.import_module("structax.{first}")
assert "structax.api.defaults" not in sys.modules
assert not any(name.startswith("structax.structures.") for name in sys.modules)
assert "structax.families.sparse" not in sys.modules
from structax import structures, operators
from structax.families.displacement.operators import CauchyLike
from structax.backends import register_kinds
from concurrent.futures import ThreadPoolExecutor
import jax
import numpy as np
op = operators.diag(np.ones(2))
assert jax.tree.leaves(op)[0] is op.values
with ThreadPoolExecutor(4) as pool:
    list(pool.map(register_kinds, [operators.Operator] * 8))
assert s.Operator is operators.Operator
assert s.diag is operators.diag
assert structures.cauchy_like is importlib.import_module(CauchyLike.__module__).cauchy_like
assert jax.tree.leaves(op)[0] is op.values
""",
        ],
        check=True,
    )


def test_sparse_provider_owns_its_types_in_a_clean_process():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from structax.families.sparse import direct
from structax.families import sparse
assert direct.analysis.StaticSparse is direct.StaticSparse is sparse.StaticSparse
assert direct.factor.Inertia is direct.Inertia
assert direct.selected_inverse.SelectedInverseEntries is direct.SelectedInverseEntries
assert direct.updates.SparseCholeskyUpdate is direct.SparseCholeskyUpdate
assert "structax.structures" not in sys.modules
assert "structax.api.defaults" not in sys.modules
""",
        ],
        check=True,
    )


_LIGHT_IMPORT = """
import sys
from importlib import import_module
from types import SimpleNamespace
import structax as stx

def check(name, owner):
    obj = getattr(stx, name)
    assert vars(stx)[name] is obj is getattr(stx, name), name
    assert obj is getattr(import_module("structax." + owner), name), name
    forbidden = (
        "jax", "jaxlib", "torch", "scipy", "structax.facade", "structax.api",
        "structax.families", "structax.functions", "structax.generic",
        "structax.integrations", "structax.preconditioning", "structax.structures",
    )
    loaded = {m for m in sys.modules if m in forbidden or m.startswith(
        tuple(prefix + "." for prefix in forbidden)
    )}
    assert not loaded, loaded
"""


@pytest.mark.parametrize(
    "owner, names",
    [
        ("limits", "Limits"),
        ("result", "Result Status Diagnostics values"),
        ("errors", "PlanningError StructaxError NumericalError SearchBudgetExceeded Unsupported"),
        ("properties", "Property positive_definite hermitian assume"),
        ("operators", "Operator dense diag identity"),
        ("methods", "Method CG"),
        ("queries", "Query solve"),
        ("algebra", "Axis TensorNetwork"),
        ("rules.library", "Library Provider"),
    ],
)
def test_lightweight_exports_load_only_their_dependencies(owner, names):
    source = (
        _LIGHT_IMPORT
        + f"""
for name in {names.split()!r}:
    check(name, {owner!r})
if {owner!r} in ("limits", "result", "errors", "properties"):
    heavy = {{"structax.backends", "structax.operators", "structax.planner"}}
    assert heavy.isdisjoint(sys.modules)
"""
    )
    subprocess.run([sys.executable, "-c", source], check=True)


@pytest.mark.parametrize(
    "mutation, failure",
    [
        ("del stx._EXPORTS['Limits']", "AttributeError: module 'structax'"),
        (
            "stx._EXPORTS['Limits'] = stx._EXPORTS['Status']",
            "AttributeError: module 'structax.result'",
        ),
        ("stx._EXPORTS['Limits'] = lambda: stx", "RecursionError:"),
        (
            "stx._EXPORTS['Limits'] = lambda: SimpleNamespace(Limits=stx.Status)",
            "AssertionError: Limits",
        ),
        ("import structax.families", "AssertionError: {'structax.families'}"),
    ],
    ids=["missing", "wrong-module", "cycle", "wrong-type", "unrelated-provider"],
)
def test_lightweight_export_controls(mutation, failure):
    source = _LIGHT_IMPORT + mutation + "\ncheck('Limits', 'limits')"
    run = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
    assert run.returncode != 0 and failure in run.stderr, run.stderr


def test_concurrent_first_access_preserves_identity():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import sys
import structax as stx

names = ("Limits", "Result", "Status", "PlanningError", "Operator", "diag",
         "positive_definite", "solve", "CG", "diag", "Result", "Provider")
start = Barrier(len(names))

def resolve(name):
    start.wait()
    return getattr(stx, name)

with ThreadPoolExecutor(len(names)) as pool:
    objects = list(pool.map(resolve, names))

assert "structax.facade" not in sys.modules
assert "structax.families" not in sys.modules
for name, obj in zip(names, objects, strict=True):
    assert obj is vars(stx)[name] is getattr(sys.modules[obj.__module__], name), name
""",
        ],
        check=True,
        timeout=120,
    )


def test_jax_registers_hand_built_results_and_operators_after_cold_lookup():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from structax import Diagnostics, Result, Status, diag
assert "jax" not in sys.modules
import jax
import jax.numpy as jnp

x = jnp.arange(3.)
answer = Result(x, Status.OK, Diagnostics())
assert jax.tree.leaves(answer)[0] is x
assert jax.tree.leaves(diag(x))[0] is x
assert jax.jit(lambda result: result.value)(answer).shape == x.shape
assert "structax.api.defaults" not in sys.modules
""",
        ],
        check=True,
    )


def test_method_descriptions_resolve_uncached_public_constructors():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import structax as stx
from structax.methods import CG, Method

assert "CG" not in vars(stx)
assert CG().describe() == "stx.CG()"
assert stx.CG is CG

class GMRES(Method):
    pass

assert GMRES().describe() == "GMRES()"
""",
        ],
        check=True,
    )
