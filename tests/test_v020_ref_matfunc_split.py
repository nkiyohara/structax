"""Preserve the matrix-function registry and enforce its package boundaries."""

import importlib
import inspect
import subprocess
import sys

import numpy as np
import pytest
from test_layers import _runtime_graph_and_private_imports, _strongly_connected_components

import structax as sx
from structax.functions import matrix_functions as mf
from structax.functions.matrix_functions import schur_parlett
from structax.operators import same
from structax.rules import default_rules
from structax.rules.derivatives import function_chain

# Captured from the monolithic module before the split: order is part of the registry.
EXPECTED_RULES = (
    ("shared_chebyshev", "Structax.SpectralExtra.chebyshev"),
    ("read_chebyshev", "Structax.SpectralExtra.chebyshev"),
    ("chebyshev_tangent", "Structax.SpectralExtra.chebyshev"),
    ("chebyshev_pullback", "Structax.SpectralExtra.chebyshev"),
    ("apply_taylor_exp", "Structax.SpectralExtra.exp_action"),
    ("augmented_phi_action", "Structax.SpectralExtra.phi_power"),
    ("scalar_function_of_eigen", "Structax.Functions.of_eigen"),
    ("matrix_function_eigen", "Structax.Functions.of_eigen"),
    ("normal_schur_eigen", "Structax.Functions.normal_schur"),
    ("matrix_function_schur", "Structax.Functions.schur_parlett"),
    ("matrix_function_pullback", "Structax.Derivatives.function"),
    ("matrix_function_tangent", "Structax.Derivatives.function"),
    ("matrix_function_trace_tangent", "Structax.Functions.frechet_block"),
    ("matrix_function_trace_pullback", "Structax.Functions.frechet_block"),
    ("matrix_function_diagonal_tangent", "Structax.Functions.frechet_block"),
    ("matrix_function_diagonal_pullback", "Structax.Functions.frechet_block"),
    ("matrix_function_quad_tangent", "Structax.Functions.frechet_block"),
    ("matrix_function_quad_pullback", "Structax.Functions.frechet_block"),
    ("lanczos_hermitian_domain", "Structax.Functions.lanczos_hermitian_domain"),
    ("lanczos_positive_domain", "Structax.Functions.lanczos_positive_domain"),
    ("lanczos_nonnegative_domain", "Structax.Functions.lanczos_nonnegative_domain"),
    ("lanczos_nonzero_domain", "Structax.Functions.lanczos_nonzero_domain"),
    ("trace_function_slq", "Structax.Functions.slq_trace"),
    ("apply_function_lanczos", "Structax.Functions.lanczos_action"),
)

EXPORT_MODULES = {
    "cos": "scalar",
    "cosh": "scalar",
    "sin": "scalar",
    "sinh": "scalar",
    "tanh": "scalar",
    "inv_sqrt": "scalar",
    "scalar_function": "scalar",
    "chebyshev_poly": "chebyshev",
    "chebyshev_polys": "chebyshev",
    "ChebyshevPolynomial": "chebyshev",
    "phi_action": "taylor",
    "PhiAction": "taylor",
    "TaylorExp": "taylor",
    "taylor_exp_action": "taylor",
    "LanczosFunction": "krylov",
    "matrix_function_pullback": "derivatives",
    "matrix_function_tangent": "derivatives",
}
SHARED_OPERATIONS = (
    "atomic_blocks",
    "cluster_labels",
    "function_result",
    "hermite",
    "parlett",
    "polynomial_action",
    "reorder",
    "spectrum",
)


def test_matrix_function_rules_preserved():
    assert isinstance(mf.rules, tuple)
    assert tuple((rule.name, rule.proof) for rule in mf.rules) == EXPECTED_RULES
    for rule in mf.rules:
        assert sum(candidate is rule for candidate in default_rules) == 1


@pytest.mark.parametrize("name,module", EXPORT_MODULES.items())
def test_public_exports_preserved(name, module):
    defining_module = importlib.import_module(f"structax.functions.matrix_functions.{module}")
    assert name in mf.__all__
    assert getattr(mf, name) is getattr(defining_module, name)
    if hasattr(sx, name):
        assert getattr(sx, name) is getattr(mf, name)


@pytest.mark.parametrize("name", SHARED_OPERATIONS)
def test_schur_operations_are_documented_typed_public_apis(name):
    operation = getattr(schur_parlett, name)
    assert getattr(mf, name) is operation
    assert operation.__module__ == schur_parlett.__name__
    assert inspect.getdoc(operation)
    signature = inspect.signature(operation)
    assert signature.return_annotation is not inspect.Signature.empty
    assert all(p.annotation is not inspect.Parameter.empty for p in signature.parameters.values())


def test_no_runtime_import_cycles_in_matrix_functions():
    modules, edges, _ = _runtime_graph_and_private_imports()
    package = "structax.functions.matrix_functions"
    members = {name for name in modules if name == package or name.startswith(package + ".")}
    assert len(members) > 1  # A monolith must not make this check vacuous.
    # Check the full graph, including cycles that leave and then re-enter the package.
    cycles = _strongly_connected_components(modules, edges)
    assert not [cycle for cycle in cycles if members.intersection(cycle)]


def test_no_matrix_function_cross_package_private_imports():
    _, _, private_imports = _runtime_graph_and_private_imports()
    assert not {
        (source, target, name)
        for source, target, name in private_imports
        if source.startswith("structax.functions.matrix_functions")
        or (
            source == "structax.rules.kronecker_exponential"
            and target.startswith("structax.functions.matrix_functions")
        )
    }


@pytest.mark.parametrize("module", ("scalar", "schur_parlett", "derivatives", "krylov", "taylor"))
def test_cold_submodule_import_preserves_registry(module):
    script = f"""
import importlib
first = importlib.import_module("structax.functions.matrix_functions.{module}")
from structax.functions import matrix_functions
from structax.rules import default_rules
assert len(matrix_functions.rules) == 24
assert all(rule in default_rules.rules for rule in matrix_functions.rules)
assert importlib.import_module(first.__name__) is first
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_function_chain_returns_base_and_inner_to_outer_functions():
    base = sx.dense(np.eye(2))
    expression = mf.cos(sx.exp(base))
    operand, functions = function_chain(expression)
    assert operand is base
    assert functions == (expression.operand.function, mf.cos)
    for function in functions:
        operand = function(operand)
    assert same(operand, expression)
    assert function_chain(base) == (base, ())
