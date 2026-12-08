"""Focused rule modules preserve forwarding contracts and expose planner choices."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax import kernels
from structax.ir import check, guard
from structax.operators import Diagonal
from structax.queries import Apply, Query
from structax.rules import Rules, default_rules, reduction
from structax.rules.closure_apply import (
    _column_choices,
    apply_leaf,
    apply_product,
    apply_product_column,
    quad_from_apply,
)
from structax.rules.closure_det import slogdet_leaf
from structax.rules.closure_parts import weighted_dense_parts
from structax.rules.forwarding import forward_query


@reduction(
    Query,
    batchable=True,
    where=lambda q: isinstance(q.operator, Diagonal) and q.operator.dtype.kind != "c",
    proof="Structax.Closure.through_a_form",
)
def forward_diagonal(query: Query):
    """Represent a real diagonal matrix by its equal complex diagonal form."""
    entries = query.operator.oriented(query.operator.values)
    return forward_query(query, sx.diag(kernels.astype(entries, dtype="complex128")))


@reduction(
    Apply,
    batchable=True,
    where=lambda a: a.dtype.kind == "c",
    proof="Structax.Closure.apply_leaf",
)
def checked_diagonal(a: Diagonal, vector):
    """Apply a diagonal and expose a distinct guard for each right-hand side."""
    status = check(kernels.all(vector >= 0, axis=0), per_column=True)
    return guard(a.matvec(vector), status)


FORWARD_RULES = Rules(
    (
        forward_diagonal,
        checked_diagonal,
        replace(slogdet_leaf, where=lambda a: a.dtype.kind == "c"),
        quad_from_apply,
    )
)


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("query_kind", [sx.apply, sx.quad])
@pytest.mark.parametrize("columns", [None, 0, 1, 3])
def test_forwarding_preserves_dtype_values_and_column_status(backend, columns, query_kind):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        convert = torch.as_tensor
    else:
        convert = jnp.asarray if backend == "jax" else np.asarray
    shape = (2,) if columns is None else (2, columns)
    rhs = np.ones(shape, dtype=np.float32)
    if columns is None:
        rhs[0] = -1
    elif columns:
        rhs[0, -1] = -1
    with sx.use_backend(backend):
        query = query_kind(sx.diag(convert(np.array([2, 3], dtype=np.float32))), convert(rhs))
        answer = sx.compute(query, rules=FORWARD_RULES)
    expected = np.diag([2, 3]) @ rhs
    if query_kind is sx.quad:
        expected = np.sum(rhs * expected, axis=0)
    assert np.asarray(answer.value).dtype == np.dtype("float32")
    expected = np.where(np.all(rhs >= 0, axis=0), expected, np.nan)
    np.testing.assert_allclose(answer.value, expected)
    expected_status = np.where(np.all(rhs >= 0, axis=0), sx.Status.OK, sx.Status.UNRESOLVED)
    np.testing.assert_array_equal(answer.status, expected_status)


def test_forwarding_restores_tuple_schema():
    query = sx.slogdet(sx.diag(np.array([2, -3], dtype=np.float32)))
    with sx.use_backend("numpy"):
        answer = sx.compute(query, rules=FORWARD_RULES)
    assert answer.ok
    assert all(value.dtype == np.dtype("float32") for value in answer.value)
    np.testing.assert_allclose(answer.value, np.linalg.slogdet(np.diag([2, -3])), rtol=1e-6)


def test_forwarding_is_differentiable_in_both_modes():
    rhs = jnp.array([[1, 2], [3, 4]], dtype=jnp.float32)

    def action(entries):
        query = sx.apply(sx.diag(entries), rhs)
        return sx.compute(
            query,
            rules=default_rules.without(apply_leaf.name).extend(forward_diagonal, checked_diagonal),
        ).value

    entries = jnp.array([2, 3], dtype=jnp.float32)
    direction = jnp.array([0.5, -0.25], dtype=jnp.float32)
    actual, tangent = jax.jvp(action, (entries,), (direction,))
    np.testing.assert_allclose(actual, entries[:, None] * rhs)
    np.testing.assert_allclose(tangent, direction[:, None] * rhs)
    np.testing.assert_allclose(jax.grad(lambda x: jnp.sum(action(x)))(entries), rhs.sum(axis=1))


def column_only_rules():
    # Keep ordinary product application available for the inverse's factorization.
    ordinary = replace(apply_product, where=lambda a: not any(_column_choices(a)))
    return default_rules.without(apply_product.name).extend(ordinary)


@pytest.mark.parametrize("columns,selected", [(1, apply_product), (4, apply_product_column)])
def test_product_candidates_compete_by_cost(columns, selected):
    coefficient = sx.diag(np.arange(2.0, 10.0)) + sx.dense(np.eye(8) * 0.1)
    column = sx.dense(np.arange(1.0, 9.0)[:, None])
    query = sx.apply(sx.inv(coefficient) @ column, np.ones((1, columns)))
    with sx.use_backend("numpy"):
        plan = sx.plan(query)
        root, _ = plan.graph.roots[0]
        candidates = plan.graph.candidates[root]
        assert {c.rule for c in candidates} >= {apply_product, apply_product_column}
        assert plan.choice[root].rule is selected
        alternatives = [
            sx.plan(query, rules=default_rules.without(apply_product_column.name)),
            sx.plan(query, rules=column_only_rules()),
        ]
        for alternative in (plan, *alternatives):
            answer = alternative(query)
            assert answer.ok
            expected = np.linalg.solve(np.diag(np.arange(2.0, 10.0) + 0.1), column.matrix)
            np.testing.assert_allclose(answer.value, expected @ query.vector)
    costs = [p.cost().factor + sum(p.cost().queries.values(), kernels.Work()) for p in alternatives]
    assert costs[0] != costs[1]
    # Reversing registration order leaves both the alternatives and the winner intact.
    reversed_plan = sx.plan(query, rules=Rules(tuple(reversed(tuple(default_rules)))))
    reversed_root, _ = reversed_plan.graph.roots[0]
    assert reversed_plan.choice[reversed_root].rule is selected


def test_column_candidate_handles_surrounding_factors_weights_and_complex_orientation():
    diagonal = np.arange(2.0, 6.0)
    coefficient = sx.diag(diagonal) + sx.dense(np.eye(4) * 0.25)
    column = sx.dense(np.array([[1 + 2j, 2 - 1j, 3, 4j]])).H
    row = sx.dense(np.array([[2.0, -1.0]]))
    operator = sx.diag(np.arange(1.0, 5.0)) @ sx.inv(coefficient) @ (0.5 * column) @ row
    rhs = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, -1.0]])
    query = sx.apply(operator, rhs)
    with sx.use_backend("numpy"):
        plan = sx.plan(query, rules=column_only_rules())
        result = plan(query)
    assert apply_product_column in plan.rules_used
    expected = (
        np.diag(np.arange(1.0, 5.0))
        @ np.linalg.solve(np.diag(diagonal + 0.25), 0.5 * np.conj(column.matrix.T))
        @ row.matrix
        @ rhs
    )
    np.testing.assert_allclose(result.value, expected)
    assert result.ok


def test_weighted_dense_reader_is_shared_and_structural():
    original = sx.dense(np.arange(6.0).reshape(2, 3)).H
    stored, weight = weighted_dense_parts(2 * original)
    assert stored is original
    assert weight == 2
    assert weighted_dense_parts(sx.identity(2)) is None
    assert weighted_dense_parts(original + original) == (original, 2)
    other = sx.dense(np.ones((2, 3))).H
    assert weighted_dense_parts(original + other) is None


def test_compatibility_exports_and_registration():
    from structax.rules import closure, lowrank, norms, selection
    from structax.rules.closure_parts import determinant_of_part
    from structax.rules.forwarding import as_original

    assert closure.as_original is as_original
    assert closure.determinant_of_part is determinant_of_part
    assert closure.apply_product is apply_product
    assert all(rule in default_rules for rule in selection.rules + lowrank.rules + norms.rules)
    names = [rule.name for rule in default_rules]
    assert len(names) == len(set(names))
    assert names.count(apply_product_column.name) == 1


@pytest.mark.parametrize(
    "first",
    ["structax.structures.hierarchical", "structax.rules.closure", "structax.rules.norms"],
)
def test_fresh_imports_resolve_compatibility_facades(first):
    code = f"""
import importlib
importlib.import_module({first!r})
from structax.rules import default_rules, closure
from structax.rules.closure_apply import apply_product
assert closure.apply_product is apply_product
assert closure.original_action.name == "original_action"
assert closure.diagonal_block_parts.__module__ == "structax.rules.closure_diag"
assert all(rule.proof for rule in default_rules)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=os.environ, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_split_modules_add_no_runtime_cycles():
    from test_layers import (
        _runtime_graph_and_private_imports,
        _strongly_connected_components,
        test_no_new_cross_package_private_imports,
        test_no_new_intra_layer_import_cycles,
    )

    test_no_new_intra_layer_import_cycles()
    test_no_new_cross_package_private_imports()
    modules, edges, _ = _runtime_graph_and_private_imports()
    new_modules = {
        f"structax.rules.{name}"
        for name in (
            "closure_apply",
            "closure_det",
            "closure_diag",
            "closure_forms",
            "closure_sample",
            "closure_updates",
            "closure_parts",
            "forwarding",
            "selection",
            "lowrank",
            "norms",
        )
    }
    assert not any(
        new_modules.intersection(component)
        for component in _strongly_connected_components(modules, edges)
    )


def test_all_rule_proofs_resolve_without_new_theorems():
    from test_lean import MATHLIB_PROOFS

    from structax.interop.lean import theorems

    declared = theorems(Path(__file__).resolve().parents[1] / "lean")
    assert all(rule.proof in declared | MATHLIB_PROOFS for rule in default_rules)
    assert apply_product_column.proof == apply_product.proof
