"""Phase 1, slice 2c: forward mode on JAX, composed with reverse mode, jit and vmap.

Each tangent is compared with `jax.jvp` of the same quantity computed densely with
`jnp.linalg`, which differentiates through the factorization; Structax must agree
without doing so.
"""

import os
import subprocess
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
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

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(6)

m, n = 4, 3


def spd(size):
    x = rng.standard_normal((size, size))
    return jnp.asarray(x @ x.T + size * np.eye(size))


def direction(x):
    return jnp.asarray(rng.standard_normal(np.shape(x)))


a, b, c, d = spd(m), spd(n), spd(m), spd(n)

y = jnp.asarray(rng.standard_normal(m * n))


def jvp(f, *primals):
    tangents = tuple(direction(p) for p in primals)
    return jax.jvp(f, primals, tangents)[1], tangents


def dense_jvp(f, primals, tangents):
    return jax.jvp(f, primals, tangents)[1]


def kron_sum(a, b, c, d):
    A, B = stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
    C, D = stx.dense(c, stx.positive_semidefinite), stx.dense(d, stx.positive_semidefinite)
    return stx.kron(A, B) + stx.kron(C, D)


def kron_dense(a, b, c, d):
    return jnp.kron(a, b) + jnp.kron(c, d)


def test_tangent_of_a_dense_solve():
    def solve(k, v):
        return stx.compute(stx.solve(stx.dense(k, stx.positive_definite), v)).value

    k, v = spd(5), direction(jnp.zeros(5))
    tangent, tangents = jvp(solve, k, v)
    assert np.allclose(tangent, dense_jvp(jnp.linalg.solve, (k, v), tangents))


@pytest.mark.parametrize("quantity", ["solve", "logdet", "quad", "trace", "diagonal"])
def test_tangents_of_a_kronecker_sum(quantity):
    queries = {
        "solve": lambda K: stx.solve(K, y),
        "logdet": stx.logdet,
        "quad": lambda K: stx.quad(stx.inv(K), y),
        "trace": lambda K: stx.trace(stx.inv(K)),
        "diagonal": lambda K: stx.diagonal(stx.inv(K)),
    }
    dense = {
        "solve": lambda k: jnp.linalg.solve(k, y),
        "logdet": lambda k: jnp.linalg.slogdet(k)[1],
        "quad": lambda k: y @ jnp.linalg.solve(k, y),
        "trace": lambda k: jnp.trace(jnp.linalg.inv(k)),
        "diagonal": lambda k: jnp.diag(jnp.linalg.inv(k)),
    }

    def structured(*arrays):
        return stx.compute(queries[quantity](kron_sum(*arrays))).value

    tangent, tangents = jvp(structured, a, b, c, d)
    expected = dense_jvp(lambda *x: dense[quantity](kron_dense(*x)), (a, b, c, d), tangents)
    assert np.allclose(tangent, expected)


def test_tangent_of_conjugate_gradients_reruns_the_iteration():
    def solve(k):
        A = stx.linear(lambda x, m: m @ x, k.shape, k.dtype, stx.positive_definite, inputs=(k,))
        return stx.compute(stx.solve(A, y[:5], method=stx.CG(rtol=1e-12))).value

    k = spd(5)
    tangent, tangents = jvp(solve, k)
    expected = dense_jvp(lambda k: jnp.linalg.solve(k, y[:5]), (k,), tangents)
    assert np.allclose(tangent, expected, atol=1e-8)


def test_forward_mode_composes_with_jit_and_vmap():
    def logdet(*arrays):
        return stx.compute(stx.logdet(kron_sum(*arrays))).value

    def dense(*arrays):
        return jnp.linalg.slogdet(kron_dense(*arrays))[1]

    tangents = tuple(direction(x) for x in (a, b, c, d))
    batch = tuple(jnp.stack([x, 2 * x]) for x in (a, b, c, d))

    def along(f):
        return lambda *x: jax.jvp(f, x, tangents)[1]

    assert np.allclose(jax.jit(along(logdet))(a, b, c, d), along(dense)(a, b, c, d))
    assert np.allclose(jax.vmap(along(logdet))(*batch), jax.vmap(along(dense))(*batch))


def test_reverse_mode_is_unchanged_under_vmap():
    def logdet(*arrays):
        return stx.compute(stx.logdet(kron_sum(*arrays))).value

    def dense(*arrays):
        return jnp.linalg.slogdet(kron_dense(*arrays))[1]

    batch = tuple(jnp.stack([x, 2 * x]) for x in (a, b, c, d))
    structured = jax.vmap(jax.grad(logdet, argnums=(0, 1)))(*batch)
    expected = jax.vmap(jax.grad(dense, argnums=(0, 1)))(*batch)
    assert all(np.allclose(s, e) for s, e in zip(structured, expected, strict=True))


def test_tangents_of_spectra_least_squares_and_functions():
    k, tall = spd(5), direction(jnp.zeros((7, 5)))
    v = direction(jnp.zeros(7))

    def eigenvalues(k):
        return stx.compute(stx.eigvals(stx.dense(k, stx.hermitian))).value

    def singular_values(t):
        return stx.compute(stx.svdvals(stx.dense(t))).value

    def least_squares(t):
        return stx.compute(stx.lstsq(stx.dense(t), v)).value

    def square_root(k):
        return stx.compute(stx.apply(stx.sqrt(stx.dense(k, stx.positive_definite)), v[:5])).value

    def dense_root(k):
        values, vectors = jnp.linalg.eigh(k)
        return vectors @ (jnp.sqrt(values) * (vectors.T @ v[:5]))

    cases = [
        (eigenvalues, jnp.linalg.eigvalsh, k),
        (singular_values, lambda t: jnp.linalg.svd(t, compute_uv=False), tall),
        (least_squares, lambda t: jnp.linalg.lstsq(t, v)[0], tall),
        (square_root, dense_root, k),
    ]
    for structured, dense, x in cases:
        dx = direction(x)
        if x is k:  # jnp.linalg.eigh symmetrizes its tangent, so compare along a symmetric one
            dx = (dx + dx.T) / 2
        tangent = jax.jvp(structured, (x,), (dx,))[1]
        assert np.allclose(np.sort(tangent), np.sort(dense_jvp(dense, (x,), (dx,))))


def test_tangent_of_a_sample():
    """A sample from diag(d) is sqrt(d) ⊙ z, whose tangent along dd is z ⊙ dd / (2 sqrt d)."""
    values = jnp.asarray(rng.uniform(1, 2, 5))
    key = jax.random.key(0)

    def sample(values):
        return stx.compute(stx.sample(stx.diag(values, stx.positive_definite), key)).value

    tangent, (dd,) = jvp(sample, values)
    assert np.allclose(tangent, sample(values) * dd / (2 * values))


def test_tangent_of_an_estimate_is_the_estimate_of_the_tangent():
    key = jax.random.key(1)

    def estimate(k):
        return stx.compute(stx.trace(stx.dense(k), method=stx.Hutchinson(20), key=key)).value

    k = spd(6)
    tangent, (dk,) = jvp(estimate, k)
    assert np.isclose(tangent, estimate(dk))


def test_a_query_without_a_tangent_rule_still_has_a_gradient():
    rules = stx.rules.default_rules.without("logdet_tangent")

    def logdet(k):
        return stx.compute(stx.logdet(stx.dense(k, stx.positive_definite)), rules=rules).value

    k = spd(4)
    assert np.allclose(jax.grad(logdet)(k), jnp.linalg.inv(k))
    with pytest.raises(stx.Unsupported, match="tangent"):
        jax.jvp(logdet, (k,), (direction(k),))


def test_forward_mode_refuses_a_factorization_of_a_varied_input():
    """Without the held-basis tangent rule, varied QR remains forbidden."""
    key = jax.random.key(2)

    rules = stx.rules.default_rules.without("sketch_trace_tangent")

    def estimate(k):
        query = stx.trace(stx.dense(k), method=stx.HutchPP(9), key=key)
        return stx.compute(query, rules=rules).value

    k = spd(6)
    with pytest.raises(stx.Unsupported, match="qr"):
        jax.jvp(estimate, (k,), (direction(k),))


def test_joint_exact_and_floating_results_differentiate_only_the_floating_value():
    def values(x):
        a = stx.identity(2)
        floating, exact = stx.compute((a @ x, a @ x.astype(jnp.int32)))
        return floating.value, exact.value

    x, direction = jnp.array([1.5, -2.5]), jnp.array([-0.5, 3.0])
    (_, exact), (dx, di) = jax.jvp(values, (x,), (direction,))
    np.testing.assert_array_equal(exact, [1, -2])
    np.testing.assert_array_equal(dx, direction)
    assert di.dtype == jax.dtypes.float0
    np.testing.assert_array_equal(jax.grad(lambda x: values(x)[0].sum())(x), [1.0, 1.0])


@reduction(
    Query,
    batchable=True,
    where=lambda q: isinstance(q.operator, Diagonal) and q.operator.dtype.kind != "c",
    proof="Structax.Closure.through_a_form",
)
def forward_diagonal(query: Query):
    """Represent a real diagonal matrix by its equal complex diagonal form."""
    entries = query.operator.oriented(query.operator.values)
    return forward_query(query, stx.diag(kernels.astype(entries, dtype="complex128")))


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


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("query_kind", [stx.apply, stx.quad])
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
    with stx.use_backend(backend):
        query = query_kind(stx.diag(convert(np.array([2, 3], dtype=np.float32))), convert(rhs))
        answer = stx.compute(query, rules=FORWARD_RULES)
    expected = np.diag([2, 3]) @ rhs
    if query_kind is stx.quad:
        expected = np.sum(rhs * expected, axis=0)
    assert np.asarray(answer.value).dtype == np.dtype("float32")
    expected = np.where(np.all(rhs >= 0, axis=0), expected, np.nan)
    np.testing.assert_allclose(answer.value, expected)
    expected_status = np.where(np.all(rhs >= 0, axis=0), stx.Status.OK, stx.Status.UNRESOLVED)
    np.testing.assert_array_equal(answer.status, expected_status)


@pytest.mark.usefixtures("precision")
def test_forwarding_restores_tuple_schema():
    query = stx.slogdet(stx.diag(np.array([2, -3], dtype=np.float32)))
    with stx.use_backend("numpy"):
        answer = stx.compute(query, rules=FORWARD_RULES)
    assert answer.ok
    assert all(value.dtype == np.dtype("float32") for value in answer.value)
    np.testing.assert_allclose(answer.value, np.linalg.slogdet(np.diag([2, -3])), rtol=1e-6)


@pytest.mark.usefixtures("precision")
def test_forwarding_is_differentiable_in_both_modes():
    rhs = jnp.array([[1, 2], [3, 4]], dtype=jnp.float32)

    def action(entries):
        query = stx.apply(stx.diag(entries), rhs)
        return stx.compute(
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


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("columns,selected", [(1, apply_product), (4, apply_product_column)])
def test_product_candidates_compete_by_cost(columns, selected):
    coefficient = stx.diag(np.arange(2.0, 10.0)) + stx.dense(np.eye(8) * 0.1)
    column = stx.dense(np.arange(1.0, 9.0)[:, None])
    query = stx.apply(stx.inv(coefficient) @ column, np.ones((1, columns)))
    with stx.use_backend("numpy"):
        plan = stx.plan(query)
        root, _ = plan.graph.roots[0]
        candidates = plan.graph.candidates[root]
        assert {c.rule for c in candidates} >= {apply_product, apply_product_column}
        assert plan.choice[root].rule is selected
        alternatives = [
            stx.plan(query, rules=default_rules.without(apply_product_column.name)),
            stx.plan(query, rules=column_only_rules()),
        ]
        for alternative in (plan, *alternatives):
            answer = alternative(query)
            assert answer.ok
            expected = np.linalg.solve(np.diag(np.arange(2.0, 10.0) + 0.1), column.matrix)
            np.testing.assert_allclose(answer.value, expected @ query.vector)
    costs = [p.cost().factor + sum(p.cost().queries.values(), kernels.Work()) for p in alternatives]
    assert costs[0] != costs[1]
    # Reversing registration order leaves both the alternatives and the winner intact.
    reversed_plan = stx.plan(query, rules=Rules(tuple(reversed(tuple(default_rules)))))
    reversed_root, _ = reversed_plan.graph.roots[0]
    assert reversed_plan.choice[reversed_root].rule is selected


@pytest.mark.usefixtures("precision")
def test_column_candidate_handles_surrounding_factors_weights_and_complex_orientation():
    diagonal = np.arange(2.0, 6.0)
    coefficient = stx.diag(diagonal) + stx.dense(np.eye(4) * 0.25)
    column = stx.dense(np.array([[1 + 2j, 2 - 1j, 3, 4j]])).H
    row = stx.dense(np.array([[2.0, -1.0]]))
    operator = stx.diag(np.arange(1.0, 5.0)) @ stx.inv(coefficient) @ (0.5 * column) @ row
    rhs = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, -1.0]])
    query = stx.apply(operator, rhs)
    with stx.use_backend("numpy"):
        plan = stx.plan(query, rules=column_only_rules())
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


@pytest.mark.usefixtures("precision")
def test_weighted_dense_reader_is_shared_and_structural():
    original = stx.dense(np.arange(6.0).reshape(2, 3)).H
    stored, weight = weighted_dense_parts(2 * original)
    assert stored is original
    assert weight == 2
    assert weighted_dense_parts(stx.identity(2)) is None
    assert weighted_dense_parts(original + original) == (original, 2)
    other = stx.dense(np.ones((2, 3))).H
    assert weighted_dense_parts(original + other) is None


@pytest.mark.usefixtures("precision")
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


@pytest.mark.usefixtures("precision")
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
