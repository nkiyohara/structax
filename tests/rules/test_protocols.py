"""Canonical sums and shared entry/inertia queries across array backends."""

import os
import subprocess
import sys
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import kernels
from structax.api import default_rules
from structax.backends import canonical_dtype, register_kinds, use_backend
from structax.generic import protocols
from structax.ir import guard, require
from structax.operators import Array, Inverse, Leaf, Sum, Zero, same
from structax.operators.capabilities import (
    is_directly_solvable,
    is_scalar_triangular,
    stored_frobenius_parts,
)
from structax.queries import Apply
from structax.rules import forms, reduction

RULES = stx.api.default_rules


def test_sum_coalesces_nonadjacent_terms_and_cancellation(backend):
    a = stx.dense(backend.array(np.eye(3)))
    b = stx.diag(backend.array(np.arange(3.0)))
    assert same(a + a, 2 * a)
    assert same(2 * a + 3 * a, 5 * a)
    assert same(a + b + a, 2 * a + b)
    assert same(a + (b + a), (a + b) + a)
    cancelled = a - a
    assert isinstance(cancelled, Zero)
    assert cancelled.shape == a.shape and cancelled.dtype == a.dtype
    assert same(2 * a - a, a)
    assert same((a @ b) + (a @ b), 2 * (a @ b))
    wide = stx.dense(backend.array(np.eye(3, dtype=np.complex128)))
    mixed = wide - wide + a
    assert mixed.dtype == wide.dtype
    np.testing.assert_allclose(
        stx.compute(
            stx.apply(mixed, backend.array(np.ones(3))), limits=stx.Limits(max_dense_entries=0)
        ),
        1,
    )


def test_sum_dynamic_weights_jax():
    a = stx.dense(jnp.arange(9.0).reshape(3, 3))
    x = jnp.arange(3.0)

    def value(w):
        op = w[0] * a + w[1] * a
        assert isinstance(op, Sum) and len(op.terms) == 1
        return stx.compute(stx.apply(op, x)).sum()

    weights = jnp.array([2.0, 3.0])
    expected = (a.matrix @ x).sum()
    np.testing.assert_allclose(jax.jit(value)(weights), 5 * expected)
    np.testing.assert_allclose(jax.jit(jax.grad(value))(weights), [expected, expected])
    np.testing.assert_allclose(
        jax.jit(jax.vmap(value))(jnp.stack([weights, -weights])), [5 * expected, -5 * expected]
    )


@pytest.mark.torch
def test_sum_dynamic_weights_torch():
    torch = pytest.importorskip("torch")
    a = stx.dense(torch.arange(9.0, dtype=torch.float64).reshape(3, 3))
    weights = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    op = weights[0] * a + weights[1] * a
    assert len(op.terms) == 1
    value = stx.compute(stx.apply(op, torch.ones(3, dtype=torch.float64))).sum()
    value.backward()
    torch.testing.assert_close(weights.grad, torch.full_like(weights, a.matrix.sum()))


def test_positive_sum_weights_keep_promises(backend):
    a = stx.diag(backend.array(np.array([1.0, 2.0])), stx.positive_definite)
    combined = (
        stx.positive_scalar(backend.array(2.0)) * a + stx.positive_scalar(backend.array(3.0)) * a
    )
    assert len(combined.terms) == 1
    assert isinstance(combined.weights[0], stx.operators.PositiveScalar)
    np.testing.assert_allclose(
        stx.compute(stx.diagonal(combined), limits=stx.Limits(max_dense_entries=0)), [5.0, 10.0]
    )
    regular = stx.positive_scalar(backend.array(2.0)) * a - a
    assert not isinstance(regular.weights[0], stx.operators.PositiveScalar)
    np.testing.assert_allclose(
        stx.compute(stx.diagonal(regular), limits=stx.Limits(max_dense_entries=0)), [1.0, 2.0]
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "kind",
    [
        "dense",
        "diagonal",
        "identity",
        "zero",
        "triangular",
        "permutation",
        "selection",
        "banded",
        "toeplitz",
        "circulant",
        "sum",
        "product",
        "kron",
        "blocks",
        "stack",
        "multiply",
        "linear",
    ],
)
@pytest.mark.parametrize("orientation", ["plain", "adjoint"])
def test_entries_match_independent_dense(backend, kind, orientation):
    matrix = np.arange(1.0, 10.0).reshape(3, 3) + 1j * np.eye(3)
    a = stx.dense(backend.array(matrix))
    diagonal = np.array([2.0, -3.0, 0.0])
    if kind == "diagonal":
        a, matrix = stx.diag(backend.array(diagonal)), np.diag(diagonal)
    elif kind == "identity":
        a, matrix = stx.identity(3), np.eye(3)
    elif kind == "zero":
        a, matrix = Zero((3, 3)), np.zeros((3, 3))
    elif kind == "triangular":
        a, matrix = (
            stx.triangular(backend.array(matrix), unit=True),
            np.tril(matrix, -1) + np.eye(3),
        )
    elif kind == "permutation":
        a, matrix = stx.permutation(backend.array(np.array([2, 0, 1]))), np.eye(3)[[2, 0, 1]]
    elif kind == "selection":
        a, matrix = stx.selection(backend.array(np.array([2, 0, 2])), 3), np.eye(3)[[2, 0, 2]]
    elif kind == "banded":
        a = stx.banded((backend.array(diagonal), backend.array(np.array([4.0, 5.0]))), (0, -1))
        matrix = np.diag(diagonal) + np.diag([4.0, 5.0], -1)
    elif kind == "toeplitz":
        a = stx.toeplitz(backend.array(np.array([1.0 + 1j, 2.0])), n=3)
        matrix = np.array([[1 + 1j, 2, 0], [2, 1 + 1j, 2], [0, 2, 1 + 1j]])
    elif kind == "circulant":
        column = np.array([1.0 + 1j, 2.0, 3.0])
        a = stx.circulant(backend.array(column))
        matrix = column[(np.arange(3)[:, None] - np.arange(3)) % 3]
    elif kind == "sum":
        a, matrix = 2 * a + stx.diag(backend.array(diagonal)), 2 * matrix + np.diag(diagonal)
    elif kind == "product":
        u = np.arange(6.0).reshape(3, 2) + 1j
        v = np.arange(8.0).reshape(2, 4) - 1j
        a, matrix = stx.dense(backend.array(u)) @ stx.dense(backend.array(v)), u @ v
    elif kind == "kron":
        a, matrix = (
            stx.kron(a, stx.diag(backend.array(diagonal))),
            np.kron(matrix, np.diag(diagonal)),
        )
    elif kind == "blocks":
        a = stx.block_diag(a, stx.diag(backend.array(diagonal)))
        matrix = np.block([[matrix, np.zeros((3, 3))], [np.zeros((3, 3)), np.diag(diagonal)]])
    elif kind == "stack":
        matrices = np.stack([matrix, matrix * 2])
        a = stx.structures.mapped_direct_sum(stx.dense, backend.array(matrices))
        matrix = np.block([[matrix, np.zeros((3, 3))], [np.zeros((3, 3)), matrix * 2]])
    elif kind == "multiply":
        a, matrix = stx.tensor_ops.multiply(a, a), matrix * matrix
    elif kind == "linear":
        from structax import kernels as k

        a = stx.linear(
            lambda x, m: k.matmul(m, x), matrix.shape, matrix.dtype, inputs=(backend.array(matrix),)
        )
    if orientation == "adjoint":
        a, matrix = a.H, matrix.conj().T
        if kind == "linear":
            # A callable adjoint is a separate required capability.
            from structax import kernels as k

            a = stx.linear(
                lambda x, m: k.matmul(m, x),
                matrix.shape,
                matrix.dtype,
                inputs=(backend.array(matrix),),
            )
    rows, cols = np.indices(matrix.shape)
    rows, cols = rows.ravel(), cols.ravel()
    answer = stx.results(
        protocols.entries(a, backend.array(rows), backend.array(cols)),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert answer.ok
    np.testing.assert_allclose(answer.value, matrix[rows, cols], atol=1e-12)


@pytest.mark.parametrize("bad", [-1, 3, 2**32 + 1])
def test_entries_out_of_bounds_are_violated(backend, bad):
    a = stx.diag(backend.array(np.ones(3)))
    answer = stx.results(
        protocols.entries(a, backend.array(np.array([0, bad])), backend.array(np.array([0, 1]))),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert answer.status == stx.Status.VIOLATED


def test_entries_empty_and_invalid_empty_dimension(backend):
    a = stx.dense(backend.array(np.empty((0, 3))))
    assert stx.results(
        protocols.entries(
            a, backend.array(np.array([], dtype=int)), backend.array(np.array([], dtype=int))
        ),
        limits=stx.Limits(max_dense_entries=0),
    ).ok
    assert (
        stx.results(
            protocols.entries(a, backend.array(np.array([0])), backend.array(np.array([0]))),
            limits=stx.Limits(max_dense_entries=0),
        ).status
        == stx.Status.VIOLATED
    )


def test_entries_jit_vmap_and_ad():
    rows, cols = jnp.array([0, 1, 1]), jnp.array([1, 0, 0])

    def value(matrix):
        return stx.compute(
            protocols.entries(stx.dense(matrix), rows, cols), limits=stx.Limits(max_dense_entries=0)
        )

    matrix = jnp.arange(4.0).reshape(2, 2)
    np.testing.assert_allclose(jax.jit(value)(matrix), [1, 2, 2])
    np.testing.assert_allclose(jax.grad(lambda m: value(m).sum())(matrix), [[0, 1], [2, 0]])
    np.testing.assert_allclose(jax.jvp(value, (matrix,), (jnp.ones_like(matrix),))[1], 1)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(value))(jnp.stack([matrix, 2 * matrix])), [[1, 2, 2], [2, 4, 4]]
    )
    checked = jax.jit(
        lambda r: stx.results(
            protocols.entries(stx.dense(matrix), r, cols), limits=stx.Limits(max_dense_entries=0)
        )
    )
    assert checked(jnp.array([-1, 0, 0])).status == stx.Status.VIOLATED


@pytest.mark.torch
def test_entries_torch_autograd():
    torch = pytest.importorskip("torch")
    matrix = torch.arange(4.0, dtype=torch.float64).reshape(2, 2).requires_grad_()
    rows, cols = torch.tensor([0, 1, 1]), torch.tensor([1, 0, 0])

    def value(m):
        return stx.compute(
            protocols.entries(stx.dense(m), rows, cols), limits=stx.Limits(max_dense_entries=0)
        )

    value(matrix).sum().backward()
    torch.testing.assert_close(
        matrix.grad, torch.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=matrix.dtype)
    )
    _, tangent = torch.func.jvp(value, (matrix.detach(),), (torch.ones_like(matrix),))
    torch.testing.assert_close(tangent, torch.ones(3, dtype=matrix.dtype))


@pytest.mark.parametrize(
    "kind",
    [
        "diagonal",
        "identity",
        "zero",
        "blocks",
        "stack",
        "positive",
        "negative",
        "dynamic_zero",
        "kron",
        "congruence",
        "spectral",
    ],
)
def test_inertia_structural(backend, kind):
    d = np.array([2.0, -3.0, 0.0])
    a, expected = stx.diag(backend.array(d)), [1, 1, 1]
    form = 0
    if kind == "identity":
        a, expected = stx.identity(3), [3, 0, 0]
    elif kind == "zero":
        a, expected = Zero((3, 3)), [0, 0, 3]
    elif kind == "blocks":
        a, expected = stx.block_diag(a, stx.identity(2)), [3, 1, 1]
    elif kind == "stack":
        a, expected = (
            stx.structures.mapped_direct_sum(stx.diag, backend.array(np.stack([d, -d]))),
            [2, 2, 2],
        )
    elif kind == "positive":
        a, expected = (
            stx.diag(backend.array(np.array([2.0, 3.0])), stx.positive_definite) + stx.identity(2),
            [2, 0, 0],
        )
    elif kind == "negative":
        a, expected = -2 * stx.diag(backend.array(np.array([2.0, 3.0, -1.0]))), [1, 2, 0]
    elif kind == "dynamic_zero":
        a, expected = backend.array(0.0) * a, [0, 0, 3]
    elif kind == "kron":
        a, expected = stx.kron(a, stx.diag(backend.array(np.array([-1.0, -2.0])))), [2, 2, 2]
    elif kind == "congruence":
        x = stx.triangular(backend.array(np.array([[2.0, 0, 0], [1, 3, 0], [2, 1, 4.0]])))
        a = x @ a @ x.H
    elif kind == "spectral":
        matrix = np.array([[2.0, 1.0, 0.0], [1.0, -2.0, 0.0], [0.0, 0.0, 0.0]])
        a, form = stx.dense(backend.array(matrix), stx.hermitian), 9
    answer = stx.results(protocols.inertia(a), limits=stx.Limits(max_dense_entries=form))
    assert answer.ok
    np.testing.assert_array_equal(answer.value, expected)


def test_inertia_tolerance_and_limits(backend):
    a = stx.diag(backend.array(np.array([1e-8, -1e-8, 3.0, -2.0])))
    np.testing.assert_array_equal(
        stx.compute(protocols.inertia(a, atol=1e-7), limits=stx.Limits(max_dense_entries=0)),
        [1, 1, 2],
    )
    bad = stx.diag(backend.array(np.array([1.0 + 1j, 2.0])))
    assert (
        stx.results(protocols.inertia(bad), limits=stx.Limits(max_dense_entries=0)).status
        == stx.Status.VIOLATED
    )
    a = stx.dense(backend.array(np.array([[2.0, 1.0], [1.0, -2.0]])), stx.hermitian)
    # Stored dense input is already formed; use an action-only Hermitian map.
    from structax import kernels as k

    action = stx.linear(
        lambda x, m: k.matmul(m, x), (2, 2), a.dtype, stx.hermitian, inputs=(a.matrix,)
    )
    with pytest.raises(stx.PlanningError):
        stx.results(protocols.inertia(action), limits=stx.Limits(max_dense_entries=0))
    np.testing.assert_array_equal(
        stx.compute(protocols.inertia(action), limits=stx.Limits(max_dense_entries=4)), [1, 1, 0]
    )


def test_coalesced_products_cost_less_than_repeated_terms():
    b = stx.dense(np.ones((30, 20)))
    c = stx.dense(np.ones((20, 40)))
    x = np.ones(40)

    def flops(op):
        cost = stx.cost(stx.apply(op, x))
        return sum(float(w.flops) for w in (cost.factor, *cost.queries.values(), cost.checks))

    # Literal unit coefficients need no multiply. Non-unit coefficients still cost
    # two multiplies when the operator sum has deliberately bypassed coalescing.
    unit_terms = Sum((1, 1), (b @ c, b @ c))
    repeated = flops(Sum((3, -1), (b @ c, b @ c)))
    for op in (unit_terms, b @ c + b @ c, b @ (c + c), (b + b) @ c):
        assert flops(op) <= flops(2 * (b @ c)) < repeated
        np.testing.assert_allclose(stx.compute(stx.apply(op, x)), 1600)


def test_entries_of_inverse_derivatives():
    rows, cols = jnp.array([0, 1, 1]), jnp.array([0, 1, 1])

    def value(diagonal):
        return stx.compute(
            protocols.entries(stx.inv(stx.diag(diagonal)), rows, cols),
            limits=stx.Limits(max_dense_entries=0),
        )

    diagonal = jnp.array([2.0, 3.0])
    np.testing.assert_allclose(jax.grad(lambda d: value(d).sum())(diagonal), [-1 / 4, -2 / 9])
    np.testing.assert_allclose(
        jax.jvp(value, (diagonal,), (jnp.ones(2),))[1], [-1 / 4, -1 / 9, -1 / 9]
    )


def test_entries_thin_products_and_complex_derivatives():
    rows, cols = jnp.array([0, 2, 2]), jnp.array([1, 0, 0])
    u = jnp.arange(6.0).reshape(3, 2) + 1j
    v = jnp.arange(8.0).reshape(2, 4) - 1j

    def value(x):
        return jnp.real(
            stx.compute(
                protocols.entries(stx.dense(x) @ stx.dense(v), rows, cols),
                limits=stx.Limits(max_dense_entries=0),
            )
        ).sum()

    expected = jax.grad(lambda x: jnp.real((x @ v)[rows, cols]).sum())(u)
    np.testing.assert_allclose(jax.jit(jax.grad(value))(u), expected)


def test_inertia_positive_cutoffs_do_not_use_congruence_signs(backend):
    d = stx.diag(backend.array(np.array([1.0, -1.0])))
    x = stx.diag(backend.array(np.array([0.01, 10.0])))
    a = x @ d @ x.H
    np.testing.assert_array_equal(
        stx.compute(protocols.inertia(a, atol=0.1), limits=stx.Limits(max_dense_entries=4)),
        [0, 1, 1],
    )
    product = stx.kron(d, stx.diag(backend.array(np.array([0.01, 10.0]))))
    np.testing.assert_array_equal(
        stx.compute(protocols.inertia(product, atol=0.1), limits=stx.Limits(max_dense_entries=16)),
        [1, 1, 2],
    )


def test_inertia_invalid_congruence_and_positive_promise(backend):
    x = stx.diag(backend.array(np.array([0.0, 1.0])))
    a = x @ stx.diag(backend.array(np.array([1.0, -1.0]))) @ x.H
    answer = stx.results(protocols.inertia(a), limits=stx.Limits(max_dense_entries=0))
    assert answer.status == stx.Status.VIOLATED
    # Read the same singular matrix directly, without an invalid change of basis.
    direct = stx.diag(backend.array(np.array([0.0, -1.0])))
    exact = stx.results(protocols.inertia(direct), limits=stx.Limits(max_dense_entries=0))
    np.testing.assert_array_equal(exact.unwrap(), [0, 1, 1])
    basis = stx.diag(backend.array(np.array([2.0, 1.0])))
    valid = basis @ stx.diag(backend.array(np.array([1.0, -1.0]))) @ basis.H
    query = protocols.inertia(valid)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "inertia_congruence" in {r.name for r in plan.rules_used}
    np.testing.assert_array_equal(plan.results(query).unwrap(), [1, 1, 0])
    bad = stx.diag(backend.array(np.array([-2.0, -3.0])), stx.positive_definite) + stx.identity(2)
    refuted = stx.results(protocols.inertia(bad), limits=stx.Limits(max_dense_entries=0))
    assert refuted.status == stx.Status.VIOLATED


def test_inertia_empty_jit_and_dynamic_signs():
    empty = stx.results(
        protocols.inertia(stx.diag(jnp.empty(0))), limits=stx.Limits(max_dense_entries=0)
    )
    assert empty.ok
    np.testing.assert_array_equal(empty.value, [0, 0, 0])
    a = stx.diag(jnp.array([1.0, 2.0, -1.0]))
    evaluate = jax.jit(
        lambda w: stx.results(protocols.inertia(w * a), limits=stx.Limits(max_dense_entries=0))
    )
    for w, expected in [(2.0, [2, 1, 0]), (-2.0, [1, 2, 0]), (0.0, [0, 0, 3])]:
        answer = evaluate(jnp.array(w))
        assert answer.ok
        np.testing.assert_array_equal(answer.value, expected)


def test_entries_validate_both_coordinates_and_selection_promises(backend):
    for a in (
        stx.identity(2),
        stx.block_diag(stx.identity(1), stx.identity(1)),
        stx.kron(stx.identity(2), stx.identity(1)),
    ):
        for rows, cols in [([2], [0]), ([0], [-1])]:
            assert (
                stx.results(
                    protocols.entries(
                        a, backend.array(np.array(rows)), backend.array(np.array(cols))
                    ),
                    limits=stx.Limits(max_dense_entries=0),
                ).status
                == stx.Status.VIOLATED
            )
    malformed = stx.selection(backend.array(np.array([5, 0])), 2)
    assert (
        stx.results(
            protocols.entries(
                malformed, backend.array(np.array([0])), backend.array(np.array([0]))
            ),
            limits=stx.Limits(max_dense_entries=0),
        ).status
        == stx.Status.VIOLATED
    )


def test_protocol_rule_proofs_are_declared():
    from pathlib import Path

    from structax.interop.lean import theorems

    declared = theorems(lean_root=Path(__file__).resolve().parents[2] / "lean")
    assert all(rule.proof in declared for rule in protocols.rules)


def test_inertia_complex_hermitian_and_composed_basis(backend):
    matrix = np.array([[2.0, 1j], [-1j, -2.0]])
    a = stx.dense(backend.array(matrix), stx.hermitian)
    answer = stx.results(protocols.inertia(a), limits=stx.Limits(max_dense_entries=4))
    assert answer.ok
    np.testing.assert_array_equal(answer.value, [1, 1, 0])
    x = stx.triangular(backend.array(np.array([[2.0 + 1j, 0], [1.0, 3.0]])))
    y = stx.triangular(backend.array(np.array([[1.0 - 1j, 0], [2.0, 2.0]])))
    a = (x @ y) @ stx.diag(backend.array(np.array([1.0, -1.0]))) @ (x @ y).H
    answer = stx.results(protocols.inertia(a), limits=stx.Limits(max_dense_entries=0))
    assert answer.ok
    np.testing.assert_array_equal(answer.value, [1, 1, 0])


@dataclass(frozen=True, repr=False, eq=False)
class CustomDiagonal(Leaf):
    """An extension supplies its structure and solve without a core type list."""

    values: Array

    @property
    def shape(self):
        return self.values.shape[0], self.values.shape[0]

    @property
    def dtype(self):
        return canonical_dtype(self.values)

    def matvec(self, vector):
        values = self.in_orientation(self.values)
        return (values if vector.ndim == 1 else values[:, None]) * vector


@is_directly_solvable.register
def _custom_diagonal_solve(op: CustomDiagonal) -> bool:
    return True


@stored_frobenius_parts.register
def _custom_diagonal_parts(op: CustomDiagonal):
    return (op.values,) if op.orientation == "plain" else None


def test_optional_stored_frobenius_parts_respect_formation_limits():
    register_kinds()
    with use_backend("numpy"):
        custom = CustomDiagonal(np.array([3.0, 4.0]))
        np.testing.assert_allclose(
            stx.compute(stx.norm(custom), limits=stx.Limits(max_dense_entries=0)), 5.0
        )
        with pytest.raises(stx.PlanningError):
            stx.results(stx.norm(custom.H), limits=stx.Limits(max_dense_entries=0))
        np.testing.assert_allclose(
            stx.compute(stx.norm(custom.H), limits=stx.Limits(max_dense_entries=4)), 5.0
        )


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, CustomDiagonal),
    proof="Structax.Closure.inv_diagonal",
)
def solve_custom_diagonal(a: Inverse, vector: Array) -> Array:
    values = a.operand.in_orientation(a.operand.values)
    divisor = values if len(vector.shape) == 1 else values[:, None]
    valid = require(kernels.all(kernels.isfinite(values) & kernels.ne(values, 0)))
    return guard(vector / divisor, valid)


def test_custom_leaf_capability_supports_composite_solve():
    register_kinds()
    with use_backend("numpy"):
        custom = CustomDiagonal(np.array([2.0, 3.0, 4.0]))
        assert forms.solvable.parts(custom) == (custom,)
        coefficient = stx.diag(np.array([3.0, 2.0, 5.0])) @ custom
        assert forms.solvable.parts(coefficient) == (coefficient,)
        rhs = np.arange(1.0, 4.0)
        query = stx.solve(coefficient, rhs)
        plan = stx.plan(
            query,
            rules=default_rules.extend(solve_custom_diagonal),
            limits=stx.Limits(max_dense_entries=0),
        )
        assert solve_custom_diagonal in plan.rules_used
        result = plan.results(query)
        assert result.status == stx.Status.OK
        np.testing.assert_allclose(result.value, rhs / np.array([6.0, 6.0, 20.0]))


@pytest.mark.parametrize(
    ("factory", "solvable", "triangular"),
    [
        (lambda: stx.triangular(np.eye(3)), True, True),
        (lambda: stx.orthonormal(np.eye(3)), True, False),
        (lambda: stx.orthonormal(np.eye(3)[:, :2]), False, False),
        (lambda: stx.banded((np.ones(3), np.ones(2)), (0, 1)), True, True),
        (
            lambda: stx.banded((np.ones(2), np.ones(3), np.ones(2)), (-1, 0, 1)),
            False,
            False,
        ),
        (lambda: stx.dense(np.eye(3)), False, False),
    ],
)
def test_capabilities_respect_static_structure(factory, solvable, triangular):
    with use_backend("numpy"):
        operator = factory()
        assert is_directly_solvable(operator) is solvable
        assert is_scalar_triangular(operator) is triangular
        assert (forms.solvable.parts(operator) is not None) is solvable


@pytest.mark.parametrize("first", ["structax.rules", "structax.api", "structax.preconditioning"])
def test_default_rules_import_in_fresh_process(first):
    script = f"""
import importlib
importlib.import_module({first!r})
from structax.api import default_rules
from structax.generic.catalog import core_rules
import structax as stx
from structax.api import default_rules as api_rules
assert default_rules is stx.api.default_rules is api_rules
from structax import ir
for name in ("ask", "require", "guard", "measure", "norm_witness", "verify_promise"):
    assert getattr(stx.rules, name) is getattr(ir, name)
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


def test_all_default_rule_predicates_are_pure():
    from support.backend_tables import assert_predicates_preserve_backend_tables

    assert_predicates_preserve_backend_tables()


@pytest.mark.parametrize("kind", ["triangle", "banded", "sparse"])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint"])
def test_inverse_diagonal_keeps_relative_pivot_guards(kind, orientation):
    with use_backend("numpy"):
        matrix = np.array([[1.0, 0.0], [1e20, 1.0]])
        if kind == "triangle":
            operator = stx.triangular(matrix)
        elif kind == "banded":
            operator = stx.banded((np.array([1e20]), np.ones(2)), (-1, 0))
        else:
            from structax.families.sparse.direct.analysis import SparseTriangular

            operator = SparseTriangular(np.array([1.0, 1e20, 1.0]), (0, 1, 1), (0, 0, 1), (2, 2))
        if orientation == "transpose":
            operator = operator.T
        elif orientation == "adjoint":
            operator = operator.H
        result = stx.results(stx.diagonal(stx.inv(operator)), verify_residuals=False)
        assert result.status == stx.Status.UNRESOLVED


@pytest.mark.parametrize(
    *representative_cases(
        ("orientation", ["plain", "adjoint"]),
        (
            "kind",
            [
                "dense",
                "diagonal",
                "identity",
                "zero",
                "triangular",
                "permutation",
                "selection",
                "banded",
                "toeplitz",
                "circulant",
                "sum",
                "product",
                "kron",
                "blocks",
                "stack",
                "multiply",
                "linear",
            ],
        ),
    )
)
def test_entries_match_independent_dense_smoke(backend, kind, orientation):
    test_entries_match_independent_dense(backend, kind, orientation)
