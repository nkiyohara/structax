"""Exact structure closures, including reusable plans and all three array backends."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax import kernels as k
from structax.backends import backend_of, use_backend
from structax.families.block_banded.rules import (
    combine_block_banded_terms,
    combine_block_diagonal_terms,
    combine_mapped_direct_sum_diagonal,
    multiply_aligned_block_diagonal,
    multiply_block_banded,
)
from structax.families.hierarchical.rules import sum_hodlr_diagonal, sum_hss_diagonal
from structax.families.semiseparable.rules import sum_semiseparable_diagonal
from structax.families.tensor_train.tensor_trains import (
    combine_tensor_train_terms,
    multiply_tensor_train_terms,
)
from structax.ir import Builder

LIMITS = stx.Limits(max_dense_entries=0)

ORIENTATIONS = (lambda a: a, lambda a: a.T, lambda a: a.H, lambda a: a.conj())


def value(query, *, required=()):
    plan = stx.plan(query, limits=LIMITS)
    assert set(required) <= {r.name for r in plan.rules_used}
    result = plan.results(query)
    assert np.all(to_host_array(result.ok)), result
    return to_host_array(result.value)


def matrix(a, convert):
    return value(stx.apply(a, convert(np.eye(a.shape[1], dtype=a.dtype))))


def fused(rule, a):
    # Evaluate the costed producer itself, independently of the planner's cost choice.
    with Builder() as builder:
        builder.properties = lambda op: op.properties
        return rule.body(a)


@pytest.mark.slow
@pytest.mark.parametrize("orientation", range(4))
@pytest.mark.parametrize("structured", (False, True))
def test_bidiagonal_reductions(backend, orientation, structured):
    convert = backend.array
    rng = np.random.default_rng(31)
    d = np.tril(rng.normal(size=(3, 2, 2)) + 0.2j) + 4 * np.eye(2)
    e = rng.normal(size=(2, 2, 2)) + 0.1j
    if structured:
        a = stx.structures.block_bidiagonal(
            tuple(stx.dense(convert(x)) for x in d), tuple(stx.dense(convert(x)) for x in e)
        )
    else:
        a = stx.structures.block_bidiagonal(convert(d), convert(e))
    a = ORIENTATIONS[orientation](a)
    full = matrix(a, convert)
    np.testing.assert_allclose(
        value(stx.diagonal(a), required=("diagonal_block_bidiagonal",)), np.diag(full)
    )
    np.testing.assert_allclose(value(stx.trace(a)), np.trace(full))
    np.testing.assert_allclose(
        value(stx.diagonal(stx.inv(a)), required=("diagonal_inv_block_bidiagonal",)),
        np.diag(np.linalg.inv(full)),
    )


@pytest.mark.slow
@pytest.mark.parametrize("orientation", range(4))
def test_packed_rectangular_convolution(backend, orientation):
    convert = backend.array
    rng = np.random.default_rng(44)
    a = stx.structures.block_banded(
        tuple(convert(rng.normal(size=(n, 2, 3)) + 0.1j) for n in (2, 3, 3)),
        (-1, 0, 1),
        block_shape=(3, 4),
    )
    a = ORIENTATIONS[orientation](a)
    product = a @ a.H
    full = matrix(a, convert)
    closed = fused(multiply_block_banded, product)
    np.testing.assert_allclose(matrix(closed, convert), full @ full.conj().T, atol=1e-12)
    shifted = 2 * product + stx.diag(convert(np.arange(product.shape[0]) + 1.0))
    closed = fused(combine_block_banded_terms, shifted)
    np.testing.assert_allclose(
        matrix(closed, convert),
        2 * full @ full.conj().T + np.diag(np.arange(product.shape[0]) + 1.0),
        atol=1e-12,
    )


@pytest.mark.slow
@pytest.mark.parametrize("stack", (False, True))
def test_direct_sum_closures(backend, stack):
    convert = backend.array
    blocks = convert(np.stack((np.eye(2) * 3, np.eye(2) * 4)))
    a = (
        stx.structures.mapped_direct_sum(stx.dense, blocks)
        if stack
        else stx.block_diag(*(stx.dense(blocks[i]) for i in range(2)))
    )
    shifted = stx.assume(2 * a + stx.diag(convert(np.arange(4.0) + 1)), stx.positive_definite)
    rule = combine_mapped_direct_sum_diagonal if stack else combine_block_diagonal_terms
    np.testing.assert_allclose(
        matrix(fused(rule, shifted), convert), 2 * matrix(a, convert) + np.diag(np.arange(4.0) + 1)
    )
    full = 2 * matrix(a, convert) + np.diag(np.arange(4.0) + 1)
    np.testing.assert_allclose(
        value(stx.solve(shifted, convert(np.ones(4)))), np.linalg.solve(full, np.ones(4))
    )
    np.testing.assert_allclose(value(stx.logdet(shifted)), np.linalg.slogdet(full)[1])
    if not stack:
        product = a @ a.H
        np.testing.assert_allclose(
            matrix(fused(multiply_aligned_block_diagonal, product), convert),
            matrix(a, convert) @ matrix(a, convert).T,
        )


def hierarchy(kind, convert):
    blocks = (convert(4 * np.eye(2)), convert(5 * np.eye(2)))
    basis = (convert(np.ones((2, 1)) * 0.2), convert(np.ones((2, 1)) * 0.3))
    if kind == "hodlr":
        return stx.structures.hodlr(blocks, ((basis,),))
    if kind == "hss":
        return stx.structures.hss(blocks, basis, b_generators=((convert(np.ones((1, 1))),),))
    return stx.structures.semiseparable(
        convert(np.arange(4.0) + 4), convert(np.ones((4, 1)) * 0.1), convert(np.ones((4, 1)) * 0.2)
    )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ("hodlr", "hss", "semiseparable"))
@pytest.mark.parametrize("orientation", range(4))
def test_leaf_diagonal_absorption(backend, kind, orientation):
    convert = backend.array
    base = ORIENTATIONS[orientation](hierarchy(kind, convert))
    a = (1 + 0.2j) * base + stx.diag(convert(np.arange(4.0) + 1j)) + 2 * stx.identity(4)
    rule = {
        "hodlr": sum_hodlr_diagonal,
        "hss": sum_hss_diagonal,
        "semiseparable": sum_semiseparable_diagonal,
    }[kind]
    closed = fused(rule, a)
    np.testing.assert_allclose(matrix(closed, convert), matrix(a, convert), atol=1e-12)
    positive = stx.assume(2 * base + stx.diag(convert(np.arange(4.0) + 1)), stx.positive_definite)
    full = matrix(positive, convert)
    np.testing.assert_allclose(
        value(stx.solve(positive, convert(np.ones(4)))),
        np.linalg.solve(full, np.ones(4)),
        atol=1e-12,
    )
    np.testing.assert_allclose(value(stx.logdet(positive)), np.linalg.slogdet(full)[1], atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("weight_kind", ("diagonal", "block"))
def test_kalman_hero(backend, weight_kind):
    convert = backend.array
    L = stx.structures.block_bidiagonal(
        convert(np.tile(np.eye(2), (3, 1, 1))), convert(np.tile(-0.2 * np.eye(2), (2, 1, 1)))
    )
    Lambda = (
        stx.diag(convert(np.arange(6.0) + 1))
        if weight_kind == "diagonal"
        else stx.block_diag(*(stx.diag(convert(np.arange(2.0) + i + 1)) for i in range(3)))
    )
    H = stx.block_diag(*(stx.dense(convert(np.eye(2))) for _ in range(3)))
    R_inv = stx.diag(convert(np.arange(6.0) + 2))
    Q = stx.assume(L.T @ Lambda @ L + H.T @ R_inv @ H, stx.positive_definite)
    full = matrix(L, convert).T @ matrix(Lambda, convert) @ matrix(L, convert) + matrix(
        R_inv, convert
    )
    np.testing.assert_allclose(
        value(stx.solve(Q, convert(np.ones(6))), required=("block_tridiagonal_cholesky",)),
        np.linalg.solve(full, np.ones(6)),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        value(stx.logdet(Q), required=("block_tridiagonal_cholesky",)),
        np.linalg.slogdet(full)[1],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        value(stx.diagonal(stx.inv(Q)), required=("block_tridiagonal_cholesky",)),
        np.diag(np.linalg.inv(full)),
        rtol=1e-12,
    )
    key = jax.random.key(8) if backend_of().name == "jax" else convert(np.array(8, dtype=np.int64))
    query = stx.sample(stx.inv(Q), key=key)
    plan = stx.plan(query, limits=LIMITS)
    assert "block_tridiagonal_cholesky" in {r.name for r in plan.rules_used}
    result = plan.results(query)
    assert np.all(to_host_array(result.ok))
    draws = to_host_array(k.normal(key, shape=(6,), dtype=Q.dtype))
    expected = np.linalg.solve(np.linalg.cholesky(full).T, draws)
    np.testing.assert_allclose(to_host_array(result.value), expected, atol=1e-12)


def sparse(a, convert, *properties, ordering="amd"):
    rows, cols = np.nonzero(a)
    return stx.sparsity.static_sparse(
        convert(a[rows, cols]),
        tuple(map(int, rows)),
        tuple(map(int, cols)),
        a.shape,
        *properties,
        ordering=ordering,
    )


def test_sparse_banded_hero(backend):
    convert = backend.array
    h = sparse(np.diag(np.arange(5.0) + 4), convert)
    b = stx.banded(
        (convert(np.ones(4) * 0.1), convert(np.ones(5)), convert(np.ones(4) * 0.1)), (-1, 0, 1)
    )
    a = stx.assume(h + b, stx.positive_definite)
    full = matrix(a, convert)
    np.testing.assert_allclose(
        value(stx.solve(a, convert(np.ones(5)))), np.linalg.solve(full, np.ones(5)), atol=1e-12
    )
    np.testing.assert_allclose(value(stx.logdet(a)), np.linalg.slogdet(full)[1], atol=1e-12)
    np.testing.assert_allclose(
        value(stx.diagonal(stx.inv(a))), np.diag(np.linalg.inv(full)), atol=1e-12
    )


@pytest.mark.slow
@pytest.mark.parametrize("ordering", ("amd", "nested_dissection"))
def test_sparse_kkt_hero(backend, ordering):
    convert = backend.array
    h = sparse(np.diag(np.arange(3.0) + 2), convert, stx.positive_definite, ordering=ordering)
    c = sparse(np.array([[1.0, 0.5, 0.0]]), convert, ordering=ordering)
    a = stx.block([[h, c.T], [c, None]])
    full = matrix(a, convert)
    np.testing.assert_allclose(
        value(stx.solve(a, convert(np.ones(4))), required=("sparse_ldlt",)),
        np.linalg.solve(full, np.ones(4)),
        atol=1e-12,
    )


@pytest.mark.slow
@pytest.mark.parametrize("orientation", range(4))
def test_tensor_train_closures_and_round(backend, orientation):
    convert = backend.array
    rng = np.random.default_rng(51)
    cores = tuple(
        convert(rng.normal(size=shape) + 0.1j * rng.normal(size=shape))
        for shape in ((1, 2, 2, 2), (2, 3, 3, 2), (2, 2, 2, 1))
    )
    a = ORIENTATIONS[orientation](stx.structures.tensor_train(cores))
    b = stx.structures.tensor_train(
        tuple(
            convert(rng.normal(size=shape)) for shape in ((1, 2, 2, 1), (1, 3, 3, 1), (1, 2, 2, 1))
        )
    )
    af, bf = matrix(a, convert), matrix(b, convert)
    combined = fused(combine_tensor_train_terms, 0.2j * a + 2 * b)
    multiplied = fused(multiply_tensor_train_terms, a @ b)
    np.testing.assert_allclose(matrix(combined, convert), 0.2j * af + 2 * bf, atol=1e-11)
    np.testing.assert_allclose(matrix(multiplied, convert), af @ bf, atol=1e-11)
    np.testing.assert_allclose(
        value(stx.trace(a @ b), required=("trace_tensor_train_product",)),
        np.trace(af @ bf),
        atol=1e-11,
    )
    rounded = stx.structures.tensor_train_round(combined, rtol=1e-12)
    np.testing.assert_allclose(matrix(rounded, convert), matrix(combined, convert), atol=1e-10)
    truncated = stx.structures.tensor_train_round(a, max_rank=1)
    assert all(c.shape[3] == 1 for c in truncated.cores)
    assert not truncated.properties


def test_kalman_forward_reverse_ad():
    def objective(t):
        L = stx.structures.block_bidiagonal(
            jnp.tile(jnp.eye(2), (3, 1, 1)), jnp.tile(-t * jnp.eye(2), (2, 1, 1))
        )
        Q = stx.assume(
            L.T @ stx.diag(jnp.arange(6.0) + 1) @ L + stx.diag(jnp.ones(6)), stx.positive_definite
        )
        return stx.compute(stx.logdet(Q), limits=LIMITS)

    def reference(t):
        L = jnp.eye(6) - t * jnp.diag(jnp.ones(4), -2)
        return jnp.linalg.slogdet(L.T @ jnp.diag(jnp.arange(6.0) + 1) @ L + jnp.eye(6))[1]

    t = jnp.asarray(0.2)
    np.testing.assert_allclose(
        jax.jvp(objective, (t,), (jnp.ones_like(t),)),
        jax.jvp(reference, (t,), (jnp.ones_like(t),)),
        atol=1e-12,
    )
    np.testing.assert_allclose(jax.grad(objective)(t), jax.grad(reference)(t), atol=1e-12)


def test_invalid_round_parameters():
    a = stx.structures.tensor_train((np.ones((1, 2, 2, 1)),))
    for kwargs in ({"max_rank": 0}, {"rtol": -1}, {"rtol": np.inf}):
        with pytest.raises(ValueError):
            stx.structures.tensor_train_round(a, **kwargs)


@pytest.mark.parametrize("kind", ("selection", "permutation"))
@pytest.mark.parametrize("adjoint", (False, True))
def test_sparse_dynamic_coordinates(backend, kind, adjoint):
    convert = backend.array
    base = sparse(np.diag(np.arange(3.0) + 4), convert)

    def query(indices):
        pick = stx.selection(indices, 3) if kind == "selection" else stx.permutation(indices)
        if adjoint:
            pick = pick.H
        return stx.solve(base + pick, convert(np.arange(3.0) + 1))

    first = query(convert(np.array([2, 0, 1], dtype=np.int32)))
    plan = stx.plan(first, limits=LIMITS)
    assert "assemble_sparse_sum" in {r.name for r in plan.rules_used}
    for indices in ([2, 0, 1], [1, 2, 0]):
        q = query(convert(np.array(indices, dtype=np.int32)))
        result = plan.results(q)
        assert np.all(to_host_array(result.ok))
        pick = np.eye(3)[indices]
        expected = np.linalg.solve(
            np.diag(np.arange(3.0) + 4) + (pick.T if adjoint else pick), np.arange(3.0) + 1
        )
        np.testing.assert_allclose(to_host_array(result.value), expected, atol=1e-12)


def test_sparse_nested_direct_sum(backend):
    convert = backend.array
    base = stx.block_diag(sparse(np.diag([2.0, 3.0]), convert), stx.diag(convert(np.array([4.0]))))
    a = base + stx.banded((convert(np.array([0.1, 0.2])),), (1,))
    np.testing.assert_allclose(
        value(stx.solve(a, convert(np.ones(3)))),
        np.linalg.solve(matrix(a, convert), np.ones(3)),
        atol=1e-12,
    )


@pytest.mark.parametrize("kind", ("hodlr", "hss", "semiseparable", "stack", "block"))
def test_shifted_false_positive_definite_promise(backend, kind):
    convert = backend.array
    if kind == "stack":
        base = stx.structures.mapped_direct_sum(stx.dense, convert(np.tile(np.eye(2), (2, 1, 1))))
    elif kind == "block":
        base = stx.structures.block_bidiagonal(
            convert(np.tile(np.eye(2), (2, 1, 1))), convert(np.zeros((1, 2, 2)))
        )
        base = base @ base.H
    else:
        base = hierarchy(kind, convert)
    a = stx.assume(base - 10 * stx.identity(4), stx.positive_definite)
    result = stx.results(stx.logdet(a), limits=LIMITS)
    assert np.all(to_host_array(result.status) == stx.Status.VIOLATED)


def test_empty_and_single_block(backend):
    convert = backend.array
    a = stx.structures.block_bidiagonal(convert(np.empty((0, 2, 2))), convert(np.empty((0, 2, 2))))
    assert value(stx.diagonal(a)).shape == (0,)
    assert value(stx.trace(a)) == 0
    assert value(stx.diagonal(stx.inv(a))).shape == (0,)
    a = stx.structures.block_bidiagonal(
        convert(np.array([[[2.0, 0], [0.5, 3.0]]])), convert(np.empty((0, 2, 2)))
    )
    q = stx.assume(a.H @ a + stx.identity(2), stx.positive_definite)
    np.testing.assert_allclose(
        value(stx.solve(q, convert(np.ones(2)))),
        np.linalg.solve(matrix(q, convert), np.ones(2)),
        atol=1e-12,
    )
    empty = stx.structures.tensor_train((convert(np.empty((1, 0, 0, 1))),))
    assert stx.structures.tensor_train_round(empty, max_rank=1).shape == (0, 0)


def test_tensor_train_round_error_budget(backend):
    convert = backend.array
    rng = np.random.default_rng(89)
    a = stx.structures.tensor_train(
        tuple(convert(rng.normal(size=s)) for s in ((1, 2, 2, 4), (4, 2, 2, 4), (4, 2, 2, 1)))
    )
    exact = matrix(a, convert)
    rounded = stx.structures.tensor_train_round(a, rtol=0.3)
    assert np.linalg.norm(exact - matrix(rounded, convert)) <= 0.3 * np.linalg.norm(exact) + 1e-12
    np.testing.assert_allclose(
        matrix(stx.structures.tensor_train_round(a), convert), exact, atol=1e-12
    )


def test_tensor_train_jax_fixed_rank_round_jit():
    x = jnp.arange(8.0, dtype=jnp.float64).reshape(1, 2, 2, 2)
    y = jnp.arange(8.0, dtype=jnp.float64).reshape(2, 2, 2, 1)

    @jax.jit
    def action(t):
        a = stx.structures.tensor_train_round(stx.structures.tensor_train((x + t, y)), max_rank=1)
        return a.matvec(jnp.ones(4))

    assert np.all(np.isfinite(action(jnp.asarray(0.2))))


@pytest.mark.torch
def test_torch_forward_reverse_ad():
    torch = pytest.importorskip("torch")

    with use_backend("torch"):

        def objective(t):
            unit = torch.eye(2, dtype=torch.float64)
            L = stx.structures.block_bidiagonal(unit.repeat(3, 1, 1), (-t * unit).repeat(2, 1, 1))
            Q = stx.assume(
                L.T @ stx.diag(torch.arange(6, dtype=torch.float64) + 1) @ L + stx.identity(6),
                stx.positive_definite,
            )
            return stx.compute(stx.logdet(Q), limits=LIMITS)

        def reference(t):
            L = torch.eye(6, dtype=torch.float64) - t * torch.diag(
                torch.ones(4, dtype=torch.float64), diagonal=-2
            )
            return torch.linalg.slogdet(
                L.T @ torch.diag(torch.arange(6, dtype=torch.float64) + 1) @ L
                + torch.eye(6, dtype=torch.float64)
            )[1]

        t = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
        for actual, expected in zip(
            torch.func.jvp(objective, (t,), (torch.ones_like(t),)),
            torch.func.jvp(reference, (t,), (torch.ones_like(t),)),
            strict=True,
        ):
            np.testing.assert_allclose(to_host_array(actual), to_host_array(expected), atol=1e-12)
        np.testing.assert_allclose(
            to_host_array(torch.autograd.grad(objective(t), t)[0]),
            to_host_array(torch.autograd.grad(reference(t), t)[0]),
            atol=1e-12,
        )


@pytest.mark.slow
@pytest.mark.parametrize("ordering", ("amd", "nested_dissection"))
def test_sparse_kkt_delays_structural_zero_pivots(backend, ordering):
    convert = backend.array
    # Every constraint has degree one, so an unconstrained AMD ordering would
    # choose its structurally zero pivot ahead of the dense primal vertices.
    h = sparse(np.eye(6) * 4 + np.ones((6, 6)), convert, stx.positive_definite, ordering=ordering)
    c = sparse(np.eye(6)[:2], convert, ordering=ordering)
    a = stx.block([[h, c.T], [c, None]])
    full = matrix(a, convert)
    np.testing.assert_allclose(
        value(stx.solve(a, convert(np.ones(8))), required=("sparse_ldlt",)),
        np.linalg.solve(full, np.ones(8)),
        atol=1e-12,
    )


def test_tensor_train_action_avoids_rank_growth(backend):
    convert = backend.array
    rng = np.random.default_rng(93)
    a, b = (
        stx.structures.tensor_train(
            tuple(
                convert(rng.normal(size=shape))
                for shape in ((1, 2, 2, 3), (3, 2, 2, 3), (3, 2, 2, 1))
            )
        )
        for _ in range(2)
    )
    query = stx.apply(a @ b, convert(np.ones(8)))
    plan = stx.plan(query, limits=LIMITS)
    assert "multiply_tensor_train_terms" not in {r.name for r in plan.rules_used}
    np.testing.assert_allclose(
        to_host_array(plan(query)), matrix(a, convert) @ matrix(b, convert) @ np.ones(8), atol=1e-12
    )


@pytest.mark.parametrize("orientation", range(4))
def test_tensor_train_rectangular_mode_trace(backend, orientation):
    convert = backend.array
    rng = np.random.default_rng(28)
    a = stx.structures.tensor_train(
        tuple(
            convert(rng.normal(size=shape) + 1j * rng.normal(size=shape))
            for shape in ((1, 2, 3, 2), (2, 3, 2, 1))
        )
    )
    a = ORIENTATIONS[orientation](a)
    full = matrix(a, convert)
    np.testing.assert_allclose(value(stx.trace(a @ a.H)), np.sum(np.abs(full) ** 2), atol=1e-12)


def test_tensor_train_trace_forward_reverse_ad():
    x = jnp.arange(8.0, dtype=jnp.float64).reshape(1, 2, 2, 2)
    y = jnp.arange(8.0, dtype=jnp.float64).reshape(2, 2, 2, 1)

    def objective(t):
        a = stx.structures.tensor_train((x + t, y))
        return stx.compute(stx.trace(a @ a.H), limits=LIMITS)

    def reference(t):
        full = jnp.einsum("aijb,bklc->ikjl", x + t, y).reshape(4, 4)
        return jnp.sum(full**2)

    t = jnp.asarray(0.2)
    np.testing.assert_allclose(
        jax.jvp(objective, (t,), (jnp.ones_like(t),)),
        jax.jvp(reference, (t,), (jnp.ones_like(t),)),
        atol=1e-10,
    )
    np.testing.assert_allclose(jax.grad(objective)(t), jax.grad(reference)(t), atol=1e-10)


@pytest.mark.parametrize("kind", ("hodlr", "hss", "semiseparable"))
def test_absorption_promotes_before_weighting(backend, kind):
    convert = backend.array
    base = hierarchy(kind, lambda a: convert(np.asarray(a, dtype=np.float32)))
    weight = 0.123456789 + 0.234567891j
    shift = convert(np.arange(4.0, dtype=np.float64).astype(np.complex128) + 0.3j)
    low_shift = convert(np.arange(4.0, dtype=np.float32) + 0.1)
    a = weight * base + stx.diag(shift) + 0.456789123 * stx.diag(low_shift)
    rule = {
        "hodlr": sum_hodlr_diagonal,
        "hss": sum_hss_diagonal,
        "semiseparable": sum_semiseparable_diagonal,
    }[kind]
    closed = fused(rule, a)
    assert closed.dtype == a.dtype == np.dtype(np.complex128)
    full = value(stx.apply(base, convert(np.eye(4, dtype=np.complex128))))
    expected = weight * full + np.diag(
        to_host_array(shift) + 0.456789123 * to_host_array(low_shift).astype(np.complex128)
    )
    np.testing.assert_allclose(matrix(closed, convert), expected, rtol=1e-12, atol=1e-12)


def test_bidiagonal_diagonal_reads_only_pivots(backend):
    convert = backend.array
    pivots = np.arange(1.0, 6.0)
    a = stx.structures.block_bidiagonal(
        convert(np.tile(np.diag(pivots).astype(np.float32), (3, 1, 1))),
        convert(np.zeros((2, 5, 5), dtype=np.complex128)),
    ).H
    queries = stx.diagonal(a), stx.trace(a), stx.diagonal(stx.inv(a))
    expected = np.tile(pivots, 3), 3 * np.sum(pivots), np.tile(1 / pivots, 3)
    for query, reference in zip(queries, expected, strict=True):
        plan = stx.plan(query, limits=LIMITS)
        assert {ins.op for ins in plan._program.body}.isdisjoint(
            {"tril", "triu", "matmul", "lu", "solve_triangular"}
        )
        actual = to_host_array(plan(query))
        assert actual.dtype == np.dtype(np.complex128)
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ("hodlr", "hss"))
def test_unit_shift_retains_off_diagonal_storage(backend, kind):
    convert = backend.array
    base = hierarchy(kind, convert).H
    shift = convert(np.arange(4.0) + 0.2j)
    rule = {
        "hodlr": sum_hodlr_diagonal,
        "hss": sum_hss_diagonal,
        "semiseparable": sum_semiseparable_diagonal,
    }[kind]
    closed = fused(rule, base + stx.diag(shift))
    fields = {
        "hodlr": ("off_diagonal",),
        "hss": ("u_bases", "b_generators", "r_transfers"),
        "semiseparable": ("u", "v", "transitions", "upper_u", "upper_v"),
    }[kind]
    assert all(getattr(closed, field) is getattr(base, field) for field in fields)
    np.testing.assert_allclose(
        matrix(closed, convert),
        matrix(base, convert) + np.diag(to_host_array(shift)),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    *representative_cases(("orientation", range(4)), ("kind", ("hodlr", "hss", "semiseparable")))
)
def test_leaf_diagonal_absorption_smoke(backend, kind, orientation):
    test_leaf_diagonal_absorption(backend, kind, orientation)


@pytest.mark.parametrize(
    *representative_cases(("structured", (False, True)), ("orientation", range(4)))
)
def test_bidiagonal_reductions_smoke(backend, orientation, structured):
    test_bidiagonal_reductions(backend, orientation, structured)


@pytest.mark.parametrize(*representative_cases(("orientation", range(4))))
def test_packed_rectangular_convolution_smoke(backend, orientation):
    test_packed_rectangular_convolution(backend, orientation)


@pytest.mark.parametrize(*representative_cases(("stack", (False, True))))
def test_direct_sum_closures_smoke(backend, stack):
    test_direct_sum_closures(backend, stack)


@pytest.mark.parametrize(*representative_cases(("weight_kind", ("diagonal", "block"))))
def test_kalman_hero_smoke(backend, weight_kind):
    test_kalman_hero(backend, weight_kind)


@pytest.mark.parametrize(*representative_cases(("ordering", ("amd", "nested_dissection"))))
def test_sparse_kkt_hero_smoke(backend, ordering):
    test_sparse_kkt_hero(backend, ordering)


@pytest.mark.parametrize(*representative_cases(("orientation", range(4))))
def test_tensor_train_closures_and_round_smoke(backend, orientation):
    test_tensor_train_closures_and_round(backend, orientation)


@pytest.mark.parametrize(*representative_cases(("ordering", ("amd", "nested_dissection"))))
def test_sparse_kkt_delays_structural_zero_pivots_smoke(backend, ordering):
    test_sparse_kkt_delays_structural_zero_pivots(backend, ordering)


@pytest.mark.parametrize("order", [44, 48, 50])
def test_round_many_modes_without_forming_entries(order):
    with stx.use_backend("numpy"):
        eye = np.eye(2).reshape(1, 2, 2, 1)
        train = stx.structures.tensor_train([eye] * order)
        rounded = stx.structures.tensor_train_round(train, rtol=1e-8)
        assert rounded.shape == (2**order, 2**order)
        assert len(rounded.cores) == order
        for core in rounded.cores:
            np.testing.assert_allclose(core, core[0, 0, 0, 0] * eye, atol=1e-14)
        np.testing.assert_allclose(np.prod([c[0, 0, 0, 0] for c in rounded.cores]), 1, rtol=1e-12)


@pytest.mark.parametrize("promised", [False, True])
def test_array_weighted_block_diagonal(backend, promised):
    convert = backend.array
    a = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([[4.0]])
    blocks = stx.block_diag(stx.dense(convert(a)), stx.dense(convert(b)))
    full = np.array([[3.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 4.0]])
    weight = convert(2.0)
    weighted = (stx.positive_scalar(weight) if promised else weight) * blocks
    rhs = np.array([2.0, 3.0, 4.0])
    for operator, reference in (
        (weighted, 2 * full),
        (weighted + blocks, 3 * full),
        (weighted + stx.identity(3), 2 * full + np.eye(3)),
    ):
        np.testing.assert_allclose(value(stx.apply(operator, convert(rhs))), reference @ rhs)
        np.testing.assert_allclose(
            value(stx.solve(operator, convert(rhs))), np.linalg.solve(reference, rhs)
        )
        expected = np.linalg.slogdet(reference)[1]
        np.testing.assert_allclose(value(stx.logdet(operator)), expected)
        np.testing.assert_allclose(value(stx.logabsdet(operator)), expected)
        np.testing.assert_allclose(
            value(stx.trace(stx.inv(operator))), np.trace(np.linalg.inv(reference))
        )


def test_array_weighted_block_diagonal_gradient():
    def objective(w):
        blocks = stx.block_diag(stx.dense(jnp.eye(2)), stx.dense(jnp.array([[3.0]])))
        return stx.compute(stx.logdet(w * blocks), limits=LIMITS)

    np.testing.assert_allclose(jax.jit(jax.grad(objective))(jnp.array(2.0)), 3 / 2)


@pytest.mark.parametrize(
    "backend, dtype",
    [
        ("numpy", np.complex128),
        ("jax", np.complex128),
        ("jax", np.complex64),
        pytest.param("torch", np.complex128, marks=pytest.mark.torch),
    ],
    indirect=["backend"],
)
@pytest.mark.parametrize(
    "left, right",
    [
        pytest.param(np.eye(2), np.eye(2), id="identity"),
        pytest.param([[3, 1], [1, 2]], [[4, -1], [-1, 3]], id="spd"),
    ],
)
def test_complex_weighted_block_diagonal(backend, dtype, left, right):
    convert = backend.array
    weight = np.asarray(1 + 2j, dtype=dtype)
    a = np.asarray(left, dtype=weight.real.dtype)
    b = np.asarray(right, dtype=weight.real.dtype)
    blocks = stx.block_diag(stx.dense(convert(a)), stx.dense(convert(b)))
    weighted = convert(weight) * blocks
    zero = np.zeros_like(a)
    reference = weight * np.block([[a, zero], [zero, b]])
    tol = 1e-6 if dtype == np.complex64 else 1e-12

    dense = to_host_array(stx.to_dense(weighted))
    np.testing.assert_array_equal(dense, reference, strict=True)

    signed = stx.results(stx.slogdet(weighted), limits=LIMITS)
    assert signed.ok
    sign, logabsdet = map(to_host_array, signed.value)
    expected_sign, expected_logabsdet = np.linalg.slogdet(reference)
    assert sign.dtype == dtype
    assert logabsdet.dtype == weight.real.dtype
    np.testing.assert_allclose(sign, expected_sign, rtol=tol, atol=tol)
    np.testing.assert_allclose(logabsdet, expected_logabsdet, rtol=tol, atol=tol)

    rhs = np.arange(1, 5, dtype=weight.real.dtype)
    solution = value(stx.solve(weighted, convert(rhs)))
    assert solution.dtype == dtype
    np.testing.assert_allclose(solution, np.linalg.solve(reference, rhs), rtol=tol, atol=tol)
