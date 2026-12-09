"""Exact sums of matching hierarchical partitions and products of lag matrices."""

from itertools import product

import jax
import numpy as np
import pytest
from support.arrays import host, native
from support.cases import representative_cases
from support.hierarchical import make_hodlr
from support.toeplitz import dense_grid, dense_toeplitz

import structax as stx
from structax.rules.core import infer
from structax.structures.hierarchical import hodlr
from structax.structures.hierarchical.algorithms import add_hodlr
from structax.structures.hierarchical.rules import _hodlr_sum
from structax.structures.toeplitz import bccb, block_circulant, block_toeplitz, bttb
from structax.structures.toeplitz.rules import _hadamard_grid

LIMITS = stx.Limits(form=0)

ORIENTATIONS = ("plain", "transpose", "adjoint", "conjugate")


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        pytest.importorskip("torch")
    with jax.enable_x64(), stx.use_backend(name):
        yield name


def orient(a, orientation, *, dense=False):
    if orientation == "transpose":
        return a.T
    if orientation == "adjoint":
        return a.conj().T if dense else a.H
    return a.conj() if orientation == "conjugate" else a


def close(result, expected):
    assert np.all(host(result.ok)), result
    value = (
        tuple(host(x) for x in result.value)
        if isinstance(result.value, tuple)
        else host(result.value)
    )
    np.testing.assert_allclose(value, expected, atol=2e-10, rtol=2e-10)


def queries(a, rhs):
    return (
        stx.apply(a, rhs),
        stx.solve(a, rhs),
        stx.logdet(a),
        stx.slogdet(a),
        stx.diagonal(stx.inv(a)),
    )


def references(matrix, rhs):
    return (
        matrix @ rhs,
        np.linalg.solve(matrix, rhs),
        np.linalg.slogdet(matrix)[1],
        np.linalg.slogdet(matrix),
        np.diag(np.linalg.inv(matrix)),
    )


@pytest.mark.slow
@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_hodlr_positive_weighted_sum(backend, shift, orientation):
    args, matrix = make_hodlr(2, np.complex128, nonuniform=True)
    args_b, matrix_b = make_hodlr(2, np.complex128, nonuniform=True)
    args_c, matrix_c = make_hodlr(2, np.complex128, nonuniform=True)
    a = hodlr(*native(args, backend))
    b = orient(hodlr(*native(args_b, backend)), orientation)
    c = hodlr(*native(args_c, backend))
    weight = stx.positive(native(np.array(0.7), backend))
    op = weight * a + 1.3 * b + 0.4 * c
    matrix = 0.7 * matrix + 1.3 * orient(matrix_b, orientation, dense=True) + 0.4 * matrix_c
    if shift:
        diagonal = np.linspace(0.1, 0.4, len(matrix))
        op += stx.diag(native(diagonal, backend), stx.positive_definite)
        matrix += np.diag(diagonal)
    assert stx.positive_definite in infer(op, stx.rules.default_rules)
    rhs = np.ones((len(matrix), 2), dtype=complex)
    q = queries(op, native(rhs, backend))
    plan = stx.plan(q, limits=LIMITS)
    assert "sum_hodlr" in plan.explain()
    assert "column_loop" not in plan.explain()
    for result, expected in zip(plan(q, return_result=True), references(matrix, rhs), strict=True):
        close(result, expected)
    key = jax.random.key(4) if backend == "jax" else native(np.array(4), backend)
    for result in stx.compute(
        (stx.sample(op, key, count=3), stx.sample(stx.inv(op), key, count=3)),
        limits=LIMITS,
        return_result=True,
    ):
        assert np.all(host(result.ok))


@pytest.mark.slow
@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("weights", [(0.4, -1.3), (0.4 + 0.7j, -1.3j)])
def test_hodlr_factor_concatenation(backend, orientation, general, weights):
    args, matrix = make_hodlr(2, np.complex128, general=general, nonuniform=True)
    left = hodlr(*native(args, backend))
    right = orient(hodlr(*native(args, backend)), orientation)
    merged = add_hodlr((left, right), weights, np.dtype(complex))
    expected = weights[0] * matrix + weights[1] * orient(matrix, orientation, dense=True)
    np.testing.assert_allclose(
        host(merged.matvec(native(np.eye(len(matrix), dtype=complex), backend))),
        expected,
        atol=2e-12,
    )
    for source, level in zip(left.off_diagonal, merged.off_diagonal, strict=True):
        for (upper, _), (combined, lower) in zip(source, level, strict=True):
            assert combined[0].shape[1] >= upper[0].shape[1]
            if not general and not any(isinstance(w, complex) for w in weights):
                assert lower is None
    op = weights[0] * left + weights[1] * right
    close(
        stx.compute(
            stx.apply(op, native(np.ones(len(matrix)), backend)), limits=LIMITS, return_result=True
        ),
        expected @ np.ones(len(matrix)),
    )


def test_hodlr_partition_mismatch():
    with stx.use_backend("numpy"):
        a = hodlr((np.eye(2), np.eye(4)), (((np.zeros((2, 0)), np.zeros((4, 0))),),))
        b = hodlr((np.eye(3), np.eye(3)), (((np.zeros((3, 0)), np.zeros((3, 0))),),))
        assert not _hodlr_sum(a + b)


@pytest.mark.parametrize("count", [1, 3, 5])
def test_hodlr_odd_and_single_leaf(count):
    with stx.use_backend("numpy"):
        sizes = tuple(2 + i % 2 for i in range(count))
        blocks = tuple(np.eye(n) * (3 + i) for i, n in enumerate(sizes))
        levels = []
        while len(sizes) > 1:
            levels.append(
                tuple(
                    (np.zeros((left, 0)), np.zeros((right, 0)))
                    for left, right in zip(sizes[::2], sizes[1::2])
                )
            )
            sizes = tuple(left + right for left, right in zip(sizes[::2], sizes[1::2])) + (
                sizes[-1:] if len(sizes) % 2 else ()
            )
        a, b = (hodlr(blocks, tuple(levels), stx.positive_definite) for _ in range(2))
        diagonal = np.concatenate([np.diag(d) for d in blocks])
        q = stx.solve(a + b, np.ones(len(diagonal)))
        close(stx.compute(q, limits=LIMITS, return_result=True), 0.5 / diagonal)


@pytest.mark.slow
@pytest.mark.parametrize(
    "orientations",
    [
        pytest.param(
            pair,
            id=f"orientations{index}",
            marks=() if pair[0] == "plain" or pair[1] == "plain" else pytest.mark.slow,
        )
        for index, pair in enumerate(product(ORIENTATIONS, repeat=2))
    ],
)
@pytest.mark.parametrize("implicit", [False, True])
def test_toeplitz_hadamard_orientations(backend, orientations, implicit):
    c = np.array([3 + 0.2j, 0.3 + 0.4j, -0.1j])
    r = None if implicit else np.array([99j, -0.7j, 0.2])
    d = np.array([2 - 0.1j, -0.2 + 0.4j, 0.1 + 0.3j, 0.05])
    e = None if implicit else np.array([-98j, 0.3, -0.1j, -0.2j])
    a = stx.toeplitz(native(c, backend), row=native(r, backend), n=5)
    b = stx.toeplitz(native(d, backend), row=native(e, backend), n=5)

    def padded(x):
        return None if x is None else np.pad(x, (0, 5 - len(x)))

    expected = orient(dense_toeplitz(padded(c), padded(r)), orientations[0], dense=True) * orient(
        dense_toeplitz(padded(d), padded(e)), orientations[1], dense=True
    )
    op = stx.hadamard(orient(a, orientations[0]), orient(b, orientations[1]))
    q = stx.apply(op, native(np.eye(5, dtype=complex), backend))
    close(stx.compute(q, limits=LIMITS, return_result=True), expected)


@pytest.mark.slow
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_toeplitz_schur_positive_queries(backend, orientation):
    c = np.array([3, 0.4 + 0.2j, 0.1 - 0.1j, 0.05j])
    d = np.array([2, 0.2 - 0.3j, 0.1 + 0.05j, -0.1j])
    a = stx.toeplitz(native(c, backend), stx.positive_definite)
    b = stx.toeplitz(native(d, backend), stx.positive_definite)
    op = stx.hadamard(a, orient(b, orientation))
    props = infer(op, stx.rules.default_rules)
    assert {stx.hermitian, stx.positive_definite, stx.positive_semidefinite} <= props
    matrix = dense_toeplitz(c) * orient(dense_toeplitz(d), orientation, dense=True)
    rhs = np.ones(4, dtype=complex)
    result = stx.compute(queries(op, native(rhs, backend)), limits=LIMITS, return_result=True)
    for actual, expected in zip(result, references(matrix, rhs), strict=True):
        close(actual, expected)
    key = jax.random.key(7) if backend == "jax" else native(np.array(7), backend)
    for sample in stx.compute(
        (stx.sample(op, key, count=4), stx.sample(stx.inv(op), key, count=4)),
        limits=LIMITS,
        return_result=True,
    ):
        assert np.all(host(sample.ok))


def test_toeplitz_hadamard_checked_solve():
    with stx.use_backend("numpy"):
        a = stx.toeplitz(np.array([2.0, 0.2, 0.1]), stx.positive_definite)
        op = stx.hadamard(a, a)
        close(
            stx.compute(stx.solve(op, np.ones(3)), limits=LIMITS, return_result=True),
            np.linalg.solve(dense_toeplitz(a.column) ** 2, np.ones(3)),
        )


@pytest.mark.parametrize("positive", [False, True])
def test_toeplitz_schur_properties(positive):
    prop = stx.positive_definite if positive else stx.positive_semidefinite
    a = stx.toeplitz(np.ones(3), prop, stx.symmetric)
    op = stx.hadamard(a, a)
    props = infer(op, stx.rules.default_rules)
    assert {stx.hermitian, stx.symmetric, stx.positive_semidefinite} <= props
    assert (stx.positive_definite in props) == positive
    unpromised = stx.hadamard(stx.toeplitz(np.ones(3)), stx.toeplitz(np.ones(3)))
    assert stx.positive_definite not in infer(unpromised, stx.rules.default_rules)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["bccb", "bttb", "block_circulant", "block_toeplitz"])
@pytest.mark.parametrize(
    "orientations",
    [
        pytest.param(
            pair,
            id=f"orientations{index}",
            marks=() if pair[0] == "plain" or pair[1] == "plain" else pytest.mark.slow,
        )
        for index, pair in enumerate(product(ORIENTATIONS, repeat=2))
    ],
)
def test_grid_hadamard_orientations(backend, kind, orientations):
    rng = np.random.default_rng(6)

    def entries(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    grid = (2, 3)
    if kind == "bccb":
        h, g = entries(grid), entries(grid)
        a, b = bccb(native(h, backend)), bccb(native(g, backend))
        matrices = tuple(dense_grid(x[..., None, None], grid, True) for x in (h, g))
    elif kind == "bttb":
        h, g = entries((3, 5)), entries((3, 5))
        a, b = bttb(native(h, backend), shape=grid), bttb(native(g, backend), shape=grid)
        matrices = tuple(dense_grid(x[..., None, None], grid, False) for x in (h, g))
    elif kind == "block_circulant":
        h, g = entries((*grid, 2, 2)), entries((*grid, 2, 2))
        a, b = block_circulant(native(h, backend)), block_circulant(native(g, backend))
        matrices = tuple(dense_grid(x, grid, True) for x in (h, g))
    else:
        c, r, d, e = (entries((3, 2, 2)) for _ in range(4))
        a, b = (
            block_toeplitz(native(c, backend), row=native(r, backend)),
            block_toeplitz(native(d, backend), row=native(e, backend)),
        )
        matrices = tuple(
            dense_grid(np.concatenate((row[:0:-1], col)), (3,), False)
            for col, row in ((c, r), (d, e))
        )
    expected = orient(matrices[0], orientations[0], dense=True) * orient(
        matrices[1], orientations[1], dense=True
    )
    op = stx.hadamard(orient(a, orientations[0]), orient(b, orientations[1]))
    close(
        stx.compute(
            stx.apply(op, native(np.eye(len(expected), dtype=complex), backend)),
            limits=LIMITS,
            return_result=True,
        ),
        expected,
    )


def test_grid_partition_mismatch():
    a, b = bccb(np.ones((2, 3))), bccb(np.ones((3, 2)))
    assert not _hadamard_grid(stx.hadamard(a, b))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["hodlr", "toeplitz"])
def test_closure_jax_derivatives(kind):
    import jax.numpy as jnp

    with jax.enable_x64(), stx.use_backend("jax"):
        diagonal = jnp.eye(2) * 3
        u = jnp.array([[0.2], [0.1]])
        v = jnp.array([[0.1], [-0.2]])
        c = jnp.array([3.0, 0.3, 0.1, 0.05])
        d = jnp.array([2.0, -0.2, 0.1, -0.05])
        base = np.block(
            [[np.eye(2) * 3, np.asarray(u @ v.T)], [np.asarray(v @ u.T), np.eye(2) * 3]]
        )

        def function(weight):
            if kind == "hodlr":
                a = hodlr((diagonal, diagonal), (((u, v),),), stx.positive_definite)
                b = hodlr((diagonal, diagonal), (((v, u),),), stx.positive_definite)
                op = stx.positive(weight) * a + b
            else:
                a = stx.toeplitz(c.at[0].set(c[0] + weight), stx.positive_definite)
                op = stx.hadamard(a, stx.toeplitz(d, stx.positive_definite))
            return stx.compute(stx.logdet(op), limits=LIMITS)

        other = jnp.asarray(
            np.block([[np.eye(2) * 3, np.asarray(v @ u.T)], [np.asarray(u @ v.T), np.eye(2) * 3]])
        )
        tc, td = (
            jnp.asarray(dense_toeplitz(np.asarray(c))),
            jnp.asarray(dense_toeplitz(np.asarray(d))),
        )

        def reference(weight):
            matrix = (
                weight * jnp.asarray(base) + other
                if kind == "hodlr"
                else (tc + weight * jnp.eye(4)) * td
            )
            return jnp.linalg.slogdet(matrix)[1]

        weight = jnp.array(0.8)
        np.testing.assert_allclose(jax.jit(function)(weight), reference(weight), atol=1e-10)
        np.testing.assert_allclose(
            jax.grad(function)(weight), jax.grad(reference)(weight), atol=1e-9
        )
        np.testing.assert_allclose(
            jax.jvp(function, (weight,), (jnp.array(1.0),))[1],
            jax.jvp(reference, (weight,), (jnp.array(1.0),))[1],
            atol=1e-9,
        )


def test_hodlr_invalid_positive_weight():
    with stx.use_backend("numpy"):
        d, u = np.eye(2) * 3, np.ones((2, 1)) * 0.1
        a, b = (
            hodlr((d.copy(), d.copy()), (((u.copy(), u.copy()),),), stx.positive_definite)
            for _ in range(2)
        )
        op = stx.positive(np.array(-0.4)) * a + b
        result = stx.compute(stx.logdet(op), limits=LIMITS, return_result=True)
        assert result.status == stx.Status.VIOLATED


@pytest.mark.slow
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_block_toeplitz_implicit_and_rectangular(backend, orientation):
    rng = np.random.default_rng(41)
    for implicit in (False, True):
        shape = (3, 2, 2 if implicit else 3)
        column = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        row = (
            column.conj().swapaxes(-1, -2)
            if implicit
            else rng.normal(size=shape) + 1j * rng.normal(size=shape)
        )
        left = block_toeplitz(
            native(column, backend), row=None if implicit else native(row, backend)
        )
        right = block_toeplitz(
            native(column.copy(), backend), row=None if implicit else native(row.copy(), backend)
        )
        matrix = dense_grid(np.concatenate((row[:0:-1], column)), (3,), False)
        op = stx.hadamard(orient(left, orientation), orient(right, orientation))
        matrix = orient(matrix, orientation, dense=True) ** 2
        close(
            stx.compute(
                stx.apply(op, native(np.eye(matrix.shape[1], dtype=complex), backend)),
                limits=LIMITS,
                return_result=True,
            ),
            matrix,
        )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["bccb", "block_circulant"])
def test_periodic_schur_positive_queries(backend, kind):
    if kind == "bccb":
        kernel = np.array([[3.0, 0.2, 0.2], [0.1, 0.05, 0.05]])
        a, b = (bccb(native(kernel.copy(), backend), stx.positive_definite) for _ in range(2))
        matrix = dense_grid(kernel[..., None, None], (2, 3), True) ** 2
    else:
        kernel = np.array([[[3.0, 0.2], [0.2, 2.0]], [[0.1, 0.02], [0.02, 0.1]]])
        a, b = (
            block_circulant(native(kernel.copy(), backend), stx.positive_definite) for _ in range(2)
        )
        matrix = dense_grid(kernel, (2,), True) ** 2
    op = stx.hadamard(a, b)
    rhs = np.ones(len(matrix))
    result = stx.compute(
        queries(op, native(rhs, backend)), limits=LIMITS, check=False, return_result=True
    )
    for actual, expected in zip(result, references(matrix, rhs), strict=True):
        close(actual, expected)


@pytest.mark.parametrize(
    *representative_cases(("orientation", ORIENTATIONS), ("shift", [False, True]))
)
def test_hodlr_positive_weighted_sum_smoke(backend, shift, orientation):
    test_hodlr_positive_weighted_sum(backend, shift, orientation)


@pytest.mark.parametrize(
    *representative_cases(
        ("implicit", [False, True]),
        (
            "orientations",
            [
                pytest.param(
                    pair,
                    id=f"orientations{index}",
                    marks=() if pair[0] == "plain" or pair[1] == "plain" else pytest.mark.slow,
                )
                for index, pair in enumerate(product(ORIENTATIONS, repeat=2))
            ],
        ),
    )
)
def test_toeplitz_hadamard_orientations_smoke(backend, orientations, implicit):
    test_toeplitz_hadamard_orientations(backend, orientations, implicit)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "orientations",
            [
                pytest.param(
                    pair,
                    id=f"orientations{index}",
                    marks=() if pair[0] == "plain" or pair[1] == "plain" else pytest.mark.slow,
                )
                for index, pair in enumerate(product(ORIENTATIONS, repeat=2))
            ],
        ),
        ("kind", ["bccb", "bttb", "block_circulant", "block_toeplitz"]),
    )
)
def test_grid_hadamard_orientations_smoke(backend, kind, orientations):
    test_grid_hadamard_orientations(backend, kind, orientations)


@pytest.mark.parametrize(
    *representative_cases(
        ("weights", [(0.4, -1.3), (0.4 + 0.7j, -1.3j)]),
        ("general", [False, True]),
        ("orientation", ORIENTATIONS),
    )
)
def test_hodlr_factor_concatenation_smoke(backend, orientation, general, weights):
    test_hodlr_factor_concatenation(backend, orientation, general, weights)


@pytest.mark.parametrize(*representative_cases(("orientation", ORIENTATIONS)))
def test_toeplitz_schur_positive_queries_smoke(backend, orientation):
    test_toeplitz_schur_positive_queries(backend, orientation)


@pytest.mark.parametrize(*representative_cases(("kind", ["hodlr", "toeplitz"])))
def test_closure_jax_derivatives_smoke(kind):
    test_closure_jax_derivatives(kind)


@pytest.mark.parametrize(*representative_cases(("orientation", ORIENTATIONS)))
def test_block_toeplitz_implicit_and_rectangular_smoke(backend, orientation):
    test_block_toeplitz_implicit_and_rectangular(backend, orientation)


@pytest.mark.parametrize(*representative_cases(("kind", ["bccb", "block_circulant"])))
def test_periodic_schur_positive_queries_smoke(backend, kind):
    test_periodic_schur_positive_queries(backend, kind)
