"""Solves and log determinants on the kernel of a linear constraint."""

import dataclasses
import functools
import operator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, assert_ok_value, to_host_array

import structax as stx
from structax import Status, kernels
from structax.backends import backend_of
from structax.generic.constrained import _absolute, _read
from structax.ir import Builder, Value
from structax.ir.runtime import run
from structax.operators import Sparse

PSD = stx.positive_semidefinite


def chain(n, weights=None):
    """The graph Laplacian of a path, whose null space is the constant vectors."""
    step = np.diff(np.eye(n), axis=0)
    weights = np.ones(n - 1) if weights is None else weights
    return step.T @ (weights[:, None] * step)


def kernel_basis(c):
    _, values, right = np.linalg.svd(c)
    return right[np.sum(values > 1e-10 * values[0]) :].conj().T


def reference(a, c, b, d=None):
    """The answers from an explicit basis of the kernel, which Structax never forms."""
    z = kernel_basis(c)
    offset = 0 if d is None else np.linalg.pinv(c, rcond=1e-10) @ d
    inner = z.conj().T @ a @ z
    x = offset + z @ np.linalg.solve(inner, z.conj().T @ (b - a @ offset if d is not None else b))
    return x, np.linalg.slogdet(inner)[1]


def normal(rng, shape, complex_=False):
    x = rng.normal(size=shape)
    return x + 1j * rng.normal(size=shape) if complex_ else x


def answers(a, c, b, d=None, *, rank=None, limits=None, method=None):
    query = (
        stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=rank, method=method),
        stx.linalg.restricted_logdet(a, constraints=c, rank=rank),
    )
    return stx.results(query, limits=limits or stx.Limits())


# --- Values -------------------------------------------------------------------------------


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("declared", ["semidefinite", "hermitian"])
@pytest.mark.parametrize("values", [False, True])
def test_values_of_a_singular_matrix(backend, declared, values, complex_):
    rng = np.random.default_rng(0)
    factor, c = normal(rng, (6, 4), complex_), normal(rng, (2, 6), complex_)
    a = factor @ factor.conj().T
    b, d = normal(rng, (6, 3), complex_), normal(rng, (2, 3), complex_)
    kind = PSD if declared == "semidefinite" else stx.hermitian
    solution, volume = answers(
        stx.dense(backend.array(a), kind),
        stx.dense(backend.array(c)),
        backend.array(b),
        backend.array(d) if values else None,
    )
    expected = reference(a, c, b, d if values else None)
    assert_ok_value(solution, expected[0], rtol=0, atol=1e-11)
    assert_ok_value(volume, expected[1], rtol=0, atol=1e-11)
    image = c @ to_host_array(solution.value)
    np.testing.assert_allclose(image, d if values else np.zeros_like(d), atol=1e-12)


def test_the_constrained_point_minimizes_the_energy(backend):
    a, total = chain(5), np.ones((1, 5))
    b, d = np.arange(5.0), np.array([2.0])
    x = to_host_array(
        stx.compute(
            stx.linalg.constrained_solve(
                stx.dense(backend.array(a), PSD),
                backend.array(b),
                constraints=stx.dense(backend.array(total)),
                values=backend.array(d),
            )
        )
    )

    def energy(v):
        return v @ a @ v / 2 - b @ v

    step = np.random.default_rng(1).normal(size=(5, 20))
    step -= step.mean(axis=0)
    np.testing.assert_allclose(total @ x, d, atol=1e-13)
    assert all(energy(x + s) > energy(x) for s in step.T)
    # A jittered precision without the constraint gives a different point.
    assert np.linalg.norm(np.linalg.solve(a + 1e-6 * np.eye(5), b) - x) > 1


def test_indefinite_matrix_that_is_definite_on_the_kernel(backend):
    a = np.diag([-5.0, 1.0, 2.0, 3.0])
    c, b = np.eye(1, 4), np.ones(4)
    solution, volume = answers(
        stx.dense(backend.array(a), stx.hermitian), stx.dense(backend.array(c)), backend.array(b)
    )
    assert_ok_value(solution, [0, 1, 1 / 2, 1 / 3], rtol=0, atol=1e-14)
    assert_ok_value(volume, np.log(6), rtol=1e-14, atol=0)


def test_redundant_constraints_use_the_promised_rank(backend):
    rng = np.random.default_rng(2)
    a, c, b = chain(6), normal(rng, (2, 6)), normal(rng, (6, 2))
    mix, d = normal(rng, (4, 2)), normal(rng, (2, 2))
    expected = reference(a, c, b, d)
    solution, volume = answers(
        stx.dense(backend.array(a), PSD),
        stx.dense(backend.array(mix @ c)),
        backend.array(b),
        backend.array(mix @ d),
        rank=2,
    )
    assert_ok_value(solution, expected[0], rtol=0, atol=1e-11)
    assert_ok_value(volume, expected[1], rtol=0, atol=1e-11)


def test_constraint_that_leaves_no_freedom(backend):
    rng = np.random.default_rng(3)
    c, d = normal(rng, (4, 4)), normal(rng, 4)
    solution, volume = answers(
        stx.dense(backend.array(chain(4)), PSD),
        stx.dense(backend.array(c)),
        backend.array(np.ones(4)),
        backend.array(d),
    )
    assert_ok_value(solution, np.linalg.solve(c, d), rtol=0, atol=1e-12)
    assert_ok_value(volume, 0.0, rtol=0, atol=0)


def test_removing_exactly_the_null_space_gives_the_pseudo_determinant():
    with stx.use_backend("numpy"):
        step = np.diff(np.eye(7), axis=0)
        volume = stx.compute(
            stx.linalg.restricted_logdet(
                stx.dense(chain(7), PSD), constraints=stx.dense(3 * np.ones((1, 7)))
            )
        )
        factor = stx.compute(stx.linalg.log_pdet(stx.dense(step.T), rank=6))
        # The nonzero eigenvalues of a path of n nodes multiply to n.
        np.testing.assert_allclose([volume, factor], np.log(7), rtol=1e-13)


# --- Structure and cost -------------------------------------------------------------------


def banded_chain(array, n):
    main = np.full(n, 2.0)
    main[[0, -1]] = 1
    off = array(-np.ones(n - 1))
    return stx.banded((array(main), off, off), (0, 1, -1), PSD)


def sparse_chain(array, n):
    rows, columns = np.nonzero(chain(n))
    pattern = tuple(map(int, rows)), tuple(map(int, columns))
    return stx.sparsity.static_sparse(array(chain(n)[rows, columns]), *pattern, (n, n), PSD)


def grid(array, n):
    """The Neumann Laplacian of a grid is a Kronecker sum of chains."""
    left, right = (stx.dense(array(chain(k)), PSD) for k in (n // 5, 5))
    return stx.assume(stx.kron(left, stx.identity(5)) + stx.kron(stx.identity(n // 5), right), PSD)


def kronecker(array, n):
    """A null space of dimension 5 from one singular factor."""
    right = np.diag(np.arange(1.0, 6.0))
    return stx.kron(stx.dense(array(chain(n // 5)), PSD), stx.dense(array(right), PSD))


def blocks(array, n):
    return stx.block_diag(*(stx.dense(array(chain(k)), PSD) for k in (n // 2, n - n // 2)))


@pytest.mark.parametrize(
    "build,removed",
    [(banded_chain, 1), (sparse_chain, 1), (grid, 1), (blocks, 2), (kronecker, 5)],
)
def test_structured_matrices_are_never_formed(backend, build, removed):
    n = 40
    rng = np.random.default_rng(4)
    c, b, d = normal(rng, (removed, n)), normal(rng, n), normal(rng, removed)
    a = build(backend.array, n)
    dense = to_host_array(stx.to_dense(a))
    assert np.linalg.matrix_rank(dense) == n - removed
    limits = stx.Limits(max_dense_entries=n * max(removed, 10))
    solution, volume = answers(
        a, stx.dense(backend.array(c)), backend.array(b), backend.array(d), limits=limits
    )
    expected = reference(dense, c, b, d)
    assert_ok_value(solution, expected[0], rtol=1e-10, atol=1e-10)
    assert_ok_value(volume, expected[1], rtol=0, atol=1e-10)


def test_formation_limit_is_respected():
    with stx.use_backend("numpy"):
        n = 40
        total, b = stx.dense(np.ones((1, n))), np.ones(n)
        a = stx.assume(stx.dense(chain(n)), stx.hermitian)
        query = stx.linalg.constrained_solve(a, b, constraints=total)
        with pytest.raises(stx.PlanningError):
            stx.plan(query, limits=stx.Limits(max_dense_entries=n * n - 1))
        stx.plan(query, limits=stx.Limits(max_dense_entries=n * n))


@pytest.mark.parametrize("kind,factorization", [(PSD, "cholesky"), (stx.hermitian, "eigh")])
def test_solution_and_volume_share_one_large_factorization(kind, factorization):
    n = 30

    def large(query):
        # The small r × r factorizations have no dimension n.
        plan = stx.plan(query)
        return sum(i.op == factorization for i in plan._program.body)

    with stx.use_backend("numpy"):
        a, total = stx.dense(chain(n), kind), stx.dense(np.ones((1, n)))
        b = np.arange(float(n))
        solve = stx.linalg.constrained_solve(a, b, constraints=total)
        volume = stx.linalg.restricted_logdet(a, constraints=total)
        assert large((solve, volume)) == max(large(solve), large(volume))
        # The count detects a second factorization, as for an equal but separate matrix.
        other = stx.linalg.restricted_logdet(stx.dense(chain(n), kind), constraints=total)
        assert large((solve, other)) > large(solve)


def test_long_chain_keeps_the_accuracy_of_its_band():
    with stx.use_backend("numpy"):
        n = 20_000
        a = banded_chain(np.asarray, n)
        exact = np.cos(np.pi * (np.arange(n) + 0.5) * 3 / n)
        b = to_host_array(stx.compute(stx.apply(a, exact)))
        solution, volume = answers(a, stx.dense(np.ones((1, n))), b)
        assert_ok_value(solution, exact, rtol=0, atol=1e-9)
        assert_ok_value(volume, np.log(n), rtol=0, atol=1e-8)


@pytest.mark.parametrize("method", [stx.methods.CG, stx.methods.MINRES, stx.methods.GMRES])
def test_iterative_methods_only_apply_the_matrix(method):
    n = 20
    a, total = chain(n), np.ones((1, n))
    rng = np.random.default_rng(5)
    b, d = jnp.asarray(normal(rng, (n, 2))), jnp.ones((1, 2))
    operator = stx.linear(lambda v: jnp.asarray(a) @ v, (n, n), jnp.float64, PSD)
    query = stx.linalg.constrained_solve(
        operator, b, constraints=stx.dense(jnp.asarray(total)), values=d, method=method(rtol=1e-12)
    )
    answer = stx.results(query, limits=stx.Limits(max_dense_entries=n))
    assert_ok_value(
        answer, reference(a, total, np.asarray(b), np.ones((1, 2)))[0], rtol=0, atol=1e-8
    )
    few = stx.linalg.constrained_solve(
        operator, b, constraints=stx.dense(jnp.asarray(total)), method=method(max_iterations=1)
    )
    answer = stx.results(few, limits=stx.Limits(max_dense_entries=n))
    assert (np.asarray(answer.status) == Status.NOT_CONVERGED).all()
    assert np.isnan(answer.value).all()


# --- Failures -----------------------------------------------------------------------------


def failing_case(name):
    """The matrix, constraint, values and rank of each failure."""
    n = 6
    a, c, d, rank = chain(n), np.ones((1, n)), None, None
    separate = np.zeros((n, n))
    separate[:3, :3] = separate[3:, 3:] = chain(3)
    if name == "unremoved null direction":
        a = separate
    elif name == "constraint orthogonal to the null space":
        c = np.array([[1.0, -1.0, 0, 0, 0, 0]])
    elif name == "zero constraint":
        c = 0 * c
    elif name == "undeclared redundancy":
        c = np.vstack([c, 2 * c])
    elif name == "hidden rank":
        c, d, rank = np.eye(2, n), np.zeros(2), 1
    elif name == "incompatible values":
        c, d, rank = np.vstack([c, 2 * c]), np.array([1.0, 2.5]), 1
    elif name == "indefinite on the kernel":
        a = a - np.diag([3.0, 0, 0, 0, 0, 0])
    elif name == "not Hermitian":
        a = a + np.triu(np.ones((n, n)), 3)
    elif name == "null direction that the constraint never sees":
        a = np.diag([1.0, 2, 2, 1, 1, 1])
        a[1, 2] = a[2, 1] = 2
        c = np.eye(1, n)
    elif name == "skew behind a large entry":
        a[0, 0], a[2, 3] = 1e14, a[2, 3] + 0.4
    elif name == "square constraint of lower rank":
        c = np.eye(n)
        c[5] = c[0] + c[1]
    elif name == "zero matrix":
        a = 0 * a
    elif name == "nan matrix":
        a[1, 2] = np.nan
    elif name == "nan constraint":
        c[0, 1] = np.nan
    return a, c, d, rank


@pytest.mark.parametrize("kind", [PSD, stx.hermitian], ids=["semidefinite", "hermitian"])
@pytest.mark.parametrize(
    "name,status",
    [
        ("unremoved null direction", {Status.UNRESOLVED, Status.VIOLATED}),
        ("constraint orthogonal to the null space", {Status.UNRESOLVED, Status.VIOLATED}),
        ("zero constraint", {Status.VIOLATED}),
        ("undeclared redundancy", {Status.UNRESOLVED, Status.VIOLATED}),
        ("hidden rank", {Status.VIOLATED}),
        ("incompatible values", {Status.VIOLATED}),
        ("indefinite on the kernel", {Status.VIOLATED}),
        ("not Hermitian", {Status.VIOLATED}),
        ("null direction that the constraint never sees", {Status.UNRESOLVED, Status.VIOLATED}),
        ("skew behind a large entry", {Status.VIOLATED}),
        ("square constraint of lower rank", {Status.UNRESOLVED, Status.VIOLATED}),
        ("zero matrix", {Status.UNRESOLVED, Status.VIOLATED}),
        ("nan matrix", {Status.UNRESOLVED}),
        ("nan constraint", {Status.UNRESOLVED}),
    ],
)
def test_failures_mask_values_and_derivatives(autodiff_backend, name, status, kind):
    a, c, d, rank = failing_case(name)
    array = autodiff_backend.array
    b, values = array(np.arange(6.0)), None if d is None else array(d)

    def solve(x, c):
        return stx.linalg.constrained_solve(
            stx.dense(x, kind), b, constraints=stx.dense(c), values=values, rank=rank
        )

    def volume(x, c):
        return stx.linalg.restricted_logdet(stx.dense(x, kind), constraints=stx.dense(c), rank=rank)

    # The determinant does not depend on the values of the constraint.
    for query in (solve,) if name == "incompatible values" else (solve, volume):
        answer = stx.results(query(array(a), array(c)))
        assert int(answer.status) in {int(code) for code in status}
        assert np.isnan(to_host_array(answer.value)).all()

        def total(x, c, query=query):
            return stx.compute(query(x, c), errors="nan").sum()

        points = array(a), array(c)
        if autodiff_backend.name == "jax":
            gradient = jax.grad(total, argnums=(0, 1))(*points)
            tangent = jax.jvp(total, points, tuple(map(jnp.ones_like, points)))[1]
        else:
            import torch

            gradient = torch.func.grad(total, argnums=(0, 1))(*points)
            tangent = torch.func.jvp(total, points, tuple(map(torch.ones_like, points)))[1]
        for part in (*gradient, tangent):
            assert np.isnan(to_host_array(part)).all()


def stored(entries, kind, name):
    """One matrix in several stored forms, each promised to have the property `kind`."""
    rows, columns = np.nonzero(entries + entries.T)
    pattern, n = (tuple(map(int, rows)), tuple(map(int, columns))), len(entries)
    bands = tuple(jnp.asarray(np.diag(entries, k)) for k in (0, 1, -1))
    if name == "dense":
        return stx.dense(jnp.asarray(entries), kind)
    if name == "banded":
        return stx.banded(bands, (0, 1, -1), kind)
    if name == "sparse":
        return stx.sparsity.static_sparse(
            jnp.asarray(entries[rows, columns]), *pattern, (n, n), kind
        )
    half = jnp.asarray(entries / 2)
    if name == "dense sum":
        return stx.assume(stx.dense(half) + stx.dense(half), kind)
    if name == "banded sum":
        halves = stx.banded(tuple(b / 2 for b in bands), (0, 1, -1))
        shifted = stx.banded((bands[0] / 2 - 1, *(b / 2 for b in bands[1:])), (0, 1, -1))
        return stx.assume(halves + shifted + stx.identity(n), kind)
    if name == "sparse sum":
        rest = entries - np.eye(n)
        values = jnp.asarray(rest[rows, columns])
        sparse = stx.sparsity.static_sparse(values, *pattern, (n, n))
        return stx.assume(sparse + stx.diag(jnp.ones(n, entries.dtype)), kind)
    return stx.assume(stx.kron(stx.identity(1), stx.dense(jnp.asarray(entries))), kind)


STORED = ["dense", "banded", "sparse", "dense sum", "banded sum", "sparse sum", "kronecker"]
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


def assert_every_derivative_fails(value, points, *, jit):
    """Both modes have to mask every input of a failed query, eager and compiled."""
    wrap = jax.jit if jit else lambda f: f
    for i in range(len(points)):

        def partial(x, i=i):
            return value(*points[:i], x, *points[i + 1 :])

        gradient = wrap(jax.grad(partial))(points[i])
        tangent = wrap(lambda x, f=partial: jax.jvp(f, (x,), (jnp.ones_like(x),))[1])(points[i])
        assert np.isnan(np.asarray(gradient)).all(), i
        assert np.isnan(np.asarray(tangent)), i


def failed_total(queries, verify, limits=stx.Limits(max_dense_entries=100)):  # noqa: B008
    """The sum of the real parts of failed answers, as a function to differentiate."""
    values = stx.compute(queries, errors="nan", verify_residuals=verify, limits=limits)
    return sum(jnp.sum(jnp.real(v)) for v in jax.tree.leaves(values))


def statuses(queries, verify, limits=stx.Limits(max_dense_entries=100)):  # noqa: B008
    answers = stx.results(queries, verify_residuals=verify, limits=limits)
    for answer in answers:
        failed = np.broadcast_to(np.asarray(answer.status) != Status.OK, answer.status.shape)
        for part in jax.tree.leaves(answer.value):
            assert (np.isnan(np.asarray(part)) == failed).all() or not failed.all()
    return [np.asarray(answer.status).tolist() for answer in answers]


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", STORED)
def test_null_vector_inside_the_kernel_is_never_a_rounded_pivot(name, dtype, verify):
    """A pivot of [[2, 2], [2, 2]] rounds to a positive number, and A + E Eᴴ is as singular
    as A when the null vector vanishes on range(Cᴴ)."""
    entries = np.array([[1, 0, 0], [0, 2, 2], [0, 2, 2]], dtype)
    c, b = stx.dense(jnp.eye(1, 3, dtype=dtype)), jnp.asarray(np.eye(3, dtype=dtype)[2])

    def queries(entries, kind=PSD):
        a = stored(entries, kind, name)
        return stx.linalg.constrained_solve(a, b, constraints=c), stx.linalg.restricted_logdet(
            a, constraints=c
        )

    bad = {Status.UNRESOLVED, Status.VIOLATED}
    for kind in (PSD, stx.hermitian):
        assert set(statuses(queries(entries, kind), verify)) <= bad
        # A direction that A resolves is not confused with a null vector.
        good = entries + np.diag([0, 0, 0.25]).astype(dtype)
        assert statuses(queries(good, kind), verify) == [Status.OK, Status.OK]
    lower = stx.block([[stored(entries, PSD, name), c.H], [c, None]])
    rhs = jnp.ones(4, dtype)
    border = stx.solve(lower, rhs), stx.slogdet(lower), stx.logabsdet(lower)
    assert set(statuses(border, verify)) <= bad


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_null_vector_inside_the_kernel_has_no_derivative(dtype, verify, jit):
    c, b = stx.dense(jnp.eye(1, 3, dtype=dtype)), jnp.asarray(np.eye(3, dtype=dtype)[2])

    def value(main, off, b, name="point"):
        a = stx.banded((main, off, off), (0, 1, -1), PSD)
        if name == "volume":
            return failed_total(stx.linalg.restricted_logdet(a, constraints=c), verify)
        return failed_total(stx.linalg.constrained_solve(a, b, constraints=c), verify)

    main, off = jnp.array([1, 2, 2], dtype), jnp.array([0, 2], dtype)
    assert_every_derivative_fails(value, (main, off, b), jit=jit)
    volume = functools.partial(value, b=b, name="volume")
    assert_every_derivative_fails(lambda m, o: volume(m, o), (main, off), jit=jit)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("kind", [PSD, stx.hermitian], ids=["semidefinite", "hermitian"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", STORED)
def test_skew_part_is_found_next_to_a_large_entry(name, dtype, kind, verify):
    """The skew entry 0.4 is below the rounding of the first diagonal entry, while the
    eigenvalues on the kernel are above it."""
    large = 3e5 if dtype in (np.float32, np.complex64) else 1e14
    c, b = stx.dense(jnp.eye(1, 3, dtype=dtype)), jnp.asarray(np.eye(3, dtype=dtype)[2])

    def queries(entries):
        a = stored(entries.astype(dtype), kind, name)
        return stx.linalg.constrained_solve(a, b, constraints=c), stx.linalg.restricted_logdet(
            a, constraints=c
        )

    phase = 1j if np.issubdtype(dtype, np.complexfloating) else 1
    good = np.array([[large, 0, 0], [0, 2, 0.4 * phase], [0, 0.4 * np.conj(phase), 3]])
    assert statuses(queries(good), verify) == [Status.OK, Status.OK]
    for position, change in (((2, 1), 0.4), ((1, 2), 2.0)):
        bad = good.copy()
        bad[position] += change
        assert statuses(queries(bad), verify) == [Status.VIOLATED, Status.VIOLATED]
    if phase == 1j:
        # A Hermitian matrix has a real diagonal.
        bad = good + np.diag([0, 0.3j, 0])
        assert statuses(queries(bad), verify) == [Status.VIOLATED, Status.VIOLATED]


@pytest.mark.parametrize("verify", [True, False])
def test_complex_diagonal_is_not_hermitian(verify):
    c, b = stx.dense(jnp.eye(1, 3)), jnp.ones(3)
    for kind in (PSD, stx.hermitian):
        for change, expected in ((0, Status.OK), (0.4j, Status.VIOLATED)):
            a = stx.assume(stx.diag(jnp.array([1e14, 2 + change, 3])), kind)
            queries = (
                stx.linalg.constrained_solve(a, b, constraints=c),
                stx.linalg.restricted_logdet(a, constraints=c),
            )
            assert statuses(queries, verify) == [expected, expected]


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("name", ["dense", "banded"])
def test_skew_part_has_no_derivative(name, verify, jit):
    c, b = stx.dense(jnp.eye(1, 3)), jnp.ones(3)

    def value(main, upper, lower):
        if name == "banded":
            a = stx.banded((main, upper, lower), (0, 1, -1), PSD)
        else:
            a = stx.dense(jnp.diag(main) + jnp.diag(upper, 1) + jnp.diag(lower, -1), PSD)
        return failed_total(
            (
                stx.linalg.constrained_solve(a, b, constraints=c),
                stx.linalg.restricted_logdet(a, constraints=c),
            ),
            verify,
        )

    point = jnp.array([1e14, 2.0, 3.0]), jnp.array([0.0, 0.4]), jnp.array([0.0, 0.0])
    assert_every_derivative_fails(value, point, jit=jit)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("kind", [PSD, stx.hermitian], ids=["semidefinite", "hermitian"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_incompatible_values_are_found_next_to_a_large_load(dtype, kind, verify):
    """C C⁺ d = d does not depend on b, whose solution has rounding far above d."""
    load = 2.0**30 if dtype in (np.float32, np.complex64) else 2.0**60
    c = stx.dense(jnp.asarray(np.eye(3, dtype=dtype)[[0, 0]]))
    b = jnp.asarray(load * np.eye(3, dtype=dtype)[:, [1, 1, 2]])
    d = jnp.asarray(np.array([[1, 1, 2], [-1, 1, 2]], dtype))
    a = stx.dense(jnp.eye(3, dtype=dtype), kind)
    query = stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=1)
    answer = stx.results(query, verify_residuals=verify)
    assert np.asarray(answer.status).tolist() == [Status.VIOLATED, Status.OK, Status.OK]
    assert np.isnan(np.asarray(answer.value)[:, 0]).all()
    exact = np.asarray(b) + np.outer([1, 0, 0], [0, 1, 2])
    np.testing.assert_allclose(np.asarray(answer.value)[:, 1:], exact[:, 1:], rtol=1e-6)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_incompatible_values_have_no_derivative(dtype, verify, jit):
    load = 2.0**30 if dtype == np.float32 else 2.0**60

    def value(a, c, b, d):
        a = stx.dense(a, PSD)
        query = stx.linalg.constrained_solve(a, b, constraints=stx.dense(c), values=d, rank=1)
        return failed_total(query, verify)

    eye = jnp.eye(3, dtype=dtype)
    point = eye, eye[jnp.array([0, 0])], load * eye[1], jnp.array([1, -1], dtype)
    assert_every_derivative_fails(value, point, jit=jit)


def row_constraint(entries, form):
    """One constraint matrix with its entries stored, or as a structured operator."""
    c = stx.dense(jnp.asarray(entries))
    m, n = entries.shape
    rows, columns = np.nonzero(entries)
    values = jnp.asarray(entries[rows, columns])
    halves = [stx.dense(jnp.asarray(part)) for part in np.split(entries, 2, axis=1)]
    return {
        "dense": lambda: c,
        "product": lambda: stx.dense(jnp.eye(m, dtype=entries.dtype)) @ c,
        "block": lambda: stx.block([halves]),
        "adjoint": lambda: stx.block([[part.H] for part in halves]).H,
        "sum": lambda: 3 * c - 2 * stx.dense(jnp.asarray(entries)),
        "sparse": lambda: stx.sparse(values, rows, columns, (m, n)),
        "static": lambda: stx.sparsity.static_sparse(
            values, tuple(map(int, rows)), tuple(map(int, columns)), (m, n)
        ),
        "linear": lambda: stx.linear(lambda v: jnp.asarray(entries) @ v, (m, n), entries.dtype),
        "cancelling sum": lambda: cancelling_sum(jnp.asarray(entries)),
        "cancelling product": lambda: cancelling_product(entries),
        "repeated": lambda: stx.sparse(*repeated_entries(entries), (m, n)),
        "static repeated": lambda: static_repeated(jnp.asarray(entries)),
    }[form]()


def cancelling_sum(entries):
    """C + T − T, where T only reads the first entry of x."""
    extra = jnp.zeros_like(entries).at[1:, 0].set(1)
    return stx.dense(entries + extra) - stx.dense(extra)


def cancelling_product(entries):
    """(C H) H⁻¹, where C H reads the first entry of x in two terms that cancel."""
    mix = np.eye(entries.shape[1], dtype=entries.dtype)
    mix[:2, :2] = [[1, 1], [1, -1]]
    inverse = mix.copy()
    inverse[:2, :2] /= 2
    return stx.dense(jnp.asarray(entries @ mix)) @ stx.dense(jnp.asarray(inverse))


def repeated_entries(entries):
    """Coordinates of C with a one and a minus one added to the first entry of each row."""
    m, n = entries.shape
    rows = np.concatenate((np.tile(np.arange(m), 2), np.repeat(np.arange(m), n)))
    columns = np.concatenate((np.zeros(2 * m, int), np.tile(np.arange(n), m)))
    ones = jnp.ones(m, entries.dtype)
    return jnp.concatenate((ones, -ones, jnp.ravel(jnp.asarray(entries)))), rows, columns


def static_repeated(entries):
    values, rows, columns = repeated_entries(entries)
    pattern = tuple(map(int, rows)), tuple(map(int, columns))
    return stx.sparsity.static_sparse(values, *pattern, entries.shape)


def answered(queries, verify, jit):
    """Statuses and values, from an eager or a compiled call."""

    def run():
        answers = stx.results(queries(), verify_residuals=verify)
        return [(answer.status, answer.value) for answer in answers]

    return (jax.jit(run) if jit else run)()


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("form", "turned"),
    [("dense", False), ("block", False), ("dense", True), ("block", True), ("product", True)],
)
def test_incompatible_values_are_found_next_to_a_long_row(turned, form, dtype, verify, jit):
    """The length of one row says nothing about the rounding of two short equal rows."""
    single = dtype in (np.float32, np.complex64)
    long = 2.0**16 if single else 2.0**44
    frame = np.eye(4)
    if turned:
        # Every point that meets the long row is rounded in the direction of the others.
        frame = np.linalg.qr(normal(np.random.default_rng(14), (4, 4)))[0]
    entries = (frame[:, [0, 1, 1]] * [long, 1, 1]).T.astype(dtype)
    a, c = stx.dense(jnp.eye(4, dtype=dtype), PSD), row_constraint(entries, form)
    d = jnp.asarray(np.array([[0, 0, 0, long], [1, 1, 1, 1], [1, 1.0625, 1.015625, 1]], dtype))

    def queries():
        b = jnp.zeros((4, 4), dtype)
        return (stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=2),)

    ((status, value),) = answered(queries, verify, jit)
    assert np.asarray(status).tolist() == [Status.OK, Status.VIOLATED, Status.VIOLATED, Status.OK]
    assert np.isnan(np.asarray(value)[:, 1:3]).all()
    exact = np.stack((frame[:, 1], frame[:, 0] + frame[:, 1]), axis=1)
    tolerance = 100 * np.finfo(dtype).eps
    np.testing.assert_allclose(np.asarray(value)[:, [0, 3]], exact, atol=tolerance)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
def test_incompatible_values_are_found_next_to_a_large_value(dtype, verify, jit):
    """One large value neither hides nor causes a difference between two small ones."""
    large = 2.0**24 if dtype in (np.float32, np.complex64) else 2.0**52
    c = stx.dense(jnp.asarray(np.eye(4, dtype=dtype)[[0, 1, 1]]))
    a, b = stx.dense(jnp.eye(4, dtype=dtype), PSD), jnp.zeros((4, 2), dtype)
    d = jnp.asarray(np.array([[large, large], [1, 1], [1, 1.0625]], dtype))

    def queries():
        return (stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=2),)

    ((status, value),) = answered(queries, verify, jit)
    assert np.asarray(status).tolist() == [Status.OK, Status.VIOLATED]
    np.testing.assert_allclose(np.asarray(value)[:, 0], [large, 1, 0, 0], rtol=1e-6)


def assert_difference_is_found(c, d, x, rank, verify, jit):
    """The values d are compatible, and no longer are once the last one changes."""
    n = len(x)
    a, b = stx.dense(jnp.eye(n, dtype=d.dtype), PSD), jnp.zeros((n, 2), d.dtype)
    d = jnp.asarray(np.stack((d, d + 0.0625 * np.eye(len(d), dtype=d.dtype)[-1]), axis=1))

    def queries():
        return (stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=rank),)

    ((status, value),) = answered(queries, verify, jit)
    assert np.asarray(status).tolist() == [Status.OK, Status.VIOLATED]
    assert np.isnan(np.asarray(value)[:, 1]).all()
    np.testing.assert_allclose(np.asarray(value)[:, 0], x, rtol=1e-6)


CANCELLING = ["cancelling sum", "cancelling product", "repeated", "static repeated"]
STRUCTURED = ["block", "product", "adjoint", "sum", "sparse", "static", "linear", *CANCELLING]


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("form", ["dense", "block", "product"])
def test_incompatible_values_are_found_next_to_a_large_correction(form, dtype, verify, jit):
    """The rounding of a huge value in a long row is corrected in that row alone."""
    single = dtype in (np.float32, np.complex64)
    large = 1.78125 * 2.0**48 if single else 1.8125 * 2.0**104
    entries = np.array([7, 1, 1], dtype)[:, None] * np.eye(4, dtype=dtype)[[0, 1, 1]]
    d, x = np.array([large, 1, 1], dtype), np.array([large / 7, 1, 0, 0])
    assert_difference_is_found(row_constraint(entries, form), d, x, 2, verify, jit)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("form", STRUCTURED)
def test_large_value_does_not_hide_a_difference_in_a_structured_constraint(
    form, dtype, verify, jit
):
    """A row only adds the entries of x that it reads, whatever stores the constraint."""
    large = 2.0**23 if dtype in (np.float32, np.complex64) else 2.0**52
    entries = np.eye(4, dtype=dtype)[[0, 1, 1]]
    d, x = np.array([large, 1, 1], dtype), np.array([large, 1, 0, 0])
    assert_difference_is_found(row_constraint(entries, form), d, x, 2, verify, jit)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("form", ["kron", "direct_sum", "banded", "triangular"])
def test_large_value_does_not_hide_a_difference_in_a_square_constraint(form, dtype, verify, jit):
    """The rows e₀, e₀, e₂ and e₂, as the parts of four structures."""
    large = 2.0**23 if dtype in (np.float32, np.complex64) else 2.0**52
    pair = stx.dense(jnp.asarray(np.array([[1, 0], [1, 0]], dtype)))
    entries = jnp.asarray(np.eye(4, dtype=dtype)[[0, 0, 2, 2]])
    c = {
        "kron": lambda: stx.kron(stx.dense(jnp.eye(2, dtype=dtype)), pair),
        "direct_sum": lambda: stx.block_diag(pair, pair),
        "banded": lambda: stx.banded((jnp.diag(entries), jnp.diag(entries, -1)), (0, -1)),
        "triangular": lambda: stx.triangular(entries, lower=True),
    }[form]()
    d, x = np.array([large, large, 1, 1], dtype), np.array([large, 0, 1, 0])
    assert_difference_is_found(c, d, x, 2, verify, jit)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "form", ["circulant", "toeplitz", "product", "mapped circulant", "mapped toeplitz"]
)
def test_transform_rounding_does_not_decide_a_constraint(form, dtype, verify, jit):
    """An FFT rounds the small rows of C x at the size of the large ones, which neither
    refutes compatible values nor hides a difference."""
    large = 2.0**23 if dtype in (np.float32, np.complex64) else 2.0**52
    column = jnp.asarray(np.array([1, 0, 1, 0], dtype))
    c = {
        "circulant": lambda: stx.circulant(column),
        "toeplitz": lambda: symmetric_toeplitz(column),
        "product": lambda: stx.diag(jnp.ones(4, dtype)) @ symmetric_toeplitz(column),
        "mapped circulant": lambda: stx.structures.mapped_direct_sum(stx.circulant, column[None]),
        "mapped toeplitz": lambda: stx.structures.mapped_direct_sum(
            symmetric_toeplitz, column[None]
        ),
    }[form]()
    d, x = np.array([large, 1, large, 1], dtype), np.array([large, 1, large, 1]) / 2
    assert_difference_is_found(c, d, x, 2, verify, jit)


def symmetric_toeplitz(column):
    return stx.toeplitz(column, row=column)


@pytest.mark.parametrize("build", [stx.circulant, symmetric_toeplitz])
def test_mapped_blocks_are_formed_one_at_a_time(build):
    """A limit that admits one block also admits the check of every block."""
    large, columns = 2.0**52, jnp.array([[1.0, 0, 1, 0], [2.0, 0, 2, 0]])
    c = stx.structures.mapped_direct_sum(build, columns)
    good = jnp.array([large, 1, large, 1, 2, 2, 2, 2])
    d = jnp.stack((good, good.at[3].set(1.0625)), axis=1)
    a = stx.dense(jnp.eye(8), PSD)
    query = stx.linalg.constrained_solve(
        a, jnp.zeros((8, 2)), constraints=c, values=d, rank=4, method=stx.methods.CG()
    )
    answer = stx.results(query, limits=stx.Limits(max_dense_entries=16))
    assert np.asarray(answer.status).tolist() == [Status.OK, Status.VIOLATED]
    expected = [large / 2, 0.5, large / 2, 0.5, 0.5, 0.5, 0.5, 0.5]
    np.testing.assert_allclose(np.asarray(answer.value)[:, 0], expected, rtol=1e-12)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("form", ["sum", "mapped"])
def test_incompatible_values_of_a_cancelling_or_mapped_constraint_have_no_derivative(
    form, verify, jit
):
    large = 2.0**52
    if form == "sum":
        build, entries, d = cancelling_sum, jnp.eye(4)[jnp.array([0, 1, 1])], [large, 1, 1.0625]
    else:
        build = functools.partial(stx.structures.mapped_direct_sum, stx.circulant)
        entries, d = (
            jnp.array([[1.0, 0, 1, 0]] * 2),
            [large, 1, large, 1] + [large, 1, large, 1.0625],
        )

    def value(c, b, d):
        c = build(c)
        a = stx.dense(jnp.eye(len(b)), PSD)
        rank = 2 if form == "sum" else 4
        query = stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=rank)
        return failed_total(query, verify)

    point = entries, jnp.zeros(4 if form == "sum" else 8), jnp.array(d)
    assert_every_derivative_fails(value, point, jit=jit)


@pytest.mark.parametrize("form", CANCELLING)
def test_constraint_is_not_formed_beyond_the_limit(form):
    """The check of C x = d does not form a matrix that the limit excludes."""
    c = row_constraint(np.eye(4)[[0, 1, 1]], form)
    a, b, d = stx.dense(jnp.eye(4), PSD), jnp.zeros(4), jnp.ones(3)
    query = stx.linalg.constrained_solve(
        a, b, constraints=c, values=d, rank=2, method=stx.methods.CG()
    )
    with pytest.raises(stx.PlanningError, match="max_dense_entries is 0"):
        stx.results(query, limits=stx.Limits(max_dense_entries=0))
    assert stx.results(query, limits=stx.Limits(max_dense_entries=12)).ok


@pytest.mark.parametrize("build", ["dense", "circulant", "mapped"])
def test_matrix_free_constraint_needs_no_formation(build):
    """Constraints whose pseudoinverse forms nothing are still solved at a limit of zero."""
    column = jnp.array([1.0, 0, 1, 0])
    c = {
        "dense": lambda: stx.dense(jnp.eye(4)[jnp.array([0, 1, 0, 1])] * 2),
        "circulant": lambda: stx.circulant(column),
        "mapped": lambda: stx.structures.mapped_direct_sum(stx.circulant, column[None]),
    }[build]()
    a, b, d = stx.dense(jnp.eye(4), PSD), jnp.zeros(4), jnp.array([4.0, 1, 4, 1])
    query = stx.linalg.constrained_solve(
        a, b, constraints=c, values=d, rank=2, method=stx.methods.CG()
    )
    answer = stx.results(query, limits=stx.Limits(max_dense_entries=0))
    x = [2, 0.5, 0, 0] if build == "dense" else [2, 0.5, 2, 0.5]
    assert_ok_value(answer, np.array(x), rtol=0, atol=1e-12)


SUMS = {
    # The small terms are lost in float32, and the large ones overflow int32.
    "float32": (np.array([1, 2**27, 1, -(2**27), 1], np.float32), 2),
    "int32": (np.array([1, 2**30, 2**30, 2**30, 2**30, 1], np.int32), 2**32 + 1),
}


def summed_constraint(values, form):
    """The matrix [[v₀, 0], [v₁ + v₂ + …, 0]] in the precision of v."""
    count = len(values)
    rows, columns = (0,) + (1,) * (count - 1), (0,) * count
    places = np.eye(2, dtype=values.dtype)[list(rows)].T
    if form == "sparse":
        return stx.sparse(jnp.asarray(values), np.array(rows), np.array(columns), (2, 2))
    if form == "static":
        return stx.sparsity.static_sparse(jnp.asarray(values), rows, columns, (2, 2))
    if form == "sum":
        first = np.eye(1, 2, dtype=values.dtype)
        terms = (places[:, [i]] * values[i] @ first for i in range(count))
        return functools.reduce(operator.add, (stx.dense(jnp.asarray(t)) for t in terms))
    ones = jnp.asarray(np.outer(np.ones(count), [1, 0]).astype(values.dtype))
    weighted = jnp.asarray(places * values)
    if form == "linear":
        return stx.linear(lambda v: weighted @ (ones @ v), (2, 2), values.dtype)
    if form == "mapped":
        build = lambda a, b: stx.dense(a) @ stx.dense(b)  # noqa: E731
        return stx.structures.mapped_direct_sum(build, weighted[None], ones[None])
    return stx.dense(weighted) @ stx.dense(ones)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("kind", SUMS)
@pytest.mark.parametrize("form", ["sparse", "static", "sum", "product", "mapped", "linear"])
def test_constraint_is_added_in_the_precision_of_the_values(form, kind, verify, jit):
    """C x = d is decided for the C that multiplies a float64 x, whatever stores C."""
    values, total = SUMS[kind]
    c, d = summed_constraint(values, form), jnp.array([[1.0, 1.0], [1.0, total]])

    def queries():
        a, b = stx.dense(jnp.eye(2), PSD), jnp.zeros((2, 2))
        return (stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=1),)

    ((status, value),) = answered(queries, verify, jit)
    assert np.asarray(status).tolist() == [Status.VIOLATED, Status.OK]
    np.testing.assert_allclose(np.asarray(value)[:, 1], [1, 0], atol=1e-12)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("values", [False, True])
def test_kernel_belongs_to_the_sum_in_the_precision_of_the_values(values, jit):
    """The row [1, 2²⁷ + 1 − 2²⁷] is [1, 1], and adds up to [1, 0] in float32."""
    weight = jnp.array([1.0, 2.0])

    def total(entries, b, d, a, dtype):
        rows, columns = np.zeros(4, int), np.array([0, 1, 1, 1])
        c = stx.sparse(entries.astype(dtype), rows, columns, (1, 2))
        query = stx.linalg.constrained_solve(
            stx.dense(a, PSD), b, constraints=c, values=d if values else None, rank=1
        )
        return weight @ stx.compute(query, verify_residuals=False)

    entries = jnp.array([1.0, 2**27, 1, -(2**27)])
    point = entries, jnp.array([1.0, 3.0]), jnp.array([2.0]), jnp.diag(jnp.array([2.0, 3.0]))
    lower, exact = (functools.partial(total, dtype=t) for t in (jnp.float32, jnp.float64))
    wrap = jax.jit if jit else lambda f: f
    reverse = wrap(jax.value_and_grad(lower, argnums=(0, 1, 2, 3)))(*point)
    expected = jax.value_and_grad(exact, argnums=(0, 1, 2, 3))(*point)
    jax.tree.map(functools.partial(np.testing.assert_allclose, atol=1e-5), reverse, expected)
    change = tuple(jnp.ones_like(p) for p in point)
    forward = wrap(lambda *x: jax.jvp(lower, x, change)[1])(*point)
    np.testing.assert_allclose(forward, jax.jvp(exact, point, change)[1], atol=1e-5)


LOST = np.array([1, 2**27, 1, -(2**27)], np.float32)
ROW = (0, 0, 0, 0), (0, 1, 1, 1)


def summed_row(values, form):
    """The row [v₀, v₁ + v₂ + v₃] of a constraint that stores each term."""
    rows, columns = ROW
    if form == "sparse":
        return stx.sparse(values, np.array(rows), np.array(columns), (1, 2))
    if form == "static":
        return stx.sparsity.static_sparse(values, rows, columns, (1, 2))
    if form == "adjoint":
        return stx.sparsity.static_sparse(values, columns, rows, (2, 1)).H
    if form == "mapped":
        build = lambda v: stx.sparsity.static_sparse(v, rows, columns, (1, 2))  # noqa: E731
        return stx.structures.mapped_direct_sum(build, values[None])
    ones, places = jnp.ones((1, 4), values.dtype), jnp.eye(2, dtype=values.dtype)[np.array(columns)]
    weighted = values[:, None] * places
    if form == "sum":
        return functools.reduce(operator.add, (stx.dense(weighted[i : i + 1]) for i in range(4)))
    if form == "linear":
        return stx.linear(lambda x: ones @ (weighted @ x), (1, 2), values.dtype)
    return stx.dense(ones) @ stx.dense(weighted)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize(
    "form", ["sparse", "static", "adjoint", "sum", "product", "mapped", "linear"]
)
def test_volume_belongs_to_the_sum_in_the_precision_of_the_result(form, verify, jit):
    """The row [1, 2²⁷ + 1 − 2²⁷] is [1, 1], and adds up to [1, 0] in float32."""
    c = summed_row(jnp.asarray(LOST), form)
    above, below = (stx.block([[c], [stx.dense(jnp.array([row]))]]) for row in ([1.0, 0], [1.0, 1]))
    a = jnp.diag(jnp.array([2.0, 3.0]))

    def queries():
        volume = functools.partial(stx.linalg.restricted_logdet, stx.dense(a, PSD))
        return (
            volume(constraints=c, rank=1),
            volume(constraints=above, rank=2),
            volume(constraints=below, rank=2),
        )

    line, point, redundant = answered(queries, verify, jit)
    assert line[0] == point[0] == Status.OK
    np.testing.assert_allclose(line[1], np.log(2.5), atol=1e-6)
    assert point[1] == 0
    assert redundant[0] != Status.OK
    assert np.isnan(redundant[1])


def assert_dual_derivatives(function, exact, point, change, *, jit):
    """The value, the JVP and the VJP of `exact`, where both derivatives pair to one number."""
    wrap = jax.jit if jit else lambda f: f
    value, forward = wrap(lambda x, dx: jax.jvp(function, x, dx))(point, change)
    expected, expected_forward = jax.jvp(exact, point, change)
    np.testing.assert_allclose(value, expected, atol=1e-5)
    np.testing.assert_allclose(forward, expected_forward, atol=1e-5)
    weight = jnp.arange(1.0, 1 + value.size).reshape(value.shape)
    reverse = wrap(lambda *x: jax.vjp(function, *x)[1](weight))(*point)
    expected_reverse = jax.vjp(exact, *point)[1](weight)
    assert [g.dtype for g in reverse] == [p.dtype for p in point]
    jax.tree.map(
        functools.partial(np.testing.assert_allclose, atol=1e-5), reverse, expected_reverse
    )
    paired = sum(
        np.vdot(np.float64(g), np.float64(t)) for g, t in zip(reverse, change, strict=True)
    )
    np.testing.assert_allclose(paired, np.vdot(weight, forward), atol=1e-5)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize(
    ("lost", "form"),
    [
        ("value", "sparse"),
        ("value", "static"),
        ("value", "sum"),
        ("value", "product"),
        ("change", "static"),
        ("change", "mapped"),
    ],
)
def test_volume_derivatives_add_the_constraint_in_the_precision_of_the_result(
    lost, form, verify, jit
):
    """Either C or dC is the row that float32 adds up to [1, 0]."""
    other = np.array([1, 0, 0, 0], np.float32)
    entries, change = (LOST, other) if lost == "value" else (other, LOST)

    def volume(entries, a, dtype):
        c = summed_row(entries.astype(dtype), form)
        query = stx.linalg.restricted_logdet(stx.dense(a, PSD), constraints=c, rank=1)
        return stx.compute(query, verify_residuals=verify)

    point = jnp.asarray(entries), jnp.array([[2.0, 1.0], [1.0, 3.0]])
    direction = jnp.asarray(change), jnp.array([[1.0, 0.5], [0.5, -1.0]])
    lower, exact = (functools.partial(volume, dtype=t) for t in (jnp.float32, jnp.float64))
    assert_dual_derivatives(lower, exact, point, direction, jit=jit)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("values", [False, True])
@pytest.mark.parametrize("form", ["sparse", "static", "adjoint", "mapped"])
def test_change_of_the_constraint_is_added_in_the_precision_of_the_values(
    form, values, verify, jit
):
    """dC = [0, 2²⁷ + 1 − 2²⁷] turns the kernel of [1, 0], and adds up to zero in float32."""

    def point_of(entries, b, d, dtype):
        c, d = summed_row(entries.astype(dtype), form), d if values else None
        query = stx.linalg.constrained_solve(
            stx.dense(jnp.eye(2), PSD), b, constraints=c, values=d, rank=1
        )
        return stx.compute(query, verify_residuals=verify)

    lower, exact = (functools.partial(point_of, dtype=t) for t in (jnp.float32, jnp.float64))
    entries = jnp.array([1, 0, 0, 0], jnp.float32)
    change = jnp.asarray(LOST * np.array([0, 1, 1, 1], np.float32))
    b, d = jnp.array([0.0, 1.0]), jnp.array([2.0 if values else 0.0])
    assert_dual_derivatives(lower, exact, (entries, b, d), (change, b, d), jit=jit)
    if not values:
        wrap = jax.jit if jit else lambda f: f
        x, dx = wrap(lambda v, dv: jax.jvp(lambda v: lower(v, b, d), (v,), (dv,)))(entries, change)
        np.testing.assert_allclose([x, dx], [[0, 1], [-1, 0]], atol=1e-7)
        gradient = wrap(jax.grad(lambda v: lower(v, b, d)[0]))(entries)
        np.testing.assert_allclose(gradient, [0, -1, -1, -1], atol=1e-7)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("kind", ["solve", "volume"])
def test_change_of_the_coefficient_is_added_in_the_precision_of_the_values(kind, verify, jit):
    """dA adds 2²⁷ + 1 − 2²⁷ to one entry of a float32 A, next to a float64 constraint."""
    pattern = (0, 1, 1, 1, 1), (0, 1, 1, 1, 1)

    def answer(entries, b, dtype):
        a = stx.sparsity.static_sparse(entries.astype(dtype), *pattern, (2, 2), PSD)
        c = stx.dense(jnp.ones((1, 2)))
        if kind == "solve":
            query = stx.linalg.constrained_solve(a, b, constraints=c)
        else:
            query = stx.linalg.restricted_logdet(a, constraints=c)
        return stx.compute(query, verify_residuals=verify)

    lower, exact = (functools.partial(answer, dtype=t) for t in (jnp.float32, jnp.float64))
    point = jnp.array([2, 3, 0, 0, 0], jnp.float32), jnp.array([1.0, 3.0])
    change = jnp.array([0, 0, 2**27, 1, -(2**27)], jnp.float32), jnp.array([0.5, -1.0])
    assert_dual_derivatives(lower, exact, point, change, jit=jit)


@pytest.mark.parametrize("kind", SUMS)
@pytest.mark.parametrize("static", [False, True])
def test_repeated_coordinates_are_promoted_before_they_are_added(static, kind):
    values, total = SUMS[kind]
    rows = np.array([0] + [1] * (len(values) - 1), np.int32)
    inputs = values, rows, np.zeros_like(rows)
    slots = tuple(Value(v.shape, v.dtype) for v in inputs)
    with Builder(slots, dense_entry_limit=0) as builder:
        if static:
            c = summed_constraint(values, "static")
            c = dataclasses.replace(c, values=slots[0])
        else:
            c = stx.sparse(*slots, (2, 2))
        read = _read(c, np.dtype(np.float64))
        program = builder.finish((read.matvec(kernels.eye(n=2, dtype=np.float64)),))
    (entries,) = (r.value for r in run(program, inputs, backend_of(values)))
    np.testing.assert_array_equal(entries, [[1, 0], [total, 0]])


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_repeated_coordinates_are_added_without_formation(seed, turned, static):
    """Beyond the limit, each coordinate of a sparse constraint keeps one sum."""
    rng = np.random.default_rng(seed)
    rows, columns = rng.integers(0, 3, 12), rng.integers(0, 4, 12)
    rows, columns = rows.astype(np.int32), columns.astype(np.int32)
    values = rng.integers(-2, 3, 12).astype(np.float64)
    # At least one sum cancels.
    rows[1], columns[1], values[:2] = rows[0], columns[0], [1, -1]
    expected = np.zeros((3, 4))
    np.add.at(expected, (rows, columns), values)
    expected = expected.T if turned else expected
    inputs = values, rows, columns
    slots = tuple(Value(v.shape, v.dtype) for v in inputs)
    with Builder(slots, dense_entry_limit=0) as builder:
        if static:
            pattern = tuple(map(int, rows)), tuple(map(int, columns))
            c = stx.sparsity.static_sparse(slots[0], *pattern, (3, 4))
        else:
            c = stx.sparse(*slots, (3, 4))
        read = _read(c.T if turned else c, np.dtype(np.float64))
        bound = _absolute(read).matvec(kernels.eye(n=read.shape[1], dtype=np.float64))
        program = builder.finish(
            (read.matvec(kernels.eye(n=read.shape[1], dtype=np.float64)), bound)
        )
    assert isinstance(read, Sparse)
    entries, sizes = (r.value for r in run(program, inputs, backend_of(values)))
    np.testing.assert_array_equal(entries, expected)
    np.testing.assert_array_equal(sizes, np.abs(expected))


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("last", [1.0625, 1.015625])
def test_incompatible_values_next_to_a_long_row_have_no_derivative(last, dtype, verify, jit):
    long = 2.0**16 if dtype == np.float32 else 2.0**44
    eye = np.eye(4, dtype=dtype)

    def value(a, c, b, d):
        a, c = stx.dense(a, PSD), stx.dense(c)
        query = stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=2)
        return failed_total(query, verify)

    c = np.array([long, 1, 1], dtype)[:, None] * eye[[0, 1, 1]]
    point = tuple(map(jnp.asarray, (eye, c, 0 * eye[0], np.array([0, 1, last], dtype))))
    assert_every_derivative_fails(value, point, jit=jit)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
def test_failed_rank_of_a_square_constraint_masks_the_constant_volume(dtype, verify, jit):
    """The volume on an empty kernel is constant, and its gradient is zero only if the
    constraint has the rank that makes the kernel empty."""
    a = jnp.asarray(chain(3).astype(dtype))
    good = jnp.asarray(np.array([[1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype))

    def volume(a, c):
        query = stx.linalg.restricted_logdet(stx.dense(a, PSD), constraints=stx.dense(c), rank=3)
        return failed_total(query, verify)

    wrap = jax.jit if jit else lambda f: f
    for c, check in ((good, lambda g: (g == 0).all()), (good.at[2, 2].set(0), np.isnan)):
        gradient = wrap(jax.grad(volume, argnums=(0, 1)))(a, c)
        tangent = wrap(lambda a, c: jax.jvp(volume, (a, c), (a, c))[1])(a, c)
        for part in (volume(a, c), *gradient, tangent):
            assert np.all(check(np.asarray(part)))


@pytest.mark.parametrize("kind", [PSD, stx.hermitian], ids=["semidefinite", "hermitian"])
def test_a_failed_column_leaves_the_others_alone(backend, kind):
    a, c = chain(6), np.vstack([np.ones(6), 2 * np.ones(6)])
    b = np.random.default_rng(6).normal(size=(6, 3))
    d = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.1]])
    broken = b.copy()
    broken[2, 1] = np.nan
    answer, _ = answers(
        stx.dense(backend.array(a), kind),
        stx.dense(backend.array(c)),
        backend.array(broken),
        backend.array(d),
        rank=1,
    )
    status = [int(code) for code in to_host_array(answer.status)]
    assert status == [Status.OK, Status.UNRESOLVED, Status.VIOLATED]
    value = to_host_array(answer.value)
    assert_close(value[:, 0], reference(a, c, b, d)[0][:, 0], rtol=0, atol=1e-12)
    assert np.isnan(value[:, 1:]).all()


@pytest.mark.parametrize("kind", [PSD, stx.hermitian], ids=["semidefinite", "hermitian"])
@pytest.mark.parametrize("scale", [1e-200, 1e-70, 1e70])
def test_scales_of_matrix_and_constraint_do_not_matter(backend, kind, scale):
    a, c, b = chain(6), np.ones((1, 6)), np.arange(6.0)
    expected = reference(a, c, b)
    solution, volume = answers(
        stx.dense(backend.array(scale * a), kind),
        stx.dense(backend.array(1e-60 * c)),
        backend.array(scale * b),
    )
    assert_ok_value(solution, expected[0], rtol=0, atol=1e-12)
    assert_ok_value(volume, expected[1] + 5 * np.log(scale), rtol=1e-12, atol=0)


def test_single_precision_reports_what_it_cannot_resolve(backend):
    def solve(n):
        a = banded_chain(lambda v: backend.array(v.astype(np.float32)), n)
        b = np.cos(np.pi * (np.arange(n) + 0.5) / n).astype(np.float32)
        total = stx.dense(backend.array(np.ones((1, n), np.float32)))
        return answers(a, total, backend.array(b)), b

    (solution, volume), b = solve(30)
    assert_ok_value(volume, np.log(30), rtol=1e-4, atol=0)
    assert_ok_value(solution, reference(chain(30), np.ones((1, 30)), b)[0], rtol=1e-2, atol=1e-2)
    assert to_host_array(solution.value).dtype == np.float32
    # The smallest eigenvalue on the kernel falls below the rounding error of the band.
    (solution, volume), _ = solve(20_000)
    for answer in (solution, volume):
        assert int(answer.status) == Status.UNRESOLVED
        assert np.isnan(to_host_array(answer.value)).all()


# --- Derivatives --------------------------------------------------------------------------


def derivative_problem(complex_, redundant):
    """A singular A and a direction that moves A, the kernel of C, b and d together."""
    rng = np.random.default_rng(7)
    z = functools.partial(normal, rng, complex_=complex_)
    unitary = np.linalg.qr(z((6, 6)))[0]
    a = unitary[:, :4] @ np.diag([1.0, 1.5, 2.0, 3.0]) @ unitary[:, :4].conj().T
    c = unitary[:, 3:].conj().T[[1, 2]] + 0.2 * z((2, 6))
    change = z((6, 6))
    point = a, c, z((6, 2)), z((2, 2))
    direction = change + change.conj().T, z((2, 6)), z((6, 2)), z((2, 2))
    if redundant:
        mix = z((3, 2))
        point, direction = ((a, mix @ c, b, mix @ d) for a, c, b, d in (point, direction))
    return point, direction, z((6, 2))


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("redundant", [False, True])
@pytest.mark.parametrize("kind", [PSD, stx.hermitian], ids=["semidefinite", "hermitian"])
def test_derivatives_match_finite_differences(autodiff_backend, kind, redundant, complex_):
    point, direction, bar = derivative_problem(complex_, redundant)

    def scalar(x, volume, lib):
        return lib.sum(lib.real(lib.conj(lib.asarray(bar)) * x)) + 0.7 * volume

    def exact(step):
        a, c, b, d = (p + step * v for p, v in zip(point, direction, strict=True))
        return scalar(*reference(a, c, b, d), np)

    finite = (exact(1e-5) - exact(-1e-5)) / 2e-5

    def value(a, c, b, d):
        a, c = stx.dense(a, kind), stx.dense(c)
        x = stx.linalg.constrained_solve(a, b, constraints=c, values=d, rank=2)
        solution, volume = stx.compute((x, stx.linalg.restricted_logdet(a, constraints=c, rank=2)))
        if autodiff_backend.name == "jax":
            return scalar(solution, volume, jnp)
        import torch

        target = torch.from_numpy(bar.copy())
        return (target.conj() * solution).real.sum() + 0.7 * volume

    points, changes = (tuple(map(autodiff_backend.array, v)) for v in (point, direction))
    assert_close(value(*points), exact(0), rtol=1e-11, atol=1e-11)
    if autodiff_backend.name == "jax":
        gradient = jax.grad(value, argnums=(0, 1, 2, 3))
        tangent = functools.partial(jax.jvp, value)
        results = [(gradient(*points), tangent(points, changes)[1])]
        results.append((jax.jit(gradient)(*points), jax.jit(tangent)(points, changes)[1]))
        pairing = lambda g, v: np.sum(to_host_array(g) * v).real  # noqa: E731
    else:
        import torch

        gradient = torch.func.grad(value, argnums=(0, 1, 2, 3))(*points)
        results = [(gradient, torch.func.jvp(value, points, changes)[1])]
        pairing = lambda g, v: np.sum(to_host_array(g).conj() * v).real  # noqa: E731
    for cotangents, tangent in results:
        reverse = sum(pairing(g, v) for g, v in zip(cotangents, direction, strict=True))
        np.testing.assert_allclose(reverse, finite, rtol=1e-7)
        np.testing.assert_allclose(to_host_array(tangent), finite, rtol=1e-7)


@pytest.mark.parametrize("kind", ["banded", "incidence"])
def test_derivative_through_the_weights_of_a_chain(kind):
    """The weights of the edges keep the null space, and the band, for every value."""
    n = 12
    step, total = jnp.asarray(np.diff(np.eye(n), axis=0)), stx.dense(jnp.ones((1, n)))
    b, d = jnp.arange(float(n)), jnp.ones(1)

    def value(w):
        if kind == "banded":
            main = jnp.append(w, 0.0) + jnp.insert(w, 0, 0.0)
            a = stx.banded((main, -w, -w), (0, 1, -1), PSD)
        else:
            a = stx.dense(step).H @ stx.diag(w, stx.positive_definite) @ stx.dense(step)
            a = stx.assume(a, PSD)
        query = (
            stx.linalg.constrained_solve(a, b, constraints=total, values=d),
            stx.linalg.restricted_logdet(a, constraints=total),
        )
        x, volume = stx.compute(query, limits=stx.Limits(max_dense_entries=n * n))
        return jnp.sum(x**2) + volume

    weights = jnp.linspace(0.5, 2.0, n - 1)
    # det(Zᴴ A Z) = n Π wᵢ for a tree, and D x = (D Dᵀ)⁻¹ D b / w in the edges.
    inverse = np.linalg.pinv(np.asarray(step))

    def exact(w):
        flow = np.linalg.pinv(np.asarray(step)).T @ (np.asarray(b) - np.mean(b))
        x = inverse @ (flow / w) + 1 / n
        return np.sum(x**2) + np.log(n) + np.sum(np.log(w))

    host = np.asarray(weights)
    np.testing.assert_allclose(value(weights), exact(host), rtol=1e-11)
    finite = [(exact(host + 1e-6 * e) - exact(host - 1e-6 * e)) / 2e-6 for e in np.eye(n - 1)]
    np.testing.assert_allclose(jax.jit(jax.grad(value))(weights), finite, rtol=1e-6)
    np.testing.assert_allclose(jax.jacfwd(value)(weights), finite, rtol=1e-6)


def test_gradient_of_a_long_chain_does_not_visit_every_column():
    """One eager gradient of n = 50,000 nodes needs no n × n work or memory."""
    n = 50_000
    total, off = stx.dense(jnp.ones((1, n))), -jnp.ones(n - 1)
    main = jnp.full(n, 2.0).at[jnp.array([0, n - 1])].set(1.0)

    def volume(tau):
        a = stx.banded((tau * main, tau * off, tau * off), (0, 1, -1), PSD)
        return stx.compute(stx.linalg.restricted_logdet(a, constraints=total))

    np.testing.assert_allclose(jax.grad(volume)(2.0), (n - 1) / 2, rtol=1e-9)
    np.testing.assert_allclose(jax.jvp(volume, (2.0,), (1.0,))[1], (n - 1) / 2, rtol=1e-9)


@pytest.mark.parametrize("complex_", [False, True])
def test_redundant_constraint_meets_the_premises_of_the_cited_theorem(complex_):
    """C Cᴴ of a redundant constraint is singular, so a theorem for full row rank does not
    apply. The cited one takes a basis Q of the row space and P = C⁺ instead."""
    (a, c, _, _), (da, dc, _, _), _ = derivative_problem(complex_, True)
    names = {rule.name: rule.proof for rule in stx.api.default_rules}
    for rule in ("restricted_logdet_tangent", "restricted_logdet_pullback"):
        assert names[rule] == "Structax.Constrained.restricted_det_constant_rank"
    assert np.linalg.matrix_rank(c @ c.conj().T) == 2 < len(c)
    p, z = np.linalg.pinv(c, rcond=1e-10), kernel_basis(c)
    q = np.linalg.svd(c)[2][:2].conj().T
    np.testing.assert_allclose(q.conj().T @ q, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(p @ c, q @ q.conj().T, atol=1e-13)
    np.testing.assert_allclose(p @ c @ p, p, atol=1e-13)
    x = z @ np.linalg.inv(z.conj().T @ a @ z) @ z.conj().T
    formula = np.trace(x @ da).real - 2 * np.trace(dc @ x @ a @ p).real

    def volume(a, c):
        query = stx.linalg.restricted_logdet(stx.dense(a, PSD), constraints=stx.dense(c), rank=2)
        return stx.compute(query)

    tangent = jax.jvp(volume, tuple(map(jnp.asarray, (a, c))), tuple(map(jnp.asarray, (da, dc))))
    np.testing.assert_allclose(tangent[1], formula, rtol=1e-10)


def test_volume_gradient_is_invariant_to_the_rows_of_the_constraint():
    point, _, _ = derivative_problem(False, False)
    a, c = map(jnp.asarray, point[:2])

    def volume(c):
        return stx.compute(
            stx.linalg.restricted_logdet(stx.dense(a, PSD), constraints=stx.dense(c))
        )

    gradient = jax.grad(volume)(c)
    assert jnp.linalg.norm(gradient) > 0.1
    # Moving C within its row space does not move its kernel.
    np.testing.assert_allclose(gradient @ c.T, 0, atol=1e-13)


def test_second_derivatives_are_refused():
    point, direction, _ = derivative_problem(False, False)
    a, c, b, d = map(jnp.asarray, point)

    def solve(a):
        x = stx.linalg.constrained_solve(stx.dense(a, PSD), b, constraints=stx.dense(c), values=d)
        return jnp.sum(stx.compute(x) ** 2)

    def volume(a):
        return stx.compute(
            stx.linalg.restricted_logdet(stx.dense(a, PSD), constraints=stx.dense(c))
        )

    for value in (solve, volume):
        assert jnp.isfinite(jax.grad(value)(a)).all()
        with pytest.raises(stx.Unsupported):
            jax.jvp(jax.grad(value), (a,), (jnp.asarray(direction[0]),))


def test_batched_problems_fail_independently():
    good, bad = chain(6), chain(6)
    bad[2, 3] = bad[3, 2] = 0
    bad[2, 2] = bad[3, 3] = 1
    total = stx.dense(jnp.ones((1, 6)))

    def solve(a):
        a = stx.dense(a, PSD)
        x = stx.linalg.constrained_solve(a, jnp.arange(6.0), constraints=total)
        return stx.results((x, stx.linalg.restricted_logdet(a, constraints=total)))

    solution, volume = jax.vmap(solve)(jnp.stack([good, bad]))
    expected = reference(good, np.ones((1, 6)), np.arange(6.0))
    for answer, exact in zip((solution, volume), expected, strict=True):
        assert int(answer.status[0]) == Status.OK and int(answer.status[1]) != Status.OK
        np.testing.assert_allclose(answer.value[0], exact, rtol=0, atol=1e-12)
        assert np.isnan(answer.value[1]).all()


# --- Inputs -------------------------------------------------------------------------------


def test_inputs_are_checked_before_planning():
    with stx.use_backend("numpy"):
        a, c, b = stx.dense(chain(4), PSD), stx.dense(np.ones((1, 4))), np.ones(4)
        for rank in (0, -1, 2, True, 1.0):
            with pytest.raises((TypeError, ValueError), match="rank"):
                stx.linalg.constrained_solve(a, b, constraints=c, rank=rank)
            with pytest.raises((TypeError, ValueError), match="rank"):
                stx.linalg.restricted_logdet(a, constraints=c, rank=rank)
        with pytest.raises(ValueError, match="columns"):
            stx.linalg.restricted_logdet(a, constraints=stx.dense(np.ones((1, 3))))
        with pytest.raises(ValueError, match="values"):
            stx.linalg.constrained_solve(a, b, constraints=c, values=np.ones(2))
        with pytest.raises(ValueError, match="values"):
            stx.linalg.constrained_solve(a, np.ones((4, 2)), constraints=c, values=np.ones(1))
        with pytest.raises(ValueError, match="CG, MINRES and GMRES"):
            stx.linalg.constrained_solve(a, b, constraints=c, method=stx.methods.LSMR())
        with pytest.raises(TypeError):
            stx.linalg.restricted_logdet(a, constraints=np.ones((1, 4)))
        with pytest.raises(stx.PlanningError, match="hermitian"):
            stx.compute(stx.linalg.constrained_solve(stx.dense(chain(4)), b, constraints=c))


# --- Bordered matrices ---------------------------------------------------------------------


def bordered(a, c, array):
    lower = stx.dense(array(c))
    return stx.block([[stx.dense(array(a), PSD), lower.H], [lower, None]])


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 3])
def test_bordered_matrix_with_a_singular_leading_block(backend, rows, complex_):
    rng = np.random.default_rng(9)
    c, b = normal(rng, (rows, 6), complex_), normal(rng, (6 + rows, 2), complex_)
    a = chain(6).astype(c.dtype)
    matrix = np.block([[a, c.conj().T], [c, np.zeros((rows, rows))]])
    k = bordered(a, c, backend.array)
    query = stx.solve(k, backend.array(b)), stx.slogdet(k), stx.logabsdet(k)
    solution, signed, magnitude = stx.results(query)
    assert_ok_value(solution, np.linalg.solve(matrix, b), rtol=0, atol=1e-11)
    sign, log = np.linalg.slogdet(matrix)
    assert_close(signed.value, (sign, log), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sign, (-1) ** rows, atol=1e-12)
    assert_ok_value(magnitude, log, rtol=1e-12, atol=1e-12)


def test_bordered_band_is_never_formed(backend):
    n = 60
    lower = stx.dense(backend.array(np.ones((1, n))))
    k = stx.block([[banded_chain(backend.array, n), lower.H], [lower, None]])
    b = np.random.default_rng(10).normal(size=n + 1)
    query = stx.solve(k, backend.array(b)), stx.logabsdet(k)
    solution, volume = stx.results(query, limits=stx.Limits(max_dense_entries=n))
    total = np.ones((1, n))
    matrix = np.block([[chain(n), total.T], [total, np.zeros((1, 1))]])
    assert_ok_value(solution, np.linalg.solve(matrix, b), rtol=0, atol=1e-10)
    assert_ok_value(volume, 2 * np.log(n), rtol=1e-12, atol=0)


def test_singular_bordered_matrix_fails(backend):
    a = np.zeros((6, 6))
    a[:3, :3] = a[3:, 3:] = chain(3)
    k = bordered(a, np.ones((1, 6)), backend.array)
    solution, (sign, log) = (
        stx.results(stx.solve(k, backend.array(np.ones(7)))),
        stx.compute(stx.slogdet(k), errors="nan"),
    )
    assert int(solution.status) in {int(Status.UNRESOLVED), int(Status.VIOLATED)}
    for value in (solution.value, sign, log):
        assert np.isnan(to_host_array(value)).all()


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("rows", [1, 2])
def test_bordered_derivatives(rows, complex_):
    rng = np.random.default_rng(11)
    z = functools.partial(normal, rng, complex_=complex_)
    a, c, b = chain(6) + 0 * z((6, 6)), z((rows, 6)), z(6 + rows)
    change = z((6, 6))
    direction = change + change.conj().T, z((rows, 6))

    def exact(step):
        x, y = a + step * direction[0], c + step * direction[1]
        k = np.block([[x, y.conj().T], [y, np.zeros((rows, rows))]])
        return np.sum(np.abs(np.linalg.solve(k, b)) ** 2) + np.linalg.slogdet(k)[1]

    def value(x, y):
        k = bordered(x, y, jnp.asarray)
        solution, (_, log) = stx.compute((stx.solve(k, jnp.asarray(b)), stx.slogdet(k)))
        return jnp.sum(jnp.abs(solution) ** 2) + log

    finite = (exact(1e-6) - exact(-1e-6)) / 2e-6
    points = jnp.asarray(a), jnp.asarray(c)
    gradient = jax.jit(jax.grad(value, argnums=(0, 1)))(*points)
    reverse = sum(np.sum(np.asarray(g) * v).real for g, v in zip(gradient, direction, strict=True))
    tangent = jax.jvp(value, points, tuple(map(jnp.asarray, direction)))[1]
    np.testing.assert_allclose([reverse, tangent], finite, rtol=1e-6)
    with pytest.raises(stx.Unsupported):
        jax.jvp(jax.grad(value), points, tuple(map(jnp.asarray, direction)))


def corner_block(name, m, dtype):
    """Blocks D that share one stored form, so that only their values tell them apart."""
    d = np.zeros((m, m), dtype)
    if name == "regular":
        d = -np.eye(m, dtype=dtype)
    elif name == "general":
        d = np.arange(1.0, m * m + 1).reshape(m, m).astype(dtype)
    return d


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("corner", ["zero", "regular", "general"])
@pytest.mark.parametrize("name", ["dense", "banded", "sparse"])
def test_stored_corner_does_not_make_a_singular_block_a_pivot(name, corner, dtype, verify):
    """A is singular and D may be a stored zero, while the whole matrix is invertible."""
    n, m = 5, 2
    rng = np.random.default_rng(12)
    c = normal(rng, (m, n), np.issubdtype(dtype, np.complexfloating)).astype(dtype)
    d, b = corner_block(corner, m, dtype), rng.normal(size=(n + m, 2)).astype(dtype)
    matrix = np.block([[chain(n), c.conj().T], [c, d]]).astype(np.complex128)
    lower = stx.dense(jnp.asarray(c))
    # The border may be one operator and its adjoint, or two separate arrays.
    upper = lower.H if corner == "zero" else stx.dense(jnp.asarray(c.conj().T))
    k = stx.block(
        [[stored(chain(n).astype(dtype), PSD, name), upper], [lower, stx.dense(jnp.asarray(d))]]
    )
    queries = stx.solve(k, jnp.asarray(b)), stx.slogdet(k), stx.logabsdet(k)
    solution, signed, magnitude = stx.results(
        queries, verify_residuals=verify, limits=stx.Limits(max_dense_entries=n * 4 * m)
    )
    tolerance = 200 * np.finfo(dtype).eps * np.linalg.cond(matrix)
    assert_ok_value(solution, np.linalg.solve(matrix, b), rtol=0, atol=tolerance)
    sign, log = np.linalg.slogdet(matrix)
    assert_close(signed.value, (sign, log), rtol=tolerance, atol=tolerance)
    assert_ok_value(magnitude, log, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("verify", [True, False])
def test_zero_corner_needs_no_limit_and_no_promise(complex_, verify):
    c = np.ones((1, 3)) + (0.5j * np.arange(3) if complex_ else 0)
    matrix = np.block([[chain(3), c.conj().T], [c, np.zeros((1, 1))]])
    b, lower = np.array([1, 2, -3, 0.5]), stx.dense(jnp.asarray(c))
    a = stx.dense(jnp.asarray(chain(3).astype(c.dtype)), PSD)
    for corner in (None, stx.dense(jnp.zeros((1, 1))), stx.diag(jnp.zeros(1)), 0 * stx.identity(1)):
        k = stx.block([[a, lower.H], [lower, corner]])
        answer = stx.results(stx.solve(k, jnp.asarray(b)), verify_residuals=verify)
        assert_ok_value(answer, np.linalg.solve(matrix, b), rtol=0, atol=1e-13)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("case", ["null vector", "dependent rows", "skew"])
def test_singular_matrix_with_a_stored_corner_fails(case, verify):
    a, c = np.diag([1.0, 2, 2]), np.eye(1, 3)
    a[1, 2] = a[2, 1] = 2
    if case == "dependent rows":
        a, c = chain(3), np.ones((2, 3))
    elif case == "skew":
        a, c = np.array([[1e14, 0, 0], [0, 2, 0.4], [0, 0, 3]]), np.eye(1, 3)
    lower, m = stx.dense(jnp.asarray(c)), len(c)

    def queries(a, d):
        k = stx.block([[stx.dense(a, PSD), lower.H], [lower, stx.dense(d)]])
        return stx.solve(k, jnp.ones(3 + m)), stx.slogdet(k), stx.logabsdet(k)

    # Without a limit the elimination is chosen. LU of the whole matrix has no promise to check.
    limits, point = stx.Limits(), (jnp.asarray(a), jnp.zeros((m, m)))
    bad = {Status.UNRESOLVED, Status.VIOLATED}
    assert set(statuses(queries(*point), verify, limits)) <= bad

    def value(a, d, i):
        answer = queries(a, d)[i]
        if i == 1:
            # The sign is constant, so only the magnitude has a derivative.
            return stx.compute(answer, errors="nan", verify_residuals=verify)[1]
        return failed_total(answer, verify, limits)

    for i in range(3):
        for jit in (False, True):
            assert_every_derivative_fails(functools.partial(value, i=i), point, jit=jit)


def singular_update(corner, dtype):
    """[[A, B], [C, D]] with A singular and a complement that is exactly zero."""
    if corner == "repeated row":
        t = 3 if dtype in (np.float32, np.complex64) else 5
        a = np.array([[t, t, 0], [t, t, 0], [0, 0, 1]])
        return a, a[:, :1], a[:1], np.array([[t]])
    a = 2 * np.array([[1, 0, -1], [0, 1, -1], [-1, -1, 2]])
    return a, a[:, 1:2], a[:1], np.zeros((1, 1))


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("corner", ["repeated row", "zero"])
def test_rounding_of_a_zero_complement_is_not_a_pivot(corner, dtype, verify, jit):
    """The largest singular value of a complement that is zero is rounding itself."""
    parts = singular_update(corner, dtype)
    matrix = np.block([list(parts[:2]), list(parts[2:])])
    assert np.linalg.matrix_rank(matrix) == 2 < len(matrix)
    points = tuple(jnp.asarray(p.astype(dtype)) for p in parts)

    def queries(a, b, c, d):
        a, b, c, d = stx.dense(a, PSD), stx.dense(b), stx.dense(c), stx.dense(d)
        k = stx.block([[a, b], [c, d]])
        return stx.solve(k, jnp.ones(4, dtype)), stx.slogdet(k), stx.logabsdet(k)

    for status, value in answered(lambda: queries(*points), verify, jit):
        assert np.asarray(status) == Status.UNRESOLVED
        assert all(np.isnan(np.asarray(part)).all() for part in jax.tree.leaves(value))
    if np.issubdtype(dtype, np.complexfloating):
        return

    def value(a, b, c, d, i):
        answer = stx.compute(queries(a, b, c, d)[i], errors="nan", verify_residuals=verify)
        return jnp.sum(answer[1] if i == 1 else answer)

    for i in range(3):
        assert_every_derivative_fails(functools.partial(value, i=i), points, jit=jit)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("seed", [321, 1098])
def test_amplified_rounding_of_a_zero_complement_is_not_a_pivot(seed, verify):
    """An ill-conditioned A amplifies the rounding of a complement that is exactly zero
    beyond 8 n ε, so the order of the matrix alone does not bound it."""
    rng, n = np.random.default_rng(seed), 30
    powers = 2.0 ** -np.linspace(0, rng.integers(0, 11), n - 1).round()
    factor = rng.integers(-2, 3, (n, n - 1)) * powers
    # The products of these short integers are exact, so one row of the matrix repeats.
    a, i = factor @ factor.T, [rng.integers(n)]
    a, b, c, d = map(jnp.asarray, (a, a[:, i], a[i], a[i][:, i]))
    k = stx.block([[stx.dense(a, PSD), stx.dense(b)], [stx.dense(c), stx.dense(d)]])
    queries = stx.solve(k, jnp.ones(n + 1)), stx.slogdet(k), stx.logabsdet(k)
    assert statuses(queries, verify, stx.Limits()) == [Status.UNRESOLVED] * 3


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("corner", ["stored", "none"])
@pytest.mark.parametrize("limit", [None, 100], ids=["elimination", "whole matrix"])
def test_derivatives_with_a_stored_corner(complex_, corner, limit):
    rng = np.random.default_rng(13)
    z = functools.partial(normal, rng, complex_=complex_)
    point = chain(5) + 0 * z((5, 5)), z((2, 5)), 0 * z((2, 2)), z(7)
    change = z((5, 5))
    direction = change + change.conj().T, z((2, 5)), z((2, 2)) * (corner == "stored"), z(7)

    def exact(step):
        a, c, d, b = (p + step * v for p, v in zip(point, direction, strict=True))
        k = np.block([[a, c.conj().T], [c, d]])
        return np.sum(np.abs(np.linalg.solve(k, b)) ** 2) + np.linalg.slogdet(k)[1]

    def value(a, c, d, b):
        lower = stx.dense(c)
        last = stx.dense(d) if corner == "stored" else None
        k = stx.block([[stx.dense(a, PSD), lower.H], [lower, last]])
        limits = stx.Limits(max_dense_entries=limit)
        solution, (_, log) = stx.compute((stx.solve(k, b), stx.slogdet(k)), limits=limits)
        return jnp.sum(jnp.abs(solution) ** 2) + log

    finite = (exact(1e-6) - exact(-1e-6)) / 2e-6
    points, changes = (tuple(map(jnp.asarray, v)) for v in (point, direction))
    for wrap in (lambda f: f, jax.jit):
        gradient = wrap(jax.grad(value, argnums=(0, 1, 2, 3)))(*points)
        tangent = wrap(lambda p, v: jax.jvp(value, p, v)[1])(points, changes)
        reverse = sum(
            np.sum(np.asarray(g) * v).real for g, v in zip(gradient, direction, strict=True)
        )
        np.testing.assert_allclose([reverse, tangent], finite, rtol=1e-6)
