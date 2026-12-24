"""Structured block substitution, transformations, and implicit equations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.backends import jax_parallel, use_backend
from structax.families.block_banded import BlockBidiagonal
from structax.implicit import find_root, minimize

NO_FORM = stx.Limits(max_dense_entries=0)


def make_blocks(kind, t=0.0, n=4, width=4):
    d = tuple(stx.diag(jnp.arange(width, dtype=float) / 8 + 2 + t / 10) for _ in range(n))
    off = []
    for i in range(n - 1):
        a = jnp.full(width, 0.1 + i / 100 + t / 20)
        u = jnp.arange(width, dtype=float)[:, None] / 20 + t / 30
        if kind == "dplr":
            block = stx.diag(a) + stx.low_rank(u, u + 0.02)
        elif kind == "kronecker":
            block = stx.kron(stx.diag(a[:2]), stx.dense(jnp.array([[1.0, 0.2], [0.1, 1.0]])))
        elif kind == "banded":
            block = stx.banded((a, a[:-1] / 10), (0, 1))
        elif kind == "dense":
            block = stx.dense(jnp.diag(a) + u @ u.T)
        elif kind == "identity":
            block = stx.identity(width)
        else:
            block = stx.diag(a)
        off.append(block)
    return d, tuple(off)


def matrix(operator):
    diagonal, off, lower = operator._operators()
    b = diagonal[0].shape[0]
    n = len(diagonal)
    result = jnp.zeros((n * b, n * b), dtype=operator.dtype)
    for i, part in enumerate(diagonal):
        result = result.at[i * b : (i + 1) * b, i * b : (i + 1) * b].set(part.matvec(jnp.eye(b)))
    for i, part in enumerate(off):
        row, col = (i + 1, i) if lower else (i, i + 1)
        result = result.at[row * b : (row + 1) * b, col * b : (col + 1) * b].set(
            part.matvec(jnp.eye(b))
        )
    return result


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["dplr", "kronecker", "banded", "diagonal", "identity", "dense"])
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_actions_solve_and_determinant(kind, lower, orientation):
    d, off = make_blocks(kind)
    # Complex weights exercise conjugation independently of transposition.
    d = tuple(stx.diag(p.values * (1 + 0.1j)) for p in d)
    off = tuple((1 - 0.2j) * part for part in off)
    a = BlockBidiagonal(d, off, lower, orientation=orientation)
    dense = np.asarray(matrix(a))
    for rhs in (jnp.arange(16.0) / 10, jnp.arange(32.0).reshape(16, 2) / 10):
        np.testing.assert_allclose(
            stx.compute(a @ rhs, limits=NO_FORM, errors="raise"),
            dense @ rhs,
            rtol=1e-12,
            atol=1e-12,
        )
        answer = stx.results(stx.solve(a, rhs), limits=NO_FORM)
        assert np.all(answer.ok)
        assert np.all(answer.diagnostics.backward_error < 1e-13)
        np.testing.assert_allclose(
            answer.value, np.linalg.solve(dense, rhs), rtol=1e-12, atol=1e-12
        )
    actual = stx.compute(stx.slogdet(a), limits=NO_FORM, errors="raise")
    expected = np.linalg.slogdet(dense)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        stx.compute(stx.logabsdet(a), limits=NO_FORM, errors="raise"), expected[1], atol=1e-12
    )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["dplr", "kronecker", "diagonal"])
@pytest.mark.parametrize("parallel", [False, True])
def test_jax_transforms(kind, parallel, monkeypatch):
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: not parallel)
    monkeypatch.setattr(jax_parallel, "_MIN_PARALLEL_SIZE", 2)
    rhs = jnp.linspace(-1.0, 1.0, 16)

    def query(t):
        return stx.solve(BlockBidiagonal(*make_blocks(kind, t)), rhs)

    plan = stx.plan(query(jnp.array(0.0)), limits=NO_FORM)

    def value(t):
        return plan(query(t))

    def reference(t):
        return jnp.linalg.solve(matrix(BlockBidiagonal(*make_blocks(kind, t))), rhs)

    for function in (jax.jit, (lambda f: jax.jit(jax.vmap(f)))):
        argument = jnp.array(0.2) if function is jax.jit else jnp.array([0.2, -0.1])
        np.testing.assert_allclose(
            function(value)(argument), function(reference)(argument), atol=1e-12
        )
    for f in (value, reference):
        pair = jax.jit(lambda t: jax.jvp(f, (t,), (jnp.ones_like(t),)))(jnp.array(0.2))
        gradient = jax.jit(jax.grad(lambda t: jnp.vdot(rhs, f(t))))(jnp.array(0.2))
        if f is value:
            actual = pair, gradient
        else:
            for x, y in zip(
                jax.tree.leaves(actual), jax.tree.leaves((pair, gradient)), strict=True
            ):
                np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual[1], jnp.vdot(rhs, actual[0][1]), atol=1e-12)


@pytest.mark.parametrize("batched", [False, True])
def test_stacked_blocks(batched):
    d = stx.structures.mapped_direct_sum(stx.diag, jnp.full((5, 3), 2.0))
    off = (
        stx.structures.mapped_direct_sum(stx.dense, jnp.tile(jnp.eye(3)[None] / 10, (4, 1, 1)))
        if batched
        else stx.structures.mapped_direct_sum(
            lambda a, u: stx.diag(a) + stx.low_rank(u),
            jnp.full((4, 3), 0.1),
            jnp.full((4, 3, 1), 0.02),
        )
    )
    a = BlockBidiagonal(d, off)
    rhs = jnp.ones(15)
    np.testing.assert_allclose(
        stx.compute(stx.solve(a, rhs), limits=NO_FORM, errors="raise"),
        jnp.linalg.solve(matrix(a), rhs),
        atol=1e-12,
    )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["dplr", "diagonal"])
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_parallel_and_fallback(monkeypatch, kind, lower, orientation):
    monkeypatch.setattr(jax_parallel, "_MIN_PARALLEL_SIZE", 2)
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: False)
    diagonal, off = make_blocks(kind, n=9)
    diagonal = tuple(stx.diag(p.values * (1 + 0.1j)) for p in diagonal)
    off = tuple((1 - 0.2j) * p for p in off)
    a = BlockBidiagonal(diagonal, off, lower, orientation=orientation)
    rhs = jnp.linspace(-0.4, 0.8, 36)
    query = stx.solve(a, rhs)
    plan = stx.plan(query, limits=NO_FORM)
    assert "_structured_bidiagonal_scan" in {ins.op for ins in plan._program.body}
    parallel = jax.jit(lambda q: plan.results(q))(query)
    assert parallel.ok
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: True)
    sequential = plan(query)
    np.testing.assert_allclose(parallel.value, sequential, atol=1e-12)


def test_range_fallback(monkeypatch):
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: False)
    n, b = 65, 2
    d = jnp.ones((n, b))
    off = jnp.full((n, b), -(2.0**40)).at[0].set(0.0)
    u, v = jnp.zeros((n, b, 0)), jnp.zeros((n, 0, b))
    rhs = jnp.full((n, b, 1), (1 - 2.0**40) * 2.0**600).at[0].set(2.0**600)
    # The reduction overflows while the original equation has a finite constant solution.
    _, valid = jax_parallel._structured_candidate(d, off, u, v, rhs)
    assert not valid
    a = BlockBidiagonal(
        stx.structures.mapped_direct_sum(stx.diag, d),
        stx.structures.mapped_direct_sum(stx.diag, off[1:]),
    )
    result = stx.results(stx.solve(a, rhs.reshape(-1)), limits=NO_FORM)
    assert result.ok
    np.testing.assert_array_equal(result.value, 2.0**600)


def test_singular_diagonal_and_cost():
    a = BlockBidiagonal((stx.identity(2), stx.diag(jnp.array([0.0, 1.0]))), (stx.identity(2),))
    answer = stx.results(stx.solve(a, jnp.ones(4)), limits=NO_FORM)
    assert answer.status == stx.Status.UNRESOLVED
    assert np.isnan(answer.value).all()
    assert "stored entries" in str(stx.cost(stx.solve(a, jnp.ones(4)), limits=NO_FORM))


def test_numpy_backend():
    with use_backend("numpy"):
        d = tuple(stx.diag(np.array([2.0, 3.0])) for _ in range(3))
        off = tuple(
            stx.diag(np.array([0.1, 0.2])) + stx.low_rank(np.full((2, 1), 0.1)) for _ in range(2)
        )
        a = BlockBidiagonal(d, off)
        rhs = np.arange(6.0)
        x = stx.compute(stx.solve(a, rhs), limits=NO_FORM, errors="raise")
        assert isinstance(x, np.ndarray)
        np.testing.assert_allclose(a.matvec(x), rhs, atol=1e-13)


@pytest.mark.torch
def test_torch_autograd_and_jvp():
    torch = pytest.importorskip("torch")
    rhs = torch.linspace(-1.0, 1.0, 6, dtype=torch.float64)

    def value(t):
        d = tuple(stx.diag(torch.ones(2, dtype=t.dtype) * (2 + t)) for _ in range(3))
        u = torch.ones((2, 1), dtype=t.dtype) * t / 10
        off = tuple(stx.diag(torch.ones(2, dtype=t.dtype) / 10) + stx.low_rank(u) for _ in range(2))
        return stx.compute(stx.solve(BlockBidiagonal(d, off), rhs), limits=NO_FORM)

    def reference(t):
        d = torch.eye(6, dtype=t.dtype) * (2 + t)
        off = torch.eye(2, dtype=t.dtype) / 10 + torch.ones((2, 2), dtype=t.dtype) * t**2 / 100
        return torch.linalg.solve(
            d + torch.kron(torch.diag(torch.ones(2, dtype=t.dtype), -1), off), rhs
        )

    t = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    for f in (value, reference):
        result, tangent = torch.func.jvp(f, (t,), (torch.ones_like(t),))
        gradient = torch.autograd.grad(torch.dot(rhs, f(t)), t)[0]
        if f is value:
            actual = result, tangent, gradient
        else:
            for x, y in zip(actual, (result, tangent, gradient), strict=True):
                torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["dplr", "kronecker"])
def test_implicit_root(kind):
    _, off = make_blocks(kind, n=3)
    coupling = BlockBidiagonal(tuple(stx.identity(4) for _ in range(3)), off)
    target = jnp.linspace(-0.4, 0.5, 12)

    def residual(x, t):
        return coupling.matvec(x) + 0.1 * x**3 - t * target

    def jacobian(x, t):
        return BlockBidiagonal(
            stx.structures.mapped_direct_sum(stx.diag, (1 + 0.3 * x**2).reshape(3, 4)), off
        )

    def solution(t):
        return find_root.results(
            residual,
            jnp.zeros(12),
            t,
            jacobian=jacobian,
            limits=NO_FORM,
            atol=1e-13,
        )

    answer = jax.jit(solution)(jnp.array(0.7))
    assert answer.ok
    x = answer.value
    expected = jnp.linalg.solve(matrix(jacobian(x, 0.7)), target)

    def value(t):
        return solution(t).value

    _, tangent = jax.jit(lambda t: jax.jvp(value, (t,), (jnp.ones_like(t),)))(jnp.array(0.7))
    gradient = jax.jit(jax.grad(lambda t: jnp.sum(value(t))))(jnp.array(0.7))
    np.testing.assert_allclose(tangent, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(gradient, expected.sum(), rtol=1e-11)
    np.testing.assert_allclose(tangent, (value(0.70001) - value(0.69999)) / 0.00002, atol=1e-10)


def test_implicit_minimize():
    def objective(x, t):
        return jnp.sum(0.5 * x**2 + 0.025 * x**4 - t * x)

    def hessian(x, t):
        return BlockBidiagonal(
            stx.structures.mapped_direct_sum(stx.diag, (1 + 0.3 * x**2).reshape(3, 2)),
            tuple(stx.diag(jnp.zeros(2)) for _ in range(2)),
        )

    def value(t):
        # Exercise stationarity derivatives without a budget for minimum certification.
        return minimize(
            objective,
            jnp.zeros(6),
            t,
            hessian=hessian,
            limits=NO_FORM,
            verify_minimum=False,
            atol=1e-13,
        )

    x, dx = jax.jit(lambda t: jax.jvp(value, (t,), (jnp.ones_like(t),)))(jnp.array(0.4))
    np.testing.assert_allclose(dx, 1 / (1 + 0.3 * x**2), atol=1e-12)
    np.testing.assert_allclose(
        jax.jit(jax.grad(lambda t: value(t).sum()))(0.4), dx.sum(), atol=1e-12
    )


@pytest.mark.parametrize("lower", [False, True])
def test_logdet_derivatives(lower):
    def operator(t):
        return BlockBidiagonal(*make_blocks("dplr", t), lower=lower)

    def value(t):
        return stx.compute(stx.logabsdet(operator(t)), limits=NO_FORM)

    def expected(t):
        return jnp.linalg.slogdet(matrix(operator(t)))[1]

    t = jnp.array(0.2)
    for transform in (jax.grad, lambda f: lambda t: jax.jvp(f, (t,), (jnp.ones_like(t),))[1]):
        np.testing.assert_allclose(
            jax.jit(transform(value))(t), jax.jit(transform(expected))(t), atol=1e-12
        )


def test_identity_pivots_and_arbitrary_dense_pivots():
    for d in (
        tuple(stx.identity(2) for _ in range(3)),
        stx.structures.mapped_direct_sum(
            stx.dense, jnp.tile(jnp.array([[[2.0, 0.3], [-0.2, 1.5]]]), (3, 1, 1))
        ),
    ):
        off = tuple(stx.identity(2) for _ in range(2))
        a = BlockBidiagonal(d, off)
        rhs = jnp.arange(6.0)
        np.testing.assert_allclose(
            stx.compute(stx.solve(a, rhs), limits=NO_FORM, errors="raise"),
            jnp.linalg.solve(matrix(a), rhs),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            stx.compute(stx.slogdet(a), limits=NO_FORM, errors="raise"),
            jnp.linalg.slogdet(matrix(a)),
            atol=1e-12,
        )


def test_determinant_does_not_read_off_diagonal():
    a = BlockBidiagonal(
        (stx.identity(3), stx.diag(jnp.array([2.0, 3.0, 4.0]))),
        (stx.diag(jnp.full(3, jnp.nan)),),
    )
    phase, magnitude = stx.compute(stx.slogdet(a), limits=NO_FORM, errors="raise")
    assert phase == 1
    np.testing.assert_allclose(magnitude, np.log(24.0), atol=1e-12)


def test_false_diagonal_promise_is_violated():
    a = BlockBidiagonal(
        (stx.diag(jnp.array([-1.0, 2.0]), stx.positive_definite), stx.identity(2)),
        (stx.identity(2),),
    )
    result = stx.results(stx.solve(a, jnp.ones(4)), limits=NO_FORM)
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(result.value).all()


def test_parallel_reduction_depth_and_no_dense_blocks():
    n, b = 65, 5
    arrays = (
        jnp.ones((n, b)),
        jnp.full((n, b), 0.1),
        jnp.full((n, b, 1), 0.01),
        jnp.full((n, 1, b), 0.02),
        jnp.ones((n, b, 2)),
    )
    program = jax.make_jaxpr(jax_parallel._dplr_reduce)(*arrays[1:]).jaxpr
    assert not {eq.primitive.name for eq in program.eqns} & {"scan", "while"}
    products = [eq for eq in program.eqns if eq.primitive.name == "dot_general"]
    assert len(products) == 6 * (n.bit_length() - 1)
    assert all(out.aval.shape[-2:] != (b, b) for eq in products for out in eq.outvars)


@pytest.mark.slow
@pytest.mark.parametrize("ratio", [2.0**40, 1e-30])
def test_dplr_range_fallback(monkeypatch, ratio):
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: False)
    n, b = 65, 3
    d = jnp.ones((n, b))
    a = jnp.zeros((n, b))
    u = jnp.zeros((n, b, 1)).at[1:, 0, 0].set(-ratio)
    v = jnp.zeros((n, 1, b)).at[:, 0, 0].set(1.0)
    scale = 2.0**600 if ratio > 1 else 1.0
    rhs = jnp.full((n, b, 1), scale).at[1:, 0, 0].set((1 - ratio) * scale)
    _, valid = jax_parallel._structured_candidate(d, a, u, v, rhs)
    # A low-rank product can also leave the working range while substitution is finite.
    if ratio > 1:
        assert not valid
    operator = BlockBidiagonal(
        stx.structures.mapped_direct_sum(stx.diag, d),
        stx.structures.mapped_direct_sum(
            lambda a, u, v: stx.diag(a) + stx.low_rank(u, v), a[1:], u[1:], v[1:].swapaxes(1, 2)
        ),
    )
    query = stx.solve(operator, rhs.reshape(-1))
    plan = stx.plan(query, limits=NO_FORM)
    parallel = jax.jit(lambda q: plan.results(q))(query)
    assert parallel.ok
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: True)
    sequential = plan(query)
    np.testing.assert_array_equal(parallel.value, sequential)


def test_positive_definite_logdet():
    a = stx.assume(
        BlockBidiagonal(
            (stx.identity(2), stx.diag(jnp.array([2.0, 3.0]))),
            (stx.diag(jnp.zeros(2)),),
        ),
        stx.positive_definite,
    )
    np.testing.assert_allclose(
        stx.compute(stx.logdet(a), limits=NO_FORM, errors="raise"), np.log(6.0), atol=1e-12
    )


def test_real_diagonal_with_complex_off_diagonal():
    a = BlockBidiagonal(
        (stx.identity(2), stx.identity(2)),
        (stx.diag(jnp.array([0.1j, 0.2j])),),
    )
    phase, magnitude = stx.compute(stx.slogdet(a), limits=NO_FORM, errors="raise")
    assert phase.dtype == jnp.complex128
    assert magnitude.dtype == jnp.float64
    assert phase == 1 and magnitude == 0
    rhs = jnp.arange(4.0)
    np.testing.assert_allclose(
        stx.compute(stx.solve(a, rhs), limits=NO_FORM, errors="raise"),
        jnp.linalg.solve(matrix(a), rhs),
        atol=1e-12,
    )


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize(
    "storage", ["tuple", "list", "block_diagonal", "stack", "array", "array_list"]
)
def test_public_builder(storage, lower):
    diagonal = np.array(
        [[[2.0, 0.3], [0.4, 3.0]], [[4.0, 0.5], [0.6, 5.0]], [[3.0, 0.2], [0.1, 2.0]]]
    )
    off = np.array([[[0.1, 0.2], [0.3, 0.4]], [[0.2, 0.1], [0.4, 0.3]]])
    diagonal_blocks = tuple(stx.dense(part) for part in diagonal)
    off_blocks = tuple(stx.dense(part) for part in off)
    if storage == "tuple":
        bands = diagonal_blocks, off_blocks
    elif storage == "list":
        bands = list(diagonal_blocks), list(off_blocks)
    elif storage == "block_diagonal":
        bands = stx.block_diag(*diagonal_blocks), stx.block_diag(*off_blocks)
    elif storage == "stack":
        bands = (
            stx.structures.mapped_direct_sum(stx.dense, diagonal),
            stx.structures.mapped_direct_sum(stx.dense, off),
        )
    else:
        bands = (diagonal, off) if storage == "array" else (diagonal.tolist(), off.tolist())
        diagonal = np.tril(diagonal) if lower else np.triu(diagonal)
    operator = stx.structures.block_bidiagonal(*bands, stx.invertible, lower=not (not lower))
    assert isinstance(operator, stx.Operator)
    assert operator.lower is lower
    assert stx.invertible in operator.properties
    expected = np.zeros((6, 6))
    for i, part in enumerate(diagonal):
        expected[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = part
    for i, part in enumerate(off):
        row, column = (i + 1, i) if lower else (i, i + 1)
        expected[2 * row : 2 * row + 2, 2 * column : 2 * column + 2] = part
    rhs = np.arange(6.0)
    np.testing.assert_allclose(
        stx.compute(operator @ rhs, limits=NO_FORM, errors="raise"), expected @ rhs, atol=1e-12
    )
    np.testing.assert_allclose(
        stx.compute(stx.solve(operator, rhs), limits=NO_FORM, errors="raise"),
        np.linalg.solve(expected, rhs),
        atol=1e-12,
    )


def test_public_builder_validates_array_rank():
    with pytest.raises(ValueError, match="expected rank 3"):
        stx.structures.block_bidiagonal(np.eye(2), np.empty((0, 2, 2)))
    with pytest.raises(ValueError, match="expected rank 3"):
        stx.structures.block_bidiagonal(np.eye(2)[None], np.empty((0, 2)))


def nested_blocks(t, array, *, lower, orientation, complex_blocks=True):
    """Independent dense reference, including noncommuting inverse products."""
    phase = 1 + 0.2j if complex_blocks else 1
    pivot = array([2.0, 3.0]) * phase
    coefficient = array([4.0, 5.0]) + t
    mixing = array([[1.0, 0.2], [-0.1, 0.8]]) * phase
    off = stx.inv(stx.diag(coefficient)) @ stx.dense(mixing)
    operator = BlockBidiagonal((stx.diag(pivot),) * 2, (off,), lower, orientation=orientation)
    return operator, pivot, coefficient, mixing


@pytest.mark.slow
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
@pytest.mark.parametrize("query", [stx.apply, stx.solve])
def test_nested_inverse_block_transforms(lower, orientation, query):
    rhs = jnp.arange(8.0).reshape(4, 2) / 7 + 0.1j

    def evaluate(t, structured):
        operator, pivot, coefficient, mixing = nested_blocks(
            t, jnp.array, lower=lower, orientation=orientation
        )
        if structured:
            return stx.compute(query(operator, rhs), limits=NO_FORM)
        diagonal = jnp.diag(pivot)
        off = mixing / coefficient[:, None]
        zero = jnp.zeros_like(off)
        dense = jnp.block([[diagonal, zero if lower else off], [off if lower else zero, diagonal]])
        if orientation in ("transpose", "adjoint"):
            dense = dense.T
        if orientation in ("adjoint", "conjugate"):
            dense = dense.conj()
        return dense @ rhs if query is stx.apply else jnp.linalg.solve(dense, rhs)

    t = jnp.array(0.1)
    for compiled in (False, True):
        results = []
        for structured in (True, False):

            def f(t):
                return evaluate(t, structured)

            value = jax.jit(f) if compiled else f

            def tangent(t):
                return jax.jvp(f, (t,), (jnp.ones_like(t),))

            gradient = jax.grad(lambda t: jnp.real(jnp.vdot(rhs, f(t))))
            if compiled:
                tangent, gradient = jax.jit(tangent), jax.jit(gradient)
            results.append((value(t), tangent(t), gradient(t)))
        for actual, expected in zip(*map(jax.tree.leaves, results), strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


def test_nested_inverse_block_audit_reproduction():
    def operator(t):
        return stx.structures.block_bidiagonal(
            (stx.diag(jnp.array([2.0, 3.0])),) * 2,
            (stx.inv(stx.diag(jnp.array([4.0, 5.0]) + t)),),
        )

    rhs = jnp.ones(4)
    t = jnp.array(0.1)
    for query in (stx.apply, stx.solve):

        def f(t):
            return stx.compute(query(operator(t), rhs), limits=NO_FORM)

        expected = (
            jnp.array([2.0, 3.0, 2 + 1 / 4.1, 3 + 1 / 5.1])
            if query is stx.apply
            else jnp.array([0.5, 1 / 3, (1 - 0.5 / 4.1) / 2, (1 - 1 / (3 * 5.1)) / 3])
        )
        derivative = jnp.array([0.0, 0.0, -1 / 4.1**2, -1 / 5.1**2])
        if query is stx.solve:
            derivative *= jnp.array([1.0, 1.0, -0.25, -1 / 9])
        np.testing.assert_allclose(jax.jit(f)(t), expected, atol=1e-12)
        np.testing.assert_allclose(jax.jvp(f, (t,), (jnp.ones_like(t),))[1], derivative, atol=1e-12)
        np.testing.assert_allclose(jax.grad(lambda t: f(t).sum())(t), derivative.sum(), atol=1e-12)


@pytest.mark.torch
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
@pytest.mark.parametrize("query", [stx.apply, stx.solve])
def test_torch_nested_inverse_blocks(lower, orientation, query):
    torch = pytest.importorskip("torch")
    rhs = torch.arange(8, dtype=torch.float64).reshape(4, 2) / 7 + 0.1j

    def evaluate(t, structured):
        operator, pivot, coefficient, mixing = nested_blocks(
            t, lambda x: torch.tensor(x, dtype=torch.float64), lower=lower, orientation=orientation
        )
        if structured:
            return stx.compute(query(operator, rhs), limits=NO_FORM)
        diagonal = torch.diag(pivot)
        off = mixing / coefficient[:, None]
        zero = torch.zeros_like(off)
        dense = torch.cat(
            (
                torch.cat((diagonal, zero if lower else off), 1),
                torch.cat((off if lower else zero, diagonal), 1),
            ),
            0,
        )
        if orientation in ("transpose", "adjoint"):
            dense = dense.T
        if orientation in ("adjoint", "conjugate"):
            dense = dense.conj()
        return dense @ rhs if query is stx.apply else torch.linalg.solve(dense, rhs)

    t = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    results = []
    with use_backend("torch"):
        for structured in (True, False):

            def f(t):
                return evaluate(t, structured)

            result, tangent = torch.func.jvp(f, (t,), (torch.ones_like(t),))
            gradient = torch.autograd.grad(
                torch.real(torch.vdot(rhs.flatten(), f(t).flatten())), t
            )[0]
            results.append((result, tangent, gradient))
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    *representative_cases(
        ("orientation", ["plain", "transpose", "adjoint", "conjugate"]),
        ("lower", [True, False]),
        ("kind", ["dplr", "kronecker", "banded", "diagonal", "identity", "dense"]),
    )
)
def test_actions_solve_and_determinant_smoke(kind, lower, orientation):
    test_actions_solve_and_determinant(kind, lower, orientation)


@pytest.mark.parametrize(
    *representative_cases(("parallel", [False, True]), ("kind", ["dplr", "kronecker", "diagonal"]))
)
def test_jax_transforms_smoke(kind, parallel, monkeypatch):
    test_jax_transforms(kind, parallel, monkeypatch)


@pytest.mark.parametrize(
    *representative_cases(
        ("orientation", ["plain", "transpose", "adjoint", "conjugate"]),
        ("lower", [False, True]),
        ("kind", ["dplr", "diagonal"]),
    )
)
def test_parallel_and_fallback_smoke(monkeypatch, kind, lower, orientation):
    test_parallel_and_fallback(monkeypatch, kind, lower, orientation)


@pytest.mark.parametrize(
    *representative_cases(
        ("query", [stx.apply, stx.solve]),
        ("orientation", ["plain", "transpose", "adjoint", "conjugate"]),
        ("lower", [True, False]),
    )
)
def test_nested_inverse_block_transforms_smoke(lower, orientation, query):
    test_nested_inverse_block_transforms(lower, orientation, query)


@pytest.mark.parametrize(*representative_cases(("kind", ["dplr", "kronecker"])))
def test_implicit_root_smoke(kind):
    test_implicit_root(kind)


@pytest.mark.parametrize(*representative_cases(("ratio", [2.0**40, 1e-30])))
def test_dplr_range_fallback_smoke(monkeypatch, ratio):
    test_dplr_range_fallback(monkeypatch, ratio)
