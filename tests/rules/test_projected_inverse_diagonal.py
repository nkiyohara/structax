"""Inverse products must resolve each projection before a diagonal or trace reduction."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.ir.program import column_loops
from structax.queries import DiagonalEntries


def _matrix(dtype):
    t = np.sqrt(np.finfo(dtype).eps / 2)
    return np.array([[3, 1, 0, 0], [0, t, 1, 0], [1, 1 / 3, t, 0], [0, 0, 0, 1]], dtype)


def _band(matrix):
    offsets = (-2, -1, 0, 1)
    return stx.banded(tuple(matrix.diagonal(i) for i in offsets), offsets)


def _exact_inverse(matrix, *, rounded=False):
    # Eliminate on the original floating-point words. LAPACK also rounds away
    # the Schur complement correction stored(1/3) - 1/3 on this example.
    n = len(matrix)
    aug = np.array(
        [[Fraction(float(x)) for x in row] for row in np.hstack((matrix, np.eye(n)))],
        dtype=object,
    )
    if rounded:
        aug[2, 1] = Fraction(1, 3)
    for i in range(n):
        aug[i] /= aug[i, i]
        for j in range(n):
            if i != j:
                aug[j] -= aug[j, i] * aug[i]
    return aug[:, n:]


def _limits(stream):
    if stream:
        return stx.Limits(max_dense_entries=0)
    return stx.Limits(max_dense_entries=64, max_column_loops=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("kind", ["swap", "rotation", "sandwich", "band", "toeplitz", "scaled"])
def test_projected_inverse(dtype, stream, kind):
    matrix = _matrix(dtype)
    p = np.eye(4, dtype=dtype)[[1, 0, 2, 3]]
    if kind == "rotation":
        p[:2, :2] = [[0.6, -0.8], [0.8, 0.6]]
    if kind in ("band", "toeplitz"):
        p = 2 * np.eye(4, dtype=dtype)
    scale = 3 if kind == "scaled" else 1

    def build(x):
        right = stx.dense(p)
        if kind == "band":
            right = stx.banded((p.diagonal(),), (0,))
        if kind == "toeplitz":
            right = stx.toeplitz(p[:, 0])
        product = stx.inv(scale * _band(x)) @ right
        return right.T @ product if kind == "sandwich" else product

    multiplier = np.array([[Fraction(float(x)) for x in row] for row in p])

    def reference(rounded):
        product = _exact_inverse(matrix, rounded=rounded) @ multiplier / scale
        return multiplier.T @ product if kind == "sandwich" else product

    exact, rounded = reference(False), reference(True)
    error = rounded - exact
    assert abs(error.trace()) > abs(exact.trace()) / 10
    assert max(abs(error.diagonal())) > max(abs(exact.diagonal())) / 10

    with stx.use_backend("numpy"):
        for query in (stx.diagonal, stx.trace):
            bad = query(build(matrix))
            plan = stx.plan(bad, limits=_limits(stream))
            if not stream:
                assert column_loops(plan._program) == 0
            result = plan.results(bad)
            assert int(result.status) == stx.Status.UNRESOLVED
            assert np.isnan(result.value).all()
            healthy = plan.results(query(build(np.eye(4, dtype=dtype))))
            expected = (p.T @ p if kind == "sandwich" else p) / scale
            assert healthy.ok
            np.testing.assert_allclose(
                healthy.value, np.diag(expected) if query is stx.diagonal else expected.trace()
            )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("stream", [True, False])
def test_adjoint_projection_and_offset(dtype, stream):
    with stx.use_backend("numpy"):
        inverse = stx.inv(_band(1j * _matrix(dtype))).H
        for offset in (-1, 0, 1):
            p = stx.dense(np.eye(4, dtype=dtype)[[1, 0, 2, 3]])
            result = stx.results(stx.diagonal(inverse @ p, offset), limits=_limits(stream))
            assert int(result.status) == stx.Status.UNRESOLVED
        h = stx.dense(np.array([[0, 0], [0, 0], [0, 0], [1, 1j]], dtype))
        for query, expected in ((stx.diagonal, [1j, 1j]), (stx.trace, 2j)):
            result = stx.results(query(h.H @ inverse @ h), limits=_limits(stream))
            assert result.ok
            np.testing.assert_allclose(result.value, expected)


@pytest.mark.parametrize("stream", [True, False])
def test_trace_cancellation(stream):
    with stx.use_backend("numpy"):
        a = stx.inv(stx.dense(np.eye(2)))
        for b in (np.diag([1e6, -1e6]), np.array([[0.0, 1.0], [-1.0, 0.0]])):
            result = stx.results(stx.trace(a @ stx.dense(b)), limits=_limits(stream))
            assert result.ok and result.value == 0


@pytest.mark.parametrize("stream", [True, False])
def test_nested_inverse_products(stream):
    with stx.use_backend("numpy"):
        inverse = stx.inv(_band(_matrix(np.float64)))
        p = stx.dense(np.eye(4)[[1, 0, 2, 3]])
        for a in (
            stx.block_diag(inverse, stx.identity(4)) @ stx.block_diag(p, p),
            stx.kron(inverse, stx.identity(2)) @ stx.kron(p, stx.identity(2)),
            (inverse + stx.identity(4)) @ p @ stx.diag(np.ones(4)),
        ):
            for query in (stx.diagonal, stx.trace):
                assert (
                    int(stx.results(query(a), limits=_limits(stream)).status)
                    == stx.Status.UNRESOLVED
                )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_compiled_recovery(dtype):
    with stx.use_backend("jax"):
        p = stx.dense(jnp.eye(4, dtype=dtype)[jnp.array([1, 0, 2, 3])])

        def evaluate(x):
            return stx.results(stx.trace(p.T @ stx.inv(_band(x)) @ p))

        good = jnp.eye(4, dtype=dtype)
        fallback = evaluate(good)

        def value(x):
            return stx.recover(evaluate(x), fallback).value

        @jax.jit
        def derivatives(x):
            return evaluate(x).status, jax.grad(value)(x), jax.jvp(value, (x,), (x,))[1]

        status, gradient, tangent = derivatives(jnp.asarray(_matrix(dtype)))
        assert int(status) == stx.Status.UNRESOLVED
        np.testing.assert_array_equal(gradient, np.zeros((4, 4)))
        assert tangent == 0
        status, gradient, tangent = derivatives(good)
        assert int(status) == stx.Status.OK
        np.testing.assert_array_equal(gradient, -np.eye(4))
        assert tangent == -4


@pytest.mark.torch
def test_torch_projection():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        p = stx.dense(torch.eye(4, dtype=torch.float64)[[1, 0, 2, 3]])
        inverse = stx.inv(_band(torch.tensor(_matrix(np.float64))))
        for query in (stx.diagonal, stx.trace):
            result = stx.results(query(p.H @ inverse @ p))
            assert int(result.status) == stx.Status.UNRESOLVED
            assert result.value.isnan().all()


@pytest.mark.parametrize("stream", [False, True])
def test_scaled_diagonal_and_trace_with_diagonal(stream):
    with stx.use_backend("numpy"):
        d = stx.diag(np.arange(1.0, 5.0))
        p = stx.dense(np.eye(4)[[1, 0, 2, 3]])
        bad = stx.inv(3 * _band(_matrix(np.float64)))
        healthy = stx.inv(3 * _band(np.eye(4)))
        for query in (stx.diagonal, stx.trace):
            failed = stx.results(query(d @ bad @ p), limits=_limits(stream))
            assert int(failed.status) == stx.Status.UNRESOLVED
            result = stx.results(query(healthy @ d), limits=_limits(stream))
            assert result.ok
            expected = np.arange(1.0, 5.0) / 3
            np.testing.assert_allclose(
                result.value, expected if query is stx.diagonal else expected.sum()
            )


def test_thin_sandwich_reuses_the_solve():
    with stx.use_backend("numpy"):
        h = stx.dense(np.eye(4)[:, -1:])
        inverse = stx.inv(stx.dense(_matrix(np.float64)))
        limits = stx.Limits(max_dense_entries=0, max_column_loops=0)
        for query in (stx.diagonal, stx.trace):
            q = query(h.H @ inverse @ h)
            plan = stx.plan(q, limits=limits)
            ops = [instruction.op for instruction in plan._program.body]
            assert ops.count("lu") == 1
            assert ops.count("solve_triangular") == 2
            result = plan.results(q)
            assert result.ok
            np.testing.assert_allclose(result.value, 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("stream", [True, False])
def test_partial_projection_cannot_hide_the_schur_correction(dtype, stream):
    matrix = _matrix(dtype)
    # The second column grows only as 1/sqrt(eps). Its third entry is
    # rounded to zero, even though the exact entry is of order one.
    assert abs(_exact_inverse(matrix)[2, 1]) > Fraction(1, 10)
    with stx.use_backend("numpy"):
        inverse = stx.inv(_band(matrix))
        second = stx.dense(np.eye(4, dtype=dtype)[:, 1:2])
        fourth = stx.dense(np.eye(4, dtype=dtype)[:, 3:])
        permutation = stx.dense(np.eye(4, dtype=dtype)[[1, 0, 2, 3]])
        for q in (
            stx.diagonal(inverse @ permutation, -2),
            stx.diagonal(inverse @ second, -2),
            stx.trace(second.H @ inverse @ second),
        ):
            assert int(stx.results(q, limits=_limits(stream)).status) == stx.Status.UNRESOLVED
        result = stx.results(stx.diagonal(inverse @ fourth, -3), limits=_limits(stream))
        assert result.ok
        np.testing.assert_array_equal(result.value, [1])


def test_covariance_inverse_diagonal_joint_cost():
    # Cholesky and one triangular solve cost 4n³/3. The reverse pass
    # can reuse that solve to form K⁻¹ once and do one matrix product.
    with stx.use_backend("numpy"):
        n = 32
        k = stx.dense(np.eye(n) + np.ones((n, n)), stx.positive_definite)
        plan = stx.plan(stx.diagonal(stx.inv(k)), optimize="joint")
        assert int(plan.joint_cost.forward.flops) < 2 * n**3
        assert int(plan.joint_cost.reverse.flops) < 6 * n**3
        assert [i.op for i in plan._program.body].count("solve_triangular") == 1


@pytest.mark.parametrize(
    "dtype,conditions", [(np.float32, (100, 200, 1000)), (np.float64, (1e7, 1e8, 1e10))]
)
@pytest.mark.parametrize("pd", [False, True])
def test_inverse_diagonal_projected_pullback(dtype, conditions, pd):
    with stx.use_backend("jax"):
        weights = jnp.array([1, 2], dtype=dtype)

        @jax.jit
        @jax.value_and_grad
        def objective(k):
            coefficient = stx.dense(k, stx.positive_definite) if pd else stx.dense(k)
            entries = stx.compute(stx.diagonal(stx.inv(coefficient)), errors="nan")
            return weights @ entries

        for condition in conditions:
            k = np.array([[1 + 2 / condition, 1], [1, 1 + 2 / condition]], dtype)
            inverse = _exact_inverse(k)
            value, gradient = objective(jnp.asarray(k))
            expected = -(inverse @ np.diag([1, 2]) @ inverse).astype(float)
            tol = 4 * np.finfo(dtype).eps * condition
            np.testing.assert_allclose(value, 3 * float(inverse[0, 0]), rtol=tol)
            np.testing.assert_allclose(gradient, expected, rtol=tol)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("t", [1e-8, 1e-9])
def test_cancelling_projected_entry(stream, t):
    k = np.array([[1, 0.7, 0.3], [0.7, 0.49 + t, 0.21], [0.3, 0.21, 0.09 + t]])
    m = np.zeros((3, 3))
    m[:, 1] = [0, 1.432267632051065e-08, 1.0000000028043132]
    exact = _exact_inverse(k) @ np.vectorize(Fraction)(m)
    assert Fraction(9, 10) < exact[1, 1] < Fraction(13, 10)
    assert exact[2, 1] > 10**7
    with stx.use_backend("numpy"):
        product = stx.inv(stx.dense(k)) @ stx.dense(m)
        for a in (product, product.T):
            for query in (stx.trace, stx.diagonal):
                result = stx.results(query(a), limits=_limits(stream))
                assert int(result.status) == stx.Status.UNRESOLVED


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype,condition", [(np.float32, 1e6), (np.float64, 3e15)])
def test_gram_small_component_in_sensitive_direction(backend, dtype, condition):
    # A small component along the last eigenvector barely changes the
    # whitened length, but dominates the norm of the full solution.
    q = np.linalg.qr(np.random.default_rng(8).normal(size=(5, 5)))[0]
    k = (q * [1, 0.8, 0.5, 0.3, 1 / condition]) @ q.T
    k = ((k + k.T) / 2).astype(dtype)
    good = q[:, :1].astype(dtype)
    bad = (q[:, :1] + (10 / np.sqrt(condition)) * q[:, -1:]).astype(dtype)
    words = np.vectorize(lambda x: Fraction(float(x)))(bad)
    exact = float((words.T @ _exact_inverse(k) @ words)[0, 0])
    assert 50 < exact < 200
    xp = np if backend == "numpy" else jnp
    with stx.use_backend(backend):
        inverse = stx.inv(stx.dense(xp.asarray(k), stx.positive_definite))

        def queries(column):
            g = stx.dense(xp.asarray(column))
            return (
                stx.trace(g.T @ inverse @ g),
                stx.trace(inverse @ g @ g.T),
                stx.diagonal(g.T @ inverse @ g),
            )

        for sensitive, benign in zip(queries(bad), queries(good), strict=True):
            plans = [stx.plan(sensitive)]
            if isinstance(sensitive, DiagonalEntries):
                # Exercise the shared dual-solve check independently of the
                # Cholesky-specific reduction and of a dense Gram readout.
                plans.append(
                    stx.plan(
                        sensitive,
                        limits=_limits(True),
                        rules=stx.api.default_rules.without("trace_cholesky_gram"),
                    )
                )
            elif backend == "numpy":
                # A joint trace plan can otherwise diagonalize the completed
                # Gram matrix and lose all information about the solve.
                plans.append(
                    stx.plan(
                        sensitive,
                        optimize="joint",
                        rules=stx.api.default_rules.without("trace_from_diagonal"),
                    )
                )
            for plan in plans:
                assert int(plan.results(sensitive).status) == stx.Status.UNRESOLVED
                healthy = plan.results(benign)
                assert healthy.ok
                np.testing.assert_allclose(healthy.value, 1, rtol=32 * np.finfo(dtype).eps)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"optimize": "joint"}, id="joint"),
        pytest.param({"limits": stx.Limits(max_flops=600)}, id="flop-cap"),
    ],
)
@pytest.mark.parametrize("readout", ["diagonal", "trace", "cyclic"])
def test_gram_projection_survives_plan_selection(options, readout):
    # A factorization of the completed product can fit under the cap or
    # cost less in reverse, but it can no longer check the original solve.
    q = np.linalg.qr(np.random.default_rng(8).normal(size=(5, 5)))[0]
    condition = 3e15
    k = (q * [1, 0.8, 0.5, 0.3, 1 / condition]) @ q.T
    with stx.use_backend("numpy"):
        inverse = stx.inv(stx.dense((k + k.T) / 2, stx.positive_definite))

        def query(column):
            g = stx.dense(column)
            if readout == "cyclic":
                return stx.trace(inverse @ g @ g.T)
            gram = g.T @ inverse @ g
            return stx.diagonal(gram) if readout == "diagonal" else stx.trace(gram)

        sensitive = query(q[:, :1] + (10 / np.sqrt(condition)) * q[:, -1:])
        plan = stx.plan(sensitive, **options)
        assert int(plan.results(sensitive).status) == stx.Status.UNRESOLVED
        healthy = plan.results(query(q[:, :1]))
        assert healthy.ok
        np.testing.assert_allclose(healthy.value, 1, rtol=32 * np.finfo(float).eps)


@pytest.mark.parametrize("query", [stx.diagonal, stx.trace])
def test_joint_plan_preserves_cancelling_projection(query):
    t = 1e-9
    k = np.array([[1, 0.7, 0.3], [0.7, 0.49 + t, 0.21], [0.3, 0.21, 0.09 + t]])
    m = np.zeros((3, 3))
    m[:, 1] = [0, 1.432267632051065e-08, 1.0000000028043132]
    with stx.use_backend("numpy"):
        projected = query(stx.inv(stx.dense(k)) @ stx.dense(m))
        plan = stx.plan(projected, optimize="joint")
        assert int(plan.results(projected).status) == stx.Status.UNRESOLVED


def _cancelling_projection(t):
    k = np.array([[1, 0.7, 0.3], [0.7, 0.49 + t, 0.21], [0.3, 0.21, 0.09 + t]])
    m = np.zeros((3, 3))
    m[:, 1] = [0, 1.432267632051065e-08, 1.0000000028043132]
    exact = _exact_inverse(k) @ np.vectorize(Fraction)(m)
    assert Fraction(9, 10) < exact.trace() < Fraction(13, 10)
    return k, m


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("prop", [stx.hermitian, stx.positive_definite])
@pytest.mark.parametrize("options", [{"optimize": "joint"}, {"limits": _limits(True)}])
def test_eigenbasis_projected_cancellation(backend, prop, options):
    xp = np if backend == "numpy" else jnp
    with stx.use_backend(backend):

        def query(k, m):
            return stx.trace(stx.inv(stx.dense(xp.asarray(k), prop)) @ stx.dense(xp.asarray(m)))

        plan = stx.plan(query(*_cancelling_projection(1e-9)), **options)
        for t in (1e-8, 1e-9):
            assert (
                int(plan.results(query(*_cancelling_projection(t))).status) == stx.Status.UNRESOLVED
            )
        # A well-conditioned cancellation of large terms is benign.
        healthy = plan.results(query(np.eye(3), np.diag([1e6, -1e6, 0.0])))
        assert healthy.ok
        np.testing.assert_allclose(healthy.value, 0, atol=1e-9)


@pytest.mark.parametrize("options", [{"optimize": "joint"}, {"limits": stx.Limits(max_flops=600)}])
@pytest.mark.parametrize("readout", [stx.trace, stx.diagonal])
def test_wrapped_inverse_projection(readout, options):
    k, m = _cancelling_projection(1e-9)
    with stx.use_backend("numpy"):

        def queries(matrix):
            a = stx.inv(stx.dense(matrix)) @ stx.dense(m)
            return [readout(b) for b in (2 * a, a + stx.identity(3), a + a.T, (a + a.H).T)]

        for bad, good in zip(queries(k), queries(np.eye(3)), strict=True):
            plan = stx.plan(bad, **options)
            assert int(plan.results(bad).status) == stx.Status.UNRESOLVED
            assert plan.results(good).ok


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "dtype,conditions", [(np.float32, (1e4,)), (np.float64, (1e8, 1e10, 1e12))]
)
@pytest.mark.parametrize("shared", [True, False])
def test_cyclic_inverse_variation(stream, dtype, conditions, shared):
    with stx.use_backend("numpy"):

        def query(k, v, rotation):
            b = stx.inv(stx.dense(k))
            other = b if shared else stx.inv(stx.dense(k.copy()))
            factors = [b, stx.diag(np.ones(2, dtype)), other, stx.dense(v)]
            a, b, c, d = factors[rotation:] + factors[:rotation]
            return stx.trace(a @ b @ c @ d)

        bad = np.array([[1, 0], [2, 1 + np.finfo(dtype).eps]], dtype)
        good = np.eye(2, dtype=dtype)
        for rotation in range(4):
            plan = stx.plan(query(good, bad, rotation), limits=_limits(stream))
            assert [i.op for i in plan._program.body].count("lu") == (1 if shared else 2)
            for condition in conditions:
                k = np.array([[1 + 2 / condition, 1], [1, 1 + 2 / condition]], dtype)
                assert int(plan.results(query(k, bad, rotation)).status) == stx.Status.UNRESOLVED
                healthy = plan.results(query(k, good, rotation))
                inverse = _exact_inverse(k)
                assert healthy.ok
                np.testing.assert_allclose(
                    healthy.value,
                    float((inverse @ inverse).trace()),
                    rtol=4 * np.finfo(dtype).eps * condition,
                )


@pytest.mark.parametrize("dtype,conditions", [(np.float32, (1e3, 1e4)), (np.float64, (1e8, 1e9))])
@pytest.mark.parametrize("pd", [False, True])
def test_inverse_diagonal_jacobians(dtype, conditions, pd):
    with stx.use_backend("jax"):

        def f(x):
            k = stx.dense(x, stx.positive_definite) if pd else stx.dense(x)
            return stx.compute(stx.diagonal(stx.inv(k)), errors="nan")

        @jax.jit
        def derivatives(x):
            tangent = jnp.eye(2, dtype=dtype)
            return jax.jvp(f, (x,), (tangent,))[1], jax.jacfwd(f)(x), jax.jacrev(f)(x)

        for condition in conditions:
            k = np.array([[1 + 2 / condition, 1], [1, 1 + 2 / condition]], dtype)
            inverse = _exact_inverse(k)
            jacobian = -(inverse[:, :, None] * inverse.T[:, None, :]).astype(float)
            tol = 4 * np.finfo(dtype).eps * condition
            jvp, forward, reverse = derivatives(jnp.asarray(k))
            np.testing.assert_allclose(jvp, -np.diag(inverse @ inverse).astype(float), rtol=tol)
            np.testing.assert_allclose(forward, jacobian, rtol=tol)
            np.testing.assert_allclose(reverse, jacobian, rtol=tol)


def test_low_rank_inverse_diagonal_pullback_keeps_the_feature_cut():
    # The compiled Gaussian example differentiates only the diagonal noise.
    # Pulling its trace back to ambient space unrolls n solves in Torch.
    n, rank = 1000, 10
    rng = np.random.default_rng(177)
    with stx.use_backend("numpy"):
        noise = stx.diag(np.ones(n), stx.positive_definite)
        k = noise + stx.low_rank(rng.standard_normal((n, rank)))
        query = stx.inv(k) @ rng.standard_normal(n), stx.logdet(k), stx.diagonal(stx.inv(k))
        reverse = stx.plan(query)._reverse._activity(active_inputs=(0,)).scalar_program
    assert column_loops(reverse) == 0
    assert int(reverse.work.flops) < 30 * n * rank**2


@pytest.mark.parametrize("stream", [True, False])
def test_projection_inside_longer_products(stream):
    k, m = _cancelling_projection(1e-9)
    with stx.use_backend("numpy"):

        def queries(matrix):
            a = stx.inv(stx.dense(matrix))
            b, c = stx.dense(m), stx.dense(np.eye(3))
            picks = stx.selection(np.array([1, 1, 2]), 3)
            yield stx.diagonal(picks @ a @ b @ picks.T, 1)
            for product in (c @ a @ b @ c, b @ c @ a, (a @ b + stx.identity(3)) @ c):
                yield stx.diagonal(product)
                yield stx.trace(product)

        for bad, good in zip(queries(k), queries(np.eye(3)), strict=True):
            plan = stx.plan(bad, limits=_limits(stream))
            assert int(plan.results(bad).status) == stx.Status.UNRESOLVED
            assert plan.results(good).ok


@pytest.mark.parametrize("low_rank", [False, True])
def test_conditioned_variance_with_inverse_in_observation(low_rank):
    from structax.distributions import Gaussian

    with stx.use_backend("numpy"):
        u = np.arange(8).reshape(4, 2) / 20
        k = np.eye(4) + u @ u.T
        covariance = stx.identity(4) + stx.low_rank(u) if low_rank else stx.dense(k)
        limits = stx.Limits(max_dense_entries=64, working_dtype="float64")
        prior = Gaussian.from_covariance(covariance, limits=limits).factor()
        design = np.arange(20).reshape(5, 4) / 10
        h = stx.dense(design) @ stx.inv(prior.operator)
        precision = stx.diag(np.ones(5), stx.positive_semidefinite)
        post = prior.condition(h, np.ones(5), noise_precision=precision)
        result = post.variance.results()
        assert result.ok
        reference = k - design.T @ np.linalg.solve(
            np.eye(5) + design @ np.linalg.solve(k, design.T), design
        )
        np.testing.assert_allclose(result.value, reference.diagonal())


@pytest.mark.parametrize("stream", [True, False])
def test_zero_direction_in_solve_chain(stream):
    with stx.use_backend("numpy"):
        a = stx.inv(stx.dense(np.array([[2.0, 1.0], [1.0, 3.0]])))
        b = stx.inv(stx.dense(np.eye(2)))
        q = stx.diagonal(a @ stx.diag(np.array([1.0, 0.0])) @ b)
        result = stx.results(q, limits=_limits(stream))
        assert result.ok
        np.testing.assert_allclose(result.value, [0.6, 0.0])
        for zero in (stx.diag(np.zeros(2)), stx.dense(np.zeros((2, 2)))):
            result = stx.results(stx.diagonal(a @ zero @ b), limits=_limits(stream))
            assert result.ok
            np.testing.assert_array_equal(result.value, np.zeros(2))


@pytest.mark.parametrize("readout", [stx.trace, stx.diagonal])
def test_thin_multiplier_cancelling_projection(readout):
    k, m = _cancelling_projection(1e-9)
    with stx.use_backend("numpy"):

        def query(matrix):
            u = stx.dense(m[:, 1:2])
            weight = stx.dense(np.eye(3)[1:2])
            return readout(stx.inv(stx.dense(matrix)) @ u @ weight)

        plan = stx.plan(query(k))
        assert int(plan.results(query(k)).status) == stx.Status.UNRESOLVED
        good = plan.results(query(np.eye(3)))
        assert good.ok
        np.testing.assert_allclose(good.value, m.trace() if readout is stx.trace else m.diagonal())


@pytest.mark.parametrize(
    "dtype,condition", [(np.float32, 1e4), (np.float64, 1e8), (np.float64, 1e10)]
)
def test_weighted_inverse_square_trace(dtype, condition):
    k = np.array([[1 + 2 / condition, 1], [1, 1 + 2 / condition]], dtype)
    with stx.use_backend("numpy"):
        b = stx.inv(stx.dense(k))
        d = stx.diag(np.array([1, 2], dtype))
        result = stx.results(stx.trace(b @ d @ b))
        assert result.ok
        inverse = _exact_inverse(k)
        reference = (inverse @ np.diag([1, 2]) @ inverse).trace()
        np.testing.assert_allclose(
            result.value, float(reference), rtol=4 * np.finfo(dtype).eps * condition
        )


@pytest.mark.parametrize(
    "dtype,condition",
    [(np.float32, 1e4), (np.float64, 1e8), (np.float64, 1e10), (np.float64, 1e12)],
)
def test_roundoff_between_cyclic_solves(dtype, condition):
    q = np.array([[0.8, -0.6], [0.6, 0.8]], dtype)
    k = (q * np.array([1, 1 / condition], dtype)) @ q.T
    v = q[:, :1] @ q[:, :1].T
    with stx.use_backend("numpy"):

        def query(rotation, middle):
            b = stx.inv(stx.dense(k))
            factors = [b, stx.diag(np.ones(2, dtype)), b, stx.dense(middle)]
            a, b, c, d = factors[rotation:] + factors[:rotation]
            return stx.trace(a @ b @ c @ d)

        inverse = _exact_inverse(k)
        for rotation in range(4):
            bad = query(rotation, v)
            plan = stx.plan(bad, limits=_limits(True))
            assert int(plan.results(bad).status) == stx.Status.UNRESOLVED
            healthy = plan.results(query(rotation, np.eye(2, dtype=dtype)))
            assert healthy.ok
            np.testing.assert_allclose(
                healthy.value,
                float((inverse @ inverse).trace()),
                rtol=4 * np.finfo(dtype).eps * condition,
            )


def test_kronecker_conditioning_skips_infeasible_column_policies(monkeypatch):
    """Bound search work for the optional posterior diagonal, independent of CPU speed."""
    from structax.api import clear_plan_caches
    from structax.distributions import Gaussian
    from structax.planner import extract

    clear_plan_caches()
    select = extract.select
    attempts = 0

    def bounded_select(graph):
        nonlocal attempts
        attempts += 1
        assert attempts <= 100, "enumerating solve policies for a forbidden column loop"
        return select(graph)

    monkeypatch.setattr(extract, "select", bounded_select)
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 4, 4))
    a, b = a @ a.T + 4 * np.eye(4), b @ b.T + 4 * np.eye(4)
    h = rng.normal(size=(2, 16))
    covariance = stx.kron(
        stx.dense(jnp.asarray(a), stx.positive_definite),
        stx.dense(jnp.asarray(b), stx.positive_definite),
    )
    prior = Gaussian.from_covariance(
        covariance,
        limits=stx.Limits(max_dense_entries=0, max_column_loops=0),
        method=stx.methods.CG(rtol=1e-12),
    )
    posterior = prior.condition(stx.dense(jnp.asarray(h)), jnp.ones(2), noise=1.0)
    mean = posterior.mean.results()
    assert mean.ok
    cross = np.kron(a, b) @ h.T
    expected = cross @ np.linalg.solve(h @ cross + np.eye(2), np.ones(2))
    np.testing.assert_allclose(mean.value, expected, rtol=1e-9, atol=1e-12)
