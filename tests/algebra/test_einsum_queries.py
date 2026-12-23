"""The public tensor API, including mixed operator trees and native transforms."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value

import structax as stx


def compound_update_inputs():
    rng = np.random.default_rng(51)
    u, v = (rng.normal(size=(2, 8, 1)).astype("f") * 0.1 for _ in range(2))
    return u, v, np.linspace(1, 2, 8, dtype="f"), rng.normal(size=8).astype("f")


def compound_update_queries(u, v, d, y, *, solve_method=None):
    covariance = stx.diag(d, stx.positive_definite) + stx.einsum("bir,bjr->ij", u, v)
    return stx.solve(covariance, y, method=solve_method), stx.logabsdet(covariance)


def dense_compound_update_answers(u, v, d, y, xp=np):
    a = xp.diag(d) + xp.einsum("bir,bjr->ij", u, v)
    return xp.linalg.solve(a, y), xp.linalg.slogdet(a)[1]


def evaluate_compound_update(u, v, d, y):
    return stx.results(compound_update_queries(u, v, d, y), limits=stx.Limits(max_dense_entries=16))


def test_compound_update_reuses_the_plan_when_values_change():
    args = compound_update_inputs()
    with stx.use_backend("numpy"):
        q = compound_update_queries(*args)
        plan = stx.plan(q, limits=stx.Limits(max_dense_entries=16))
        assert isinstance(plan, stx.api.Plan)
        assert "woodbury" in plan.explain() and "lu" in {ins.op for ins in plan._program.body}
        assert "[shared]" in stx.explain(q, limits=stx.Limits(max_dense_entries=16))
        assert plan.cost() == stx.cost(q, limits=stx.Limits(max_dense_entries=16))
        for c in (1, 2):
            data = (args[0] * c, *args[1:])
            for r, expected in zip(
                plan.results(compound_update_queries(*data)),
                dense_compound_update_answers(*data),
                strict=True,
            ):
                assert_ok_value(r, expected, rtol=2e-05, atol=2e-05)
        checked_result = plan.results(q)[0]
        assert checked_result.diagnostics.backward_error < 1e-5
        unchecked = stx.results(q, verify_residuals=False, limits=stx.Limits(max_dense_entries=16))
        assert np.isnan(unchecked[0].diagnostics.backward_error)
        no_formation = stx.Limits(max_dense_entries=0)
        with pytest.raises(stx.PlanningError, match="Limits.max_dense_entries is 0"):
            stx.plan(q[0], limits=no_formation)
        auto, _ = compound_update_queries(*args, solve_method=stx.methods.Auto())
        matrix_free = stx.plan(auto, limits=no_formation)
        assert matrix_free.methods == (stx.methods.GMRES,) and not matrix_free.exact
        iterative = matrix_free.results(auto)
        assert_ok_value(iterative, dense_compound_update_answers(*args)[0], rtol=2e-05, atol=2e-05)
        assert iterative.diagnostics.iterations > 0


def test_jax_differentiates_batched_compound_updates_under_jit():
    u, v, d, y = map(jnp.asarray, compound_update_inputs())

    def loss(t):
        answers = evaluate_compound_update(t, v, d, y)
        return answers[1].value, answers

    evaluate = jax.jit(jax.vmap(jax.value_and_grad(loss, has_aux=True)))
    (_, (x, ld)), grad = evaluate(jnp.stack((u, 2 * u)))
    for i, t in enumerate((np.asarray(u), 2 * np.asarray(u))):
        solution, log = dense_compound_update_answers(t, v, d, y)
        np.testing.assert_allclose(x.value[i], solution, rtol=2e-5)
        np.testing.assert_allclose(ld.value[i], log, rtol=2e-5)
        a = np.diag(d) + np.einsum("bir,bjr->ij", t, v)
        derivative = np.linalg.inv(a).T
        np.testing.assert_allclose(grad[i], np.einsum("ij,bjr->bir", derivative, v), atol=2e-6)
    assert np.all(x.status == 0) and np.all(ld.status == 0)


@pytest.mark.torch
def test_torch_batches_compound_updates():
    torch = pytest.importorskip("torch")
    args = compound_update_inputs()
    with stx.use_backend("torch"):
        u, v, d, y = map(torch.from_numpy, args)
        x, ld = torch.vmap(evaluate_compound_update, in_dims=(0, None, None, None))(
            torch.stack((u, 2 * u)), v, d, y
        )
        refs = [dense_compound_update_answers(t * args[0], *args[1:]) for t in (1, 2)]
        assert_ok_value(x, np.stack([r[0] for r in refs]), rtol=2e-05, atol=2e-05)
        assert_ok_value(ld, np.stack([r[1] for r in refs]), rtol=2e-05, atol=2e-05)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reductions_and_views(dtype):
    with stx.use_backend("numpy"):
        for rank in (1, 2, 3, 4):
            a = np.arange(3**rank, dtype=dtype).reshape((3,) * rank)
            t = stx.einsum("abcd"[:rank] + "->" + "abcd"[:rank], a)
            for axis in (None, -1, (0, -1) if rank > 1 else ()):
                for fn, method, ref in [
                    (stx.tensor_ops.sum, t.sum, a.sum),
                    (stx.tensor_ops.mean, t.mean, a.mean),
                ]:
                    first, second = stx.results((fn(a, axis=axis), method(axis=axis)))
                    assert_ok_value(first, ref(axis=axis), rtol=2e-05, atol=2e-05)
                    assert_ok_value(second, ref(axis=axis), rtol=2e-05, atol=2e-05)
                    assert first.value.dtype == second.value.dtype == dtype
            axes = tuple(reversed(range(rank)))
            assert_ok_value(
                stx.results(t.transpose(axes)),
                a.transpose(axes),
                rtol=2e-05,
                atol=2e-05,
            )
        integers = np.array([100, 100, 100], dtype=np.int8)
        assert_ok_value(
            stx.results(stx.tensor_ops.sum(integers)),
            np.sum(integers),
            rtol=2e-05,
            atol=2e-05,
        )
        assert_ok_value(
            stx.results(stx.tensor_ops.mean(integers)),
            np.mean(integers),
            rtol=2e-05,
            atol=2e-05,
        )
        a = np.stack((2 * np.eye(3), 3 * np.eye(3))).astype(dtype)
        op = stx.tensor_ops.as_operator(
            stx.tensor_ops.mean(a, axis=0), out_axes=(0,), in_axes=(-1,)
        )
        k = op + stx.diag(np.ones(3, dtype=dtype))
        x, ld = stx.results((stx.solve(k, np.ones(3, dtype=dtype)), stx.logdet(k)))
        assert_ok_value(x, np.ones(3) / 3.5, rtol=2e-05, atol=2e-05)
        assert_ok_value(ld, 3 * np.log(3.5), rtol=2e-05, atol=2e-05)
        dense = stx.dense(a[0])
        assert_ok_value(
            stx.results(dense.mean(axis=1)),
            a[0].mean(axis=1),
            rtol=2e-05,
            atol=2e-05,
        )
        assert_ok_value(stx.results(dense.sum()), a[0].sum(), rtol=2e-05, atol=2e-05)
        assert_ok_value(stx.results(dense.transpose((1, 0))), a[0].T, rtol=2e-05, atol=2e-05)
    with jax.enable_x64():
        z = jnp.arange(9, dtype=dtype).reshape((3, 3))
        result = jax.jit(lambda a: stx.results(stx.tensor_ops.mean(a, axis=-1)))(z)
        assert_ok_value(result, jnp.mean(z, axis=-1), rtol=2e-05, atol=2e-05)
        assert result.value.dtype == dtype


def test_tucker_inverse_and_kron_solve():
    rng = np.random.default_rng(12)
    a = np.array([[2.0, 0.3], [0.3, 1.0]])
    b = np.diag([4.0, 2.0, 3.0])
    u, v = rng.normal(size=(2, 2)), rng.normal(size=(3, 2))
    core = rng.normal(size=(2, 2, 2))
    with stx.use_backend("numpy"):
        k1, k2 = stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
        t = stx.einsum("abc,ia,jb->ijc", core, u, v)
        inverse = stx.inv(stx.kron(k1, k2))
        z = stx.einsum("ijab,abc->ijc", inverse, t)
        tensor = np.einsum("abc,ia,jb->ijc", core, u, v)
        k = np.kron(a, b)
        assert_ok_value(
            stx.results(z),
            np.linalg.solve(k, tensor.reshape(6, 2)).reshape(2, 3, 2),
            rtol=2e-05,
            atol=2e-05,
        )
        op = stx.einsum("ia,jb->ij|ab", k1, k2)
        for y in (tensor.ravel()[:6], tensor[:, :, 0]):
            x, ld = stx.results((stx.solve(op, y), stx.logdet(op)))
            assert_ok_value(
                x, np.linalg.solve(k, y.ravel()).reshape(y.shape), rtol=2e-05, atol=2e-05
            )
            assert_ok_value(ld, np.linalg.slogdet(k)[1], rtol=2e-05, atol=2e-05)


def test_trace_diagonal_and_operator_arithmetic():
    with stx.use_backend("numpy"):
        a = np.array([[2.0, 0.2], [0.2, 3.0]])
        y = np.array([1.0, 2.0])
        t = stx.einsum("ij->ij", a)
        tr = stx.einsum("ii->", t)
        d = stx.einsum("ii->i", t)
        qs = (
            stx.trace(t),
            stx.diagonal(t),
            stx.apply(stx.diag(d), y),
            tr * t,
            stx.linalg.dense_entries(stx.inv(t)),
            (t - t.T / 2) @ y,
            stx.slogdet(t),
            stx.eigvals(t),
        )
        for r, ref in zip(
            stx.results(qs),
            (
                a.trace(),
                a.diagonal(),
                a.diagonal() * y,
                a.trace() * a,
                np.linalg.inv(a),
                a @ y / 2,
                np.linalg.slogdet(a),
                np.linalg.eigvalsh(a)[::-1],
            ),
            strict=True,
        ):
            assert_ok_value(r, ref, rtol=2e-05, atol=2e-05)


def test_contraction_covariance_supports_gaussian_density_conditioning_and_sampling():
    u, _, d, y = compound_update_inputs()
    with stx.use_backend("numpy"):
        cov = stx.diag(d, stx.positive_definite) + stx.einsum("bir,bjr->ij", u, u)
        prior = stx.distributions.Gaussian.from_covariance(cov)
        a = np.diag(d) + np.einsum("bir,bjr->ij", u, u)
        assert_ok_value(prior.mean.results(), np.zeros_like(y), rtol=2e-05, atol=2e-05)
        quad = y @ np.linalg.solve(a, y)
        assert_ok_value(
            prior.log_prob.results(y),
            -(quad + np.linalg.slogdet(a)[1] + len(y) * np.log(2 * np.pi)) / 2,
            rtol=2e-05,
            atol=2e-05,
        )
        h = np.eye(len(y), dtype="f")[:2]
        post = prior.condition(stx.dense(h), y[:2], noise=stx.identity(2))
        assert_ok_value(
            post.mean.results(),
            a @ h.T @ np.linalg.solve(h @ a @ h.T + np.eye(2), y[:2]),
            rtol=2e-05,
            atol=2e-05,
        )
        draw = prior.sample.results(73, num_samples=3)
        assert draw.value.shape == (len(y), 3)
        assert_ok_value(draw, prior.sample(73, num_samples=3), rtol=2e-05, atol=2e-05)


@pytest.mark.parametrize("check", [True, False])
@pytest.mark.parametrize("code", list(stx.Status))
def test_stored_factor_status_survives_extraction_and_cancellation(check, code):
    from structax.algebra import TensorNetwork

    with stx.use_backend("numpy"):
        d = stx.diag(np.array([2.0, 3.0]))
        factor = stx.operators.Factored(d, d, np.int32(code))
        g = TensorNetwork.from_array(factor)
        iso = TensorNetwork.from_array(
            stx.operators.Factored(stx.identity(2), stx.identity(2), np.int32(code)),
            properties=(stx.properties.isometric,),
        )
        rhs = np.ones(2)
        for query, expected in (
            (g @ rhs, [2, 3]),
            (stx.linalg.dense_entries((g + g) - (g + g)), np.zeros((2, 2))),
            (0 * g, np.zeros((2, 2))),
            (iso.H @ iso, np.eye(2)),
            (stx.solve(g, rhs), [0.5, 1 / 3]),
        ):
            result = stx.results(query, verify_residuals=check)
            assert result.status == code
            if code == stx.Status.OK:
                np.testing.assert_allclose(result.value, expected)
            else:
                assert np.isnan(result.value).all()
        columns, sibling = stx.results((g @ np.ones((2, 3)), stx.trace(d)), verify_residuals=check)
        np.testing.assert_array_equal(columns.status, np.full(3, code))
        if code:
            assert np.isnan(columns.value).all()
        assert sibling.ok and sibling.value == 5


@pytest.mark.parametrize(
    "a", [np.diag([-1.0, -2.0]), np.diag([-1.0, -2.0, 3.0]), np.array([[1.0, 2.0], [0.0, 1.0]])]
)
def test_logdet_requires_positive_definiteness_even_if_determinant_is_positive(a):
    with stx.use_backend("numpy"):
        g = stx.einsum("ij->ij", a)
        for check in (False, True):
            result = stx.results(stx.logdet(g), verify_residuals=check)
            assert result.status == stx.Status.VIOLATED and np.isnan(result.value)
        np.testing.assert_allclose(stx.compute(stx.slogdet(g)), np.linalg.slogdet(a))


def test_logdet_pd_kronecker_product_of_negative_factors():
    with stx.use_backend("numpy"):
        a, b = -np.diag([2.0, 3.0]), -np.diag([4.0, 1.0])
        g = stx.einsum("ia,jb->ij|ab", a, b)
        for op in (g, stx.assume(g, stx.positive_definite)):
            assert_ok_value(
                stx.results(stx.logdet(op), limits=stx.Limits(max_dense_entries=16)),
                np.linalg.slogdet(np.kron(a, b))[1],
                rtol=2e-05,
                atol=2e-05,
            )


def test_logdet_of_pd_low_rank_update():
    u, _, d, _ = compound_update_inputs()
    with stx.use_backend("numpy"):
        cov = stx.diag(d, stx.positive_definite) + stx.einsum("bir,bjr->ij", u, u)
        op = stx.assume(cov, stx.positive_definite)
        assert_ok_value(
            stx.results(stx.logdet(op), limits=stx.Limits(max_dense_entries=16)),
            np.linalg.slogdet(np.diag(d) + np.einsum("bir,bjr->ij", u, u))[1],
            rtol=2e-05,
            atol=2e-05,
        )


def test_shared_spider_reduces_only_requested_boundary_positions():
    from itertools import combinations

    from structax.algebra import Axis

    with stx.use_backend("numpy"):
        g = stx.tensor_ops.TensorNetwork.from_wire(
            Axis(2), outputs=2, inputs=1, weight=np.array([2.0, 3.0])
        )
        entries = stx.compute(g)
        for size in range(4):
            for positions in combinations(range(3), size):
                np.testing.assert_array_equal(stx.compute(g.sum(positions)), entries.sum(positions))
                np.testing.assert_allclose(stx.compute(g.mean(positions)), entries.mean(positions))


@pytest.mark.parametrize("permutation", (False, True))
def test_square_queries_on_differently_factored_boundaries(permutation):
    from scipy.linalg import expm

    with stx.use_backend("numpy"):
        if permutation:
            op = stx.tensor_ops.axis_permutation((2, 3), (1, 0))
            matrix = np.eye(6).reshape(2, 3, 6).transpose(1, 0, 2).reshape(6, 6)
        else:
            matrix = np.diag(np.arange(1.0, 7.0)) + np.diag(np.arange(1.0, 6.0), 1)
            op = stx.tensor_ops.as_operator(matrix.reshape(2, 3, 6), out_axes=(0, 1), in_axes=(2,))
        np.testing.assert_allclose(stx.compute(stx.trace(op)), matrix.trace())
        for offset in (-1, 0, 1):
            np.testing.assert_allclose(
                stx.compute(stx.diagonal(op, offset)), matrix.diagonal(offset)
            )
        ev = stx.compute(stx.eigvals(op))
        np.testing.assert_allclose(
            np.sort_complex(ev.round(8)),
            np.sort_complex(np.linalg.eigvals(matrix).round(8)),
            atol=1e-8,
        )
        rhs = np.arange(6.0)
        np.testing.assert_allclose(stx.compute(stx.solve(op, rhs)), np.linalg.solve(matrix, rhs))
        np.testing.assert_allclose(
            stx.compute(stx.linalg.dense_entries(stx.inv(op))).reshape(6, 6),
            np.linalg.inv(matrix),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            stx.compute(stx.linalg.dense_entries(stx.expm(op))).reshape(6, 6),
            expm(matrix),
            atol=1e-10,
        )


def test_hermitian_graph_spectrum_gradient_is_trace_gradient():
    def trace(a):
        op = stx.assume(stx.einsum("ij->ij", a), stx.hermitian)
        return jnp.real(stx.compute(stx.eigvals(op))).sum()

    np.testing.assert_allclose(jax.jit(jax.grad(trace))(jnp.diag(jnp.array([2.0, 3.0]))), np.eye(2))
