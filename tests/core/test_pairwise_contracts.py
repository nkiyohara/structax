"""Execution boundaries for composed structured queries, transforms, and saved plans."""

import os
import subprocess
import sys
from textwrap import dedent

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


def test_jit_inverse_action_reuses_trace_across_scales():
    @jax.jit
    @stx.compute
    def solve(d, y):
        return stx.inv(stx.diag(d)) @ y

    d = jnp.array([1e-4, 1.0, 1e10], dtype=jnp.float32)
    y = jnp.array([3, -2, 4], dtype=d.dtype)
    with stx.record_plans() as first:
        computed = solve(d, y)
    assert len(first.calls) == 1
    with stx.record_plans() as warm:
        changed = solve(d[::-1], -y)
    assert not warm.calls
    for diag, rhs, actual in ((d, y, computed), (d[::-1], -y, changed)):
        eager = stx.compute(stx.inv(stx.diag(diag)) @ rhs, errors="raise")
        np.testing.assert_array_equal(actual, eager, strict=True)
        np.testing.assert_allclose(actual, rhs / diag, rtol=2e-7, atol=0)


def test_kronecker_determinants_share_saved_checks(tmp_path):
    def terms(d):
        k = stx.kron(stx.diag(d, stx.positive_definite), stx.diag(d, stx.positive_definite))
        return stx.logdet(k), stx.slogdet(k)

    with stx.use_backend("numpy"):
        d = np.array([2, 5], dtype=np.complex64)
        plan = stx.plan(terms(d))
        path = tmp_path / "determinants.json"
        stx.serialization.save_plan(plan, path)
        loaded = stx.serialization.load_plan(path)
        for fmt, prefix in (("mermaid", "flowchart"), ("dot", "digraph")):
            folded = loaded.diagram(format=fmt, checks="fold").source
            shown = loaded.diagram(format=fmt, checks="show").source
            assert prefix in folded and prefix in shown
            assert "! positive_definite" in folded and "verify" in shown
        for values in (d, 2 * d):
            ld, (phase, magnitude) = loaded(terms(values), errors="raise")
            sign, logabs = np.linalg.slogdet(np.kron(np.diag(values), np.diag(values)))
            np.testing.assert_allclose([ld, magnitude], logabs, rtol=2e-7)
            np.testing.assert_equal(phase, sign)


def test_batched_block_inverse_diagonal():
    diagonals = np.array([[3.0, 2.0], [7.0, 4.0]])
    blocks = diagonals[..., None, None]
    lower = np.array([[[0.5j]]])

    def inverse_diagonal(d, off):
        k = stx.structures.block_tridiagonal(d, off, stx.positive_definite)
        return stx.diagonal(stx.inv(k))

    with stx.use_backend("numpy"):
        res = stx.results(stx.batch(inverse_diagonal, blocks, lower, ndims=(1, 0)))
    np.testing.assert_array_equal(res.status, np.zeros(2))
    dense = np.stack([np.diag(d) + [[0, -0.5j], [0.5j, 0]] for d in diagonals])
    np.testing.assert_allclose(stx.values(res), np.linalg.inv(dense).diagonal(axis1=1, axis2=2))


def test_toeplitz_spectrum_and_semiseparable_solve():
    # These two storage schemes describe the same Hermitian matrix.
    with stx.use_backend("numpy"):
        c = np.array([3, 0.25, 0.25], np.float64)
        u = np.full((3, 1), 0.5)
        t = stx.toeplitz(c, stx.positive_definite)
        s = stx.state_space.semiseparable(np.full(3, c[0]), u, u, None, stx.positive_definite)
        rhs = np.array([1.0, -2.0, 4.0])
        spectrum, solution = stx.results(
            (stx.eigvals(t), stx.inv(s) @ rhs), limits=stx.Limits(max_dense_entries=9)
        )
        matrix = np.eye(3) * 2.75 + 0.25
        np.testing.assert_allclose(np.sort(spectrum.unwrap()), np.linalg.eigvalsh(matrix))
        np.testing.assert_allclose(solution.unwrap(), np.linalg.solve(matrix, rhs))


@pytest.mark.parametrize("length", [0, 3])
def test_lti_feedthrough_shape(length):
    with stx.use_backend("numpy"):
        state = np.array([0.5], dtype=np.complex128)
        unit = np.ones_like(state)
        system = stx.state_space.lti_state_space(stx.diag(state), unit, unit, length=length, d=2j)
        y = np.arange(length * 2).reshape(length, 2).astype(state.dtype)
        actual = stx.compute(system @ y, errors="raise")
        steps = np.arange(length)
        lag = steps[:, None] - steps
        impulse = np.where(lag >= 0, 0.5**lag, 0) + 2j * np.eye(length)
        np.testing.assert_allclose(actual, impulse @ y, rtol=5e-15, atol=5e-15, strict=True)


@pytest.mark.parametrize("valid", [True, False], ids=["positive", "violated"])
def test_retained_status_survives_query_projection(valid):
    with stx.use_backend("numpy"):
        matrix = np.diag([4.0, 2.0 if valid else -2.0])
        factor = stx.factor(stx.dense(matrix, stx.positive_definite))
        status = stx.Status.OK if valid else stx.Status.VIOLATED
        assert factor.status == status
        rhs = np.array([1.0, -2.0])
        for query, expected in (
            (stx.inv(factor) @ rhs, np.linalg.solve(matrix, rhs)),
            (stx.diagonal(stx.inv(factor)), np.diag(np.linalg.inv(matrix))),
        ):
            res = stx.results(query)
            assert res.status == status
            if valid:
                np.testing.assert_allclose(stx.values(res, errors="raise"), expected)
                np.testing.assert_allclose(stx.compute(query, errors="raise"), expected)
            else:
                assert np.isnan(stx.values(res)).all()
                assert np.isnan(stx.compute(query, errors="nan")).all()
                with pytest.raises(stx.NumericalError, match="VIOLATED"):
                    stx.compute(query, errors="raise")


@pytest.mark.parametrize("padded", [False, True], ids=["rectangular", "square"])
def test_low_rank_gaussian_conditioning(padded):
    with stx.use_backend("numpy"):
        d = np.array([2.0, 3.0, 4.0])
        u = np.array([[1.0], [-0.5], [0.5]])
        prior = stx.distributions.Gaussian.from_covariance(
            stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        )
        h = np.array([[1, 0, 0.5], [0, 1, 0]])
        y = np.array([2.0, -1.0])
        cov = np.diag(d) + u @ u.T
        gain = np.linalg.solve(h @ cov @ h.T + np.eye(2), h @ cov).T
        design = np.pad(h, ((0, 1), (0, 0))) if padded else h
        post = prior.condition(stx.dense(design), np.pad(y, (0, int(padded))), noise=1.0)
        np.testing.assert_allclose(post.mean(), gain @ y)
        np.testing.assert_allclose(post.variance(), np.diag(cov - gain @ h @ cov))


def test_filter_jit_exponential_complex_action():
    eqx = pytest.importorskip("equinox")

    @eqx.filter_jit
    @stx.compute
    def action(d, y):
        return stx.expm(stx.diag(d)) @ y

    d = jnp.array([0.5j, -1 - 1j], dtype=jnp.complex128)
    y = jnp.array([2.0, 1j])
    np.testing.assert_allclose(action(d, y), np.exp(d) * y, rtol=1e-14)


def test_vmap_handoff_preserves_network_axes_and_gradients():
    # A mapped builder returns operators; another map consumes their logical axes.
    def build(u):
        return stx.rowwise_kron(u, u + 1)

    @stx.compute
    def contract(op, y):
        return stx.apply(op, y)

    u = jnp.arange(12.0).reshape(3, 2, 2)
    y = jnp.arange(4.0)

    def apply(factors):
        return jax.vmap(contract, in_axes=(0, None))(jax.vmap(build)(factors), y)

    def reference(factors):
        return jnp.einsum("bri,brj,ij->br", factors, factors + 1, y.reshape(2, 2))

    np.testing.assert_array_equal(apply(u), reference(u))
    np.testing.assert_array_equal(
        jax.grad(lambda x: apply(x).sum())(u), jax.grad(lambda x: reference(x).sum())(u)
    )


def test_unfoldings_have_the_same_weighted_modes():
    with stx.use_backend("numpy"):
        left = np.array([[1, 2j], [3, -1j]], np.complex64)
        right = np.array([[2, 0], [1j, 3], [4, 2]], np.complex64)
        w = np.array([3, -2j], np.complex64)
        y = np.array([1, 2j, 3], np.complex64)
        cp = stx.cp_unfold((left, right), w)
        tucker = stx.tucker_unfold(np.diag(w), (left, right), row_modes=0)
        res = stx.results((stx.apply(cp, y), stx.apply(tucker, y)))
        expected = ((left * w) @ right.T) @ y
        for value in stx.values(res, errors="raise"):
            np.testing.assert_array_equal(value, expected, strict=True)


def test_boolean_network_permutation():
    with stx.use_backend("numpy"):
        a = np.array([[True, False, True], [False, True, True]])
        mask = np.array([True, True, False])
        permuted = stx.einsum("ij->ji", a)
        np.testing.assert_array_equal(stx.compute(permuted), a.T, strict=True)
        numeric = a.astype(np.float64)
        transposed = stx.compute(stx.apply(stx.axis_permutation(a.shape, (1, 0)), numeric))
        actual = stx.compute(stx.multiply(transposed, mask[:, None].astype(numeric.dtype)))
        np.testing.assert_array_equal(actual, numeric.T * mask[:, None], strict=True)


@pytest.mark.parametrize("compiler", ["eager", pytest.param("inductor", marks=pytest.mark.slow)])
@pytest.mark.parametrize("network", [False, True], ids=["rule", "network"])
def test_torch_fullgraph_rebinds_operands(network, compiler):
    torch = pytest.importorskip("torch")

    @torch.compile(fullgraph=True, backend=compiler)
    @stx.compute
    def product(a, y):
        y = y + bias
        if network:
            return stx.einsum("i,i->i", a, y)
        return stx.diag(a) @ y

    a = torch.tensor([2.0, -1.0], requires_grad=True)
    y = torch.tensor([3.0, 4.0])
    for step, rhs in enumerate((y, y + 1)):
        bias = torch.tensor([1.0, float(step)], requires_grad=True)
        value = product(a, rhs)
        torch.testing.assert_close(value, a * (rhs + bias))
        da, dbias = torch.autograd.grad(value.sum(), (a, bias))
        torch.testing.assert_close(da, rhs + bias)
        torch.testing.assert_close(dbias, a)


def test_jax_plan_preserves_device_placement():
    source = dedent("""
        import jax
        import numpy as np
        import structax as stx

        devices = jax.devices("cpu")
        assert len(devices) == 2
        for device in devices:
            d = jax.device_put(np.array([2., 4.], np.float32), device)
            y = jax.device_put(np.array([8., 2.], np.float32), device)
            q = stx.inv(stx.diag(d)) @ y
            result = stx.results(q)
            assert result.value.device == result.status.device == device
            np.testing.assert_array_equal(result.unwrap(), [4., 0.5])
    """)
    env = dict(
        os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2"
    )
    subprocess.run([sys.executable, "-c", source], check=True, env=env)


def test_compiled_plan_binds_a_shared_operator_before_jax_tracing():
    def queries(d, y):
        k = stx.diag(d, stx.positive_definite)
        return stx.solve(k, y), stx.logdet(k)

    d, y = jnp.array([2.0, 4.0]), jnp.array([6.0, 8.0])
    compiled = stx.plan(queries(d, y)).compile()
    for q, expected in (
        (queries(d, y), y / d),
        (
            stx.batch(queries, jnp.stack((d, 2 * d)), y, ndims=(1, 0)),
            jnp.stack((y / d, y / (2 * d))),
        ),
    ):
        x, ld = compiled(q, errors="raise")
        np.testing.assert_allclose(x, expected)
        np.testing.assert_allclose(ld, stx.compute(q)[1])


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_materialized_rule_operand_preserves_status_and_derivatives(backend):
    xp = jnp if backend == "jax" else pytest.importorskip("torch")
    a = xp.asarray([[2.0, 0.0], [0.0, 3.0]])

    def loss(x):
        op = stx.assume(stx.einsum("ij->ij", x), stx.hermitian)
        q = stx.eigenpairs(op)
        return stx.compute(q)[0].sum()

    if backend == "torch":
        a.requires_grad_(True)
        (gradient,) = xp.autograd.grad(loss(a), (a,))
        np.testing.assert_allclose(gradient.detach(), np.eye(2))
    else:
        np.testing.assert_allclose(jax.grad(loss)(a), np.eye(2))
        _, tangent = jax.jvp(loss, (a,), (a,))
        np.testing.assert_allclose(tangent, 5.0)
    assert np.isnan(float(loss(xp.asarray([[float("nan"), 0.0], [0.0, 1.0]]))))


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
def test_batch_broadcasts_a_constant_rule_alongside_a_network(backend):
    xp = {"jax": jnp, "numpy": np}.get(backend) or pytest.importorskip("torch")

    def queries(x):
        return stx.einsum("i->", x), stx.trace(stx.identity(2))

    with stx.use_backend(backend):
        arrays = xp.arange(6.0).reshape(2, 3)
        sums, traces = stx.compute(stx.batch(queries, arrays, ndims=(1,)))
    np.testing.assert_array_equal(sums, [3.0, 12.0])
    np.testing.assert_array_equal(traces, [2.0, 2.0])


def test_public_query_roots_are_validated_before_planning():
    a = np.eye(2)
    op = stx.dense(a)
    for q in (op, [op], (op, stx.einsum("ii->", a))):
        with pytest.raises(TypeError, match="Expected a query"):
            stx.compute(q)
    with pytest.raises(TypeError, match="stx.to_dense"):
        np.asarray(op)
    with pytest.raises(TypeError, match="stx.dense"):
        stx.factor(a)
