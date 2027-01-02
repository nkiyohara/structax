"""Prefix scheduling, paired solves and sensitivity of the parallel filter."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import linalg
from support.arrays import to_host_array

import structax as stx
from structax import kernels
from structax.state_space import LinearGaussianStateSpace
from structax.state_space import parallel as impl

LENGTHS = (0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65)


def test_block_schedule(backend):
    # Integer affine composition is associative but not commutative.
    def combine(left, right):
        a, b = left
        c, d = right
        return a * c, b * c + d

    for length in (*LENGTHS, 137, 1025):
        x = np.arange(length)
        a = np.where(x % 3, 1, -1)
        inputs = backend.array((a, x))
        got = impl._blocked_scan(combine, inputs)
        signs = np.cumprod(a)
        np.testing.assert_array_equal(to_host_array(got[0]), signs)
        np.testing.assert_array_equal(to_host_array(got[1]), signs * np.cumsum(signs * x))


def test_prefix_pullback_scatters_both_operands_into_one_buffer():
    def loss(x):
        (prefixes,) = impl._blocked_scan(lambda a, b: (a[0] + b[0],), (x,))
        return prefixes.sum()

    # An incomplete row repeats pairs for padding. Only real prefixes count.
    x = jnp.arange(31.0)
    grad = jax.grad(loss)
    np.testing.assert_array_equal(jax.jit(grad)(x), np.arange(31, 0, -1))
    graph = jax.make_jaxpr(grad)(x).jaxpr
    (reverse,) = (
        e.params["jaxpr"].jaxpr
        for e in graph.eqns
        if e.primitive.name == "scan" and e.params["reverse"]
    )
    (scatter,) = (e for e in reverse.eqns if e.primitive.name == "scatter-add")
    assert scatter.outvars[0].aval.shape == reverse.outvars[0].aval.shape


def problem(array):
    return LinearGaussianStateSpace(
        array([[0.75, 0.2], [-0.1, 0.6]]),
        array([[0.3, 0.03], [0.03, 0.5]]),
        array([[1.0, -0.2]]),
        array([[0.4]]),
        limits=stx.Limits(max_dense_entries=0),
    )


def test_filter_prefixes(backend):
    model = problem(lambda x: backend.array(np.array(x)))
    for n in LENGTHS:
        y = backend.array(np.sin(np.arange(n))[:, None])
        result = model.filter.results(y, parallel=True, return_predictions=True)
        assert result.ok
        assert result.value.means.shape == (n, 2)
        assert result.value.covariances.shape == (n, 2, 2)
        if n == 0:
            assert result.value.log_likelihood == 0
        sequential = model.filter(y, return_predictions=True)
        for a, b in zip(jax.tree.leaves(result.value), jax.tree.leaves(sequential), strict=True):
            np.testing.assert_allclose(to_host_array(a), to_host_array(b), atol=1e-13, rtol=1e-13)


@pytest.fixture
def lu_inputs(monkeypatch):
    matrices = []
    original = linalg.get_lapack_funcs

    def record(name, arrays, *args, **kwargs):
        if name == "getrf":
            matrices.append(arrays[0])
        return original(name, arrays, *args, **kwargs)

    monkeypatch.setattr(linalg, "get_lapack_funcs", record)
    return matrices


@pytest.mark.parametrize("corrupt", [False, True])
def test_both_residuals_survive_lu_sharing(monkeypatch, lu_inputs, corrupt):
    original = linalg.solve_triangular
    substitutions = []

    def inspect(a, b, **options):
        value = original(a, b, **options)
        if options["unit_diagonal"] and options["trans"] == "C":
            # In the first prefix A_i = 0. Its solution must be zero, but
            # even a nonzero answer cannot affect the two reported means.
            np.testing.assert_array_equal(value, 0)
            substitutions.append(value)
            if corrupt:
                return value + 1
        return value

    monkeypatch.setattr(linalg, "solve_triangular", inspect)
    with stx.use_backend("numpy"):
        result = problem(np.array).filter.results(np.ones((2, 1)), parallel=True)
    assert len(lu_inputs) == len(substitutions) == 1
    assert result.status == (stx.Status.UNRESOLVED if corrupt else stx.Status.OK)


def test_general_pair_uses_both_matrices(lu_inputs):
    # Within the Hermiticity tolerance the covariance and information
    # messages are projected before the pair shares a single factor.
    with stx.use_backend("numpy"):
        skew = np.array([[1.0, 1e-14], [0.0, 1.0]])
        model = LinearGaussianStateSpace(
            np.eye(2), np.eye(2), np.eye(2), np.eye(2), initial_covariance=skew
        )
        assert model.filter.results(np.ones((2, 2)), parallel=True).ok
    assert len(lu_inputs) == 1
    assert np.any(skew != skew.T)
    np.testing.assert_array_equal(lu_inputs[0], lu_inputs[0].swapaxes(-2, -1))


@pytest.mark.parametrize("skew", [1e-14, 1e-12])
def test_projection_preserves_covariance_validation(backend, skew):
    unit = backend.array(np.eye(2))
    prior = backend.array(np.array([[1.0, skew], [0.0, 1.0]]))
    model = LinearGaussianStateSpace(unit, unit, unit, unit, initial_covariance=prior)
    y = backend.array(np.ones((3, 2)))
    sequential = model.filter.results(y)
    parallel = model.filter.results(y, parallel=True)
    assert parallel.status == sequential.status
    if skew == 1e-12:
        assert parallel.status == stx.Status.VIOLATED
        for x in jax.tree.leaves(parallel.value):
            assert np.isnan(to_host_array(x)).all()
    else:
        assert parallel.ok
        for a, b in zip(
            jax.tree.leaves(parallel.value), jax.tree.leaves(sequential.value), strict=True
        ):
            np.testing.assert_allclose(to_host_array(a), to_host_array(b), rtol=0, atol=1e-14)


def test_jax_mapped_likelihood_derivatives():
    model = problem(jnp.asarray)
    ys = jnp.sin(jnp.arange(34.0)).reshape(2, 17, 1)

    def evaluate(parallel):
        def loss(y):
            return model.log_likelihood(y, parallel=parallel)

        def derivatives(y):
            return jax.value_and_grad(loss)(y), jax.jvp(loss, (y,), (jnp.cos(y),))[1]

        return jax.jit(jax.vmap(derivatives))(ys)

    for a, b in zip(jax.tree.leaves(evaluate(True)), jax.tree.leaves(evaluate(False)), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)


@pytest.mark.torch
def test_torch_mapped_likelihood_derivatives():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        model = problem(lambda a: torch.tensor(a, dtype=torch.float64))
        ys = torch.arange(34, dtype=torch.float64).sin().reshape(2, 17, 1)

        def evaluate(parallel):
            def loss(y):
                return model.log_likelihood(y, parallel=parallel)

            values = torch.vmap(loss)(ys)
            gradient = torch.func.grad(loss)(ys[0])
            _, tangent = torch.func.jvp(loss, (ys[0],), (ys[0].cos(),))
            return values, gradient, tangent

        for a, b in zip(evaluate(True), evaluate(False), strict=True):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_balanced_tree_rounding():
    # Changing which pairs meet can alter the residual of an internal solve.
    # Floating addition exposes even mathematically equivalent regroupings.
    rng = np.random.default_rng(59)
    with stx.use_backend("numpy"):
        for length in (*LENGTHS, 513, 16384):
            values = rng.normal(size=length)
            expected = kernels.associative_scan(np.add, values)
            (actual,) = impl._blocked_scan(lambda a, b: (a[0] + b[0],), (values,))
            np.testing.assert_array_equal(actual, expected)
