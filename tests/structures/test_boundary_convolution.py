"""Boundary stencils, spectra, resource limits and derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.boundary import convolution_matrix

import structax as stx
from structax.backends import use_backend


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        cast = torch.as_tensor
    else:
        cast = np.asarray if request.param == "numpy" else jnp.asarray
    with jax.enable_x64(), use_backend(request.param):
        yield request.param, cast


def array(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
@pytest.mark.parametrize("shape", [(1,), (6,), (3, 4), (2, 3, 2)])
@pytest.mark.parametrize("complex_values", [False, True])
def test_exact_queries(backend, boundary, shape, complex_values):
    _, cast = backend
    kernel = np.ones((3,) * len(shape)) * 0.01
    kernel[(1,) * len(shape)] = 3.0
    if complex_values:
        kernel = kernel * (1 + 0.2j)
    dense = convolution_matrix(kernel, shape, boundary)
    a = stx.convolve(cast(kernel), shape, boundary=boundary)
    rhs = np.arange(dense.shape[0] * 2).reshape(-1, 2) / dense.shape[0]
    if complex_values:
        rhs = rhs * (1 - 0.4j)
    inverse = np.linalg.inv(dense)
    queries = (
        stx.apply(a, cast(rhs)),
        stx.apply(a.H, cast(rhs)),
        stx.solve(a, cast(rhs)),
        stx.diagonal(stx.inv(a)),
    )
    answers = stx.compute(queries, limits=stx.Limits(form=0), return_result=True)
    expected = (dense @ rhs, dense.conj().T @ rhs, inverse @ rhs, np.diag(inverse))
    for result, wanted in zip(answers, expected, strict=True):
        assert result.ok, result
        np.testing.assert_allclose(array(result.value), wanted, rtol=3e-12, atol=3e-12)
    text = stx.plan(queries[-1], limits=stx.Limits(form=0)).explain()
    assert "diagonal_boundary_sandwich" in text
    assert "diagonal_by_columns" not in text
    if not complex_values:
        a = stx.assume(a, stx.positive_definite)
        result = stx.compute(stx.logdet(a), limits=stx.Limits(form=0), return_result=True)
        assert result.ok
        np.testing.assert_allclose(array(result.value), np.linalg.slogdet(dense)[1], atol=3e-12)


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
def test_wide_kernel_aliases(backend, boundary):
    _, cast = backend
    taps = np.array([0.1, 0.2, 0.3, 0.4, 4, 0.4, 0.3, 0.2, 0.1])
    shape = (2,)
    a = stx.convolve(cast(taps), shape, boundary=boundary)
    result = stx.compute(stx.apply(a, cast(np.eye(2))), return_result=True)
    assert result.ok
    np.testing.assert_allclose(
        array(result.value), convolution_matrix(taps, shape, boundary), atol=2e-12
    )


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
def test_runtime_symmetry_validation(backend, boundary):
    _, cast = backend
    valid = stx.convolve(cast(np.array([1.0, 4.0, 1.0])), (5,), boundary=boundary)
    query = stx.solve(valid, cast(np.ones(5)))
    plan = stx.plan(query)
    invalid = stx.convolve(cast(np.array([1.0, 4.0, 2.0])), (5,), boundary=boundary)
    answer = plan(stx.solve(invalid, cast(np.ones(5))), return_result=True)
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(array(answer.value)).all()
    # Central symmetry alone is insufficient in several dimensions.
    taps = np.array([[1.0, 0.0, 2.0], [0.0, 5.0, 0.0], [2.0, 0.0, 1.0]])
    answer = stx.compute(
        stx.apply(stx.convolve(cast(taps), (2, 2), boundary=boundary), cast(np.ones(4))),
        return_result=True,
    )
    assert answer.status == stx.Status.VIOLATED


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
@pytest.mark.parametrize("complex_dtype", [False, True])
def test_sample_covariance(backend, boundary, complex_dtype):
    name, cast = backend
    taps = np.array([0.2, 2.0, 0.2], dtype=complex if complex_dtype else float)
    a = stx.convolve(cast(taps), (4,), stx.positive_definite, boundary=boundary)
    key = jax.random.key(31) if name == "jax" else cast(np.array(31, dtype=np.int64))
    samples = stx.compute(
        stx.sample(a, key=key, count=12000), limits=stx.Limits(form=0), return_result=True
    )
    assert samples.ok
    x = array(samples.value)
    np.testing.assert_allclose(
        x @ x.conj().T / x.shape[1], convolution_matrix(taps, (4,), boundary), atol=0.08
    )


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
def test_jax_derivatives(boundary):
    with jax.enable_x64(), use_backend("jax"):

        def objective(x):
            a = stx.convolve(
                jnp.stack((x, x * 0 + 4, x)), (5,), stx.positive_definite, boundary=boundary
            )
            answer = stx.compute(stx.solve(a, jnp.arange(5.0, dtype=jnp.float64)))
            return jnp.sum(answer)

        value, tangent = jax.jvp(objective, (jnp.array(0.2),), (jnp.array(1.0),))
        gradient = jax.grad(objective)(jnp.array(0.2))
        np.testing.assert_allclose(tangent, gradient, atol=2e-11)
        h = 1e-5

        def reference(x):
            return np.linalg.solve(
                convolution_matrix(np.array([x, 4.0, x]), (5,), boundary), np.arange(5.0)
            ).sum()

        np.testing.assert_allclose(
            tangent, (reference(0.2 + h) - reference(0.2 - h)) / (2 * h), atol=2e-9
        )
        assert np.isfinite(value)
        np.testing.assert_allclose(jax.jit(objective)(jnp.array(0.2)), value)


def test_torch_derivative():
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        x = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
        a = stx.convolve(
            torch.stack((x, x * 0 + 4, x)), (5,), stx.positive_definite, boundary="reflect"
        )
        value = stx.compute(stx.logdet(a))
        (gradient,) = torch.autograd.grad(value, (x,))
        dense = convolution_matrix(np.array([0.2, 4.0, 0.2]), (5,), "reflect")
        variation = convolution_matrix(np.array([1.0, 0.0, 1.0]), (5,), "reflect")
        np.testing.assert_allclose(
            gradient, np.trace(np.linalg.solve(dense, variation)), atol=2e-11
        )


def test_invalid_kernel_shape():
    with pytest.raises(ValueError, match="odd"):
        stx.convolve(np.ones(2), (4,), boundary="reflect")


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
def test_inverse_diagonal_fft_cost(boundary):
    with use_backend("numpy"):
        totals = []
        for n in (128, 256):
            a = stx.convolve(np.array([0.2, 2.0, 0.2]), (n,), boundary=boundary)
            query = stx.diagonal(stx.inv(a))
            plan = stx.plan(query, limits=stx.Limits(form=0, column_loops=0))
            cost = plan.cost()
            totals.append(
                float(
                    cost.factor.flops
                    + sum(w.flops for w in cost.queries.values())
                    + cost.checks.flops
                )
            )
            assert "diagonal_boundary_sandwich" in plan.explain()
        assert 2 < totals[1] / totals[0] < 2.5


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
def test_complex_jax_derivative(boundary):
    with jax.enable_x64(), use_backend("jax"):
        b = jnp.arange(4.0) + 0.2j

        def objective(x):
            a = stx.convolve(jnp.stack((x, x * 0 + 3, x)), (4,), boundary=boundary)
            return stx.compute(stx.solve(a, b))

        z, dz = jnp.array(0.2 + 0.1j), jnp.array(0.3 - 0.2j)
        value, tangent = jax.jvp(objective, (z,), (dz,))
        dense = convolution_matrix(np.array([z, 3.0, z]), (4,), boundary)
        varied = convolution_matrix(np.array([dz, 0.0, dz]), (4,), boundary)
        np.testing.assert_allclose(tangent, -np.linalg.solve(dense, varied @ value), atol=2e-12)


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
def test_singularity_and_nonfinite_taps(backend, boundary):
    _, cast = backend
    for taps in (np.zeros(3), np.array([0.2, np.nan, 0.2])):
        a = stx.convolve(cast(taps), (4,), boundary=boundary)
        answer = stx.compute(stx.solve(a, cast(np.ones(4))), check=False, return_result=True)
        assert answer.status == stx.Status.UNRESOLVED
        assert np.isnan(array(answer.value)).all()


def test_complex_torch_derivative():
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        z = torch.tensor(0.2 + 0.1j, dtype=torch.complex128, requires_grad=True)
        rhs = torch.arange(4.0, dtype=torch.float64).to(torch.complex128) + 0.2j
        taps = torch.stack((z, z * 0 + 3, z))
        a = stx.convolve(taps, (4,), boundary="dirichlet")
        result = stx.compute(stx.solve(a, rhs))
        (gradient,) = torch.autograd.grad(result.real.sum(), (z,))
        matrix = convolution_matrix(np.array([0.2 + 0.1j, 3.0, 0.2 + 0.1j]), (4,), "dirichlet")
        variation = convolution_matrix(np.array([1.0, 0.0, 1.0]), (4,), "dirichlet")
        derivative = -np.linalg.solve(matrix, variation @ array(result)).sum()
        np.testing.assert_allclose(array(gradient), np.conj(derivative), atol=2e-12)


@pytest.mark.parametrize("boundary", ["reflect", "dirichlet"])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_single_precision_boundary(backend, dtype, boundary):
    _, cast = backend
    taps = np.array([0.2, 2.0, 0.2], dtype=dtype)
    if dtype == np.complex64:
        taps *= 1 + 0.2j
    a = stx.convolve(cast(taps), (8,), boundary=boundary)
    result = stx.compute(
        stx.diagonal(stx.inv(a)), limits=stx.Limits(form=0, column_loops=0), return_result=True
    )
    assert result.ok, result
    assert array(result.value).dtype == np.dtype(dtype)
    expected = np.diag(np.linalg.inv(convolution_matrix(taps, (8,), boundary)))
    np.testing.assert_allclose(array(result.value), expected, rtol=2e-5, atol=1e-6)
