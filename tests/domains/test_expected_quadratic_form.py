"""Gaussian expected quadratic forms share one plan and preserve result metadata."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.distributions import Gaussian


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("form", ["covariance", "precision", "canonical"])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("affine", [False, True])
def test_expected_quad_dense_reference(backend, form, complex_, affine):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = torch.as_tensor
    else:
        array = (np if backend == "numpy" else jnp).asarray
    rng = np.random.default_rng(4)

    def draw(shape):
        value = rng.normal(size=shape)
        return value + 1j * rng.normal(size=shape) if complex_ else value

    raw, mean = draw((5, 5)), draw((5, 2))
    covariance = raw @ raw.conj().T + np.eye(5)
    precision = np.linalg.inv(covariance)
    linear = draw((3, 5)) if affine else np.eye(5)
    offset = draw((linear.shape[0],)) if affine else np.zeros(5)
    raw = draw((linear.shape[0], linear.shape[0]))
    quadratic = raw @ raw.conj().T
    with stx.use_backend(backend):
        if form == "covariance":
            law = Gaussian.from_covariance(stx.dense(array(covariance)), mean=array(mean))
        else:
            law = Gaussian.from_precision(
                stx.dense(array(precision)),
                **{
                    "linear" if form == "canonical" else "mean": array(
                        precision @ mean if form == "canonical" else mean
                    )
                },
            )
        with stx.api.record_plans() as report:
            answer = law.expected_quadratic_form.results(
                stx.dense(array(quadratic)),
                linear=stx.dense(array(linear)) if affine else None,
                offset=array(offset) if affine else None,
            )
    actual = answer.value.detach().numpy() if backend == "torch" else np.asarray(answer.value)
    centered = linear @ mean - offset[:, None]
    expected = np.sum(centered.conj() * (quadratic @ centered), axis=0) + np.trace(
        quadratic @ linear @ covariance @ linear.conj().T
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-12)
    assert len(report.calls) == 1
    factorizations = [
        ins.op for ins in report.calls[0].plan._program.body if ins.op in ("cholesky", "lu", "eigh")
    ]
    assert len(factorizations) == (0 if form == "covariance" else 1)
    if form == "canonical":
        assert np.isfinite(np.asarray(answer.diagnostics.backward_error)).all()


def test_expected_quad_propagates_parameter_status_and_diagnostics():
    parameter = stx.Result(
        np.ones(3),
        np.int32(stx.Status.VIOLATED),
        stx.Diagnostics(0.25, 0.5, 0.75, origin="upstream"),
    )
    law = Gaussian.from_precision(stx.diag(np.ones(3), stx.positive_definite), linear=parameter)
    answer = law.expected_quadratic_form.results(stx.identity(3))
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value)
    assert answer.diagnostics.backward_error == 0.25
    assert "upstream" in answer.diagnostics.origin


def test_expected_quad_invalid_covariance_and_shapes():
    law = Gaussian.from_precision(stx.diag(jnp.array([1.0, -1.0])), linear=jnp.ones(2))
    answer = jax.jit(lambda law: law.expected_quadratic_form.results(stx.identity(2)))(law)
    assert answer.status == stx.Status.VIOLATED
    with pytest.raises(ValueError, match="shapes"):
        law.expected_quadratic_form(stx.identity(3))
    with pytest.raises(TypeError, match="operator"):
        law.expected_quadratic_form(jnp.eye(2))


@pytest.mark.parametrize("form", ["covariance", "precision", "canonical"])
def test_expected_quad_jax_grad_jvp(form):
    mean = jnp.arange(1.0, 5)
    linear = jnp.reshape(jnp.arange(12.0), (3, 4)) / 7
    offset = jnp.arange(3.0)

    def function(t, structured):
        covariance = jnp.diag(jnp.arange(1.0, 5) + t)
        q = jnp.diag(jnp.arange(1.0, 4) * t)
        if not structured:
            v = linear @ mean - offset
            return v @ q @ v + jnp.trace(q @ linear @ covariance @ linear.T)
        if form == "covariance":
            law = Gaussian.from_covariance(stx.diag(jnp.diag(covariance)), mean=mean)
        else:
            precision = stx.diag(1 / jnp.diag(covariance))
            law = Gaussian.from_precision(
                precision,
                **{
                    "linear" if form == "canonical" else "mean": mean / jnp.diag(covariance)
                    if form == "canonical"
                    else mean
                },
            )
        return law.expected_quadratic_form(
            stx.diag(jnp.diag(q)), linear=stx.dense(linear), offset=offset
        )

    def actual(t):
        return function(t, True)

    def expected(t):
        return function(t, False)

    with stx.use_backend("jax"):
        np.testing.assert_allclose(jax.jit(actual)(0.7), expected(0.7), rtol=2e-12)
        np.testing.assert_allclose(
            jax.jit(jax.grad(actual))(0.7), jax.grad(expected)(0.7), rtol=2e-12
        )
        np.testing.assert_allclose(
            jax.jvp(actual, (0.7,), (0.2,)), jax.jvp(expected, (0.7,), (0.2,)), rtol=2e-12
        )


@pytest.mark.torch
def test_expected_quad_torch_autograd():
    torch = pytest.importorskip("torch")
    t = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    d = torch.arange(1.0, 5, dtype=torch.float64) + t
    mean = torch.arange(4.0, dtype=torch.float64)
    with stx.use_backend("torch"):
        law = Gaussian.from_precision(stx.diag(1 / d), linear=mean / d)
        actual = law.expected_quadratic_form(stx.identity(4) * t)
    expected = t * (mean.square().sum() + d.sum())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, t, retain_graph=True)[0], torch.autograd.grad(expected, t)[0]
    )


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_expected_quad_complex_autodiff(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        xp, array = torch, torch.as_tensor
    else:
        xp, array = jnp, jnp.asarray
    mean = array(np.array([1 + 2j, 0.5 - 0.3j]))
    linear = array(np.array([[0.2j, 1.2], [0.7, 0.1j]]))
    offset = array(np.array([0.5 - 0.1j, 0.2j]))
    base = array(np.array([1.0, 2.0]))

    def actual(t):
        law = Gaussian.from_precision(stx.diag(1 / (base + t)), linear=mean / (base + t))
        return xp.real(
            law.expected_quadratic_form(
                stx.identity(2) * t, linear=stx.dense(linear), offset=offset
            )
        )

    def expected(t):
        centered = linear @ mean - offset
        return t * (
            xp.real(xp.sum(xp.conj(centered) * centered))
            + xp.sum(abs(linear) ** 2 * (base + t)[None, :])
        )

    with stx.use_backend(backend):
        if backend == "torch":
            t = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
            a, e = actual(t), expected(t)
            torch.testing.assert_close(a, e)
            torch.testing.assert_close(
                torch.autograd.grad(a, t, retain_graph=True)[0], torch.autograd.grad(e, t)[0]
            )
        else:
            np.testing.assert_allclose(
                jax.jit(jax.grad(actual))(0.8), jax.grad(expected)(0.8), rtol=2e-12
            )
            np.testing.assert_allclose(
                jax.jvp(actual, (0.8,), (0.3,)), jax.jvp(expected, (0.8,), (0.3,)), rtol=2e-12
            )


@pytest.mark.parametrize("method", [stx.methods.HutchPP(12), stx.methods.XTrace(8)])
def test_expected_quad_matrix_free_trace(method):
    with stx.use_backend("numpy"):
        op = stx.linear(lambda x: 2 * x, (4, 4), np.float64, adjoint=lambda x: 2 * x)
        law = Gaussian.from_covariance(op, limits=stx.Limits(max_dense_entries=0))
        with pytest.raises(ValueError, match="explicit caller key"):
            law.expected_quadratic_form(stx.identity(4), method=method)
        answer = law.expected_quadratic_form.results(stx.identity(4), key=37, method=method)
        assert np.isfinite(answer.diagnostics.standard_error)
        reference = stx.results(
            stx.trace(law.covariance, key=np.int64(37), method=method),
            limits=law.limits,
        )
        np.testing.assert_allclose(answer.unwrap(), reference.unwrap())
        np.testing.assert_allclose(
            answer.diagnostics.standard_error, reference.diagnostics.standard_error
        )
