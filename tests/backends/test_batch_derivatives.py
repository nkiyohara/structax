"""Mapped derivatives retain the scalar plan's implicit rules and broadcast pullbacks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close
from support.batches import FAMILIES, batch_problem

import structax as stx


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("backend", ("jax", "torch"))
def test_joint_derivatives(backend, family):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        torch.set_num_threads(1)
    with jax.enable_x64(), stx.use_backend(backend):
        inputs, _, queries, _ = batch_problem(family, shape=(2,))
        if backend == "jax":
            arrays = tuple(map(jnp.asarray, inputs))
        else:
            arrays = tuple(torch.tensor(a, requires_grad=True) for a in inputs)

        def actual(*args):
            x, ld, diagonal = stx.compute(stx.batch(queries, *args))
            return (x**2).sum() + ld.sum() + diagonal.sum()

        def loop(*args):
            total = 0
            for i in range(2):
                x, ld, diagonal = stx.compute(queries(*(a[i] for a in args)))
                total = total + (x**2).sum() + ld + diagonal.sum()
            return total

        directions = tuple(a * 0 + 0.1 for a in arrays)
        if backend == "jax":
            positions = tuple(range(len(arrays)))
            actual_grad = jax.jit(jax.grad(actual, positions))(*arrays)
            expected_grad = jax.grad(loop, positions)(*arrays)
            tangent = jax.jit(lambda *a: jax.jvp(actual, a, directions)[1])(*arrays)
            reference_tangent = jax.jvp(loop, arrays, directions)[1]
        else:
            actual_grad = torch.autograd.grad(actual(*arrays), arrays)
            expected_grad = torch.autograd.grad(loop(*arrays), arrays)
            with (
                pytest.warns(RuntimeWarning, match="leading-batch forward mode"),
                torch.autograd.forward_ad.dual_level(),
            ):
                duals = tuple(
                    torch.autograd.forward_ad.make_dual(a, d)
                    for a, d in zip(arrays, directions, strict=True)
                )
                tangent = torch.autograd.forward_ad.unpack_dual(actual(*duals)).tangent
            reference_tangent = sum((g * d).sum() for g, d in zip(expected_grad, directions))
        for actual_value, expected in zip(actual_grad, expected_grad, strict=True):
            assert_close(actual_value, expected, rtol=2e-10, atol=2e-11)
        assert_close(tangent, reference_tangent, rtol=2e-10, atol=2e-11)
        epsilon = 1e-5
        finite = (
            actual(*(a + epsilon * d for a, d in zip(arrays, directions)))
            - actual(*(a - epsilon * d for a, d in zip(arrays, directions)))
        ) / (2 * epsilon)
        assert_close(tangent, finite, rtol=2e-7, atol=1e-8)


@pytest.mark.parametrize("backend", ("jax", "torch"))
def test_shared_parameter_gradient(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
    with jax.enable_x64(), stx.use_backend(backend):
        d, b = np.arange(2.0, 6), np.arange(24.0).reshape(2, 3, 4) / 10
        if backend == "jax":
            d, b = jnp.asarray(d), jnp.asarray(b)
        else:
            d, b = torch.tensor(d, requires_grad=True), torch.tensor(b)

        def objective(d):
            query = stx.batch(lambda d, b: stx.solve(stx.diag(d), b), d, b, ndims=(0, 2))
            return stx.compute(query).sum()

        gradient = (
            jax.grad(objective)(d) if backend == "jax" else torch.autograd.grad(objective(d), d)[0]
        )
        assert_close(gradient, -(b / d**2).sum(axis=(0, 1)), rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("backend", ("jax", "torch"))
def test_empty_derivatives(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
    with jax.enable_x64(), stx.use_backend(backend):

        def objective(d, b):
            return stx.compute(
                stx.batch(lambda d, b: stx.solve(stx.diag(d), b), d, b, ndims=(0, 1))
            ).sum()

        d, b = np.ones(4), np.empty((0, 4))
        if backend == "jax":
            d, b = jnp.asarray(d), jnp.asarray(b)
            gradient = jax.grad(objective)(d, b)
            _, tangent = jax.jit(lambda d: jax.jvp(lambda d: objective(d, b), (d,), (d,)))(d)
        else:
            d, b = torch.tensor(d, requires_grad=True), torch.tensor(b)
            gradient = torch.autograd.grad(objective(d, b), d)[0]
            _, tangent = torch.func.jvp(lambda d: objective(d, b), (d,), (d,))
        assert_close(gradient, np.zeros(4), rtol=2e-10, atol=2e-11)
        assert_close(tangent, 0.0, rtol=2e-10, atol=2e-11)


@pytest.mark.torch
def test_torch_functional_forward():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        d = torch.tensor([[2.0, 3], [4, 5]], dtype=torch.float64)

        def objective(d):
            return stx.compute(stx.batch(lambda d: stx.logdet(stx.diag(d)), d)).sum()

        with pytest.warns(RuntimeWarning, match="leading-batch forward mode"):
            _, tangent = torch.func.jvp(objective, (d,), (torch.ones_like(d),))
        assert_close(tangent, (1 / d).sum(), rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("backend", ("jax", "torch"))
def test_failed_neighbor_gradient(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
    with jax.enable_x64(), stx.use_backend(backend):
        d = np.array([[2.0, 3], [-1, 2], [4, 5]])
        d = jnp.asarray(d) if backend == "jax" else torch.tensor(d, requires_grad=True)

        def objective(d):
            result = stx.compute(
                stx.batch(lambda d: stx.logdet(stx.diag(d, stx.positive_definite)), d)
            )
            return result[0]

        gradient = (
            jax.grad(objective)(d) if backend == "jax" else torch.autograd.grad(objective(d), d)[0]
        )
        assert_close(gradient, [[0.5, 1 / 3], [0, 0], [0, 0]], rtol=2e-10, atol=2e-11)
