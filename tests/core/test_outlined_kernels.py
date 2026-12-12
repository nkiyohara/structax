"""Shared call bodies, control flow and equation-based differentiation."""

from math import ceil, log2

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from structax import kernels as k
from structax.backends import by_name, use_backend
from structax.ir import Builder, Value, run


@k.subprogram(algorithm_id="balanced_sum")
def balanced_sum(x, *, scale=1):
    size = int(x.shape[0])
    if size == 1:
        return x[0] * scale
    split = size // 2
    return balanced_sum(x[:split], scale=scale) + balanced_sum(x[split:], scale=scale)


@pytest.mark.parametrize("size", [8, 15, 24, 33, 64, 127, 256])
def test_recursive_ir_and_stablehlo_share_bodies(size):
    backend = by_name("jax")
    x = jnp.arange(size, dtype=jnp.float32)
    slot = Value(x.shape, x.dtype)
    with Builder((slot,)) as builder:
        y = balanced_sum(slot, scale=2)
        program = builder.finish(y)
    count = len(builder.outlines)
    assert ceil(log2(size)) < count <= 2 * ceil(log2(size)) + 1

    def compiled(value):
        return run(program, (value,), backend)[0].value

    for function in (compiled, lambda x: balanced_sum(x, scale=2)):
        lowered = jax.jit(function).lower(x)
        definitions = lowered.as_text().count("func.func private")
        assert count <= definitions <= 2 * count + 1
        np.testing.assert_allclose(lowered.compile()(x), 2 * x.sum())
    # One scale per leaf and an addition plus a status maximum per join.
    assert int(program.work.flops) == size + 2 * (size - 1)


def test_options_and_dtype_separate_call_targets():
    slots = tuple(Value((2,), np.dtype(t)) for t in ("float32", "float64"))
    with Builder(slots) as builder:
        for x in slots:
            for scale in (2, 3, 2):
                balanced_sum(x, scale=scale)
    assert len(builder.outlines) == 8


@pytest.mark.parametrize("name", ["numpy", "jax", "torch"])
def test_native_control_flow(name):
    if name == "torch":
        pytest.importorskip(name)
    with use_backend(name) as backend:
        x = backend.asarray(np.arange(1.0, 6.0))
        zero = x[0] * 0
        total = k.fori_loop(0, 5, lambda i, acc: acc + x[i], zero)
        assert float(total) == 15
        assert float(k.while_loop(lambda v: v < 4, lambda v: v + 1, zero)) == 4
        assert float(k.branch(total > 0, lambda: total, lambda: zero)) == 15
        _, prefixes = k.scan(lambda c, v: (c + v, c + v), zero, x)
        np.testing.assert_allclose(prefixes, [1, 3, 6, 10, 15])
        np.testing.assert_allclose(k.associative_scan(lambda a, b: a + b, x), prefixes)
        assert float(k.set_at(x, 0, zero)[0]) == 0 and float(x[0]) == 1
        solution = k.linear_solve(lambda a: 2 * a, x, lambda f, b: b / 2, symmetric=True)
        np.testing.assert_allclose(solution, x / 2)


def test_custom_linear_solve_differentiates_the_equation():
    def solve(a, rhs):
        return k.linear_solve(
            lambda x: a * x, rhs, lambda f, b: jax.lax.stop_gradient(b / a), symmetric=True
        )

    gradients = jax.jit(jax.grad(solve, argnums=(0, 1)))(jnp.array(2.0), jnp.array(6.0))
    np.testing.assert_allclose(gradients, [-1.5, 0.5])


def test_torch_linear_solve_differentiates_the_equation():
    torch = pytest.importorskip("torch")
    a = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(6.0, requires_grad=True)
    x = k.linear_solve(lambda x: a * x, b, lambda f, rhs: (rhs / a).detach(), symmetric=True)
    np.testing.assert_allclose(torch.autograd.grad(x, (a, b)), [-1.5, 0.5])
