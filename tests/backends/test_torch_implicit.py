"""Native mapping and full-graph implicit iterations with mixed lane outcomes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from structax import Status
from structax.implicit import find_root, fixed_point, minimize

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")


def _solve(kind, p, *, batch=False):
    options = {"ndims": 1, "in_axes": 0} if batch else {}
    initial = p * 0 + 1
    if kind == "root":
        return find_root.results(lambda x, a: x * x - a, initial, p, **options)
    if kind == "minimum":
        return minimize.results(lambda x, a: (a * (x - a) ** 2).sum(), initial, p, **options)
    return fixed_point.results(
        lambda x, a: x + (a - x) * (a > 0) + (a < 0),
        initial,
        p,
        history_size=0,
        max_iterations=4,
        **options,
    )


@pytest.mark.parametrize("kind", ["root", "minimum", "fixed"])
def test_mapped_implicit_derivatives(kind):
    p = torch.tensor([1.0, 4.0, -1.0, 9.0], dtype=torch.float64)

    def solve(a):
        return _solve(kind, a)

    def values(a):
        return solve(a).value

    mapped = torch.func.vmap(values)
    answer = torch.func.vmap(solve)(p)
    eager = [solve(a) for a in p]
    torch.testing.assert_close(answer.status, torch.stack([r.status for r in eager]))
    torch.testing.assert_close(
        answer.diagnostics.iterations, torch.stack([r.diagnostics.iterations for r in eager])
    )
    assert answer.status[2] != Status.OK
    assert torch.isnan(answer.value[2])
    with jax.enable_x64():
        a = jnp.asarray(p.numpy())
        reference = jax.jit(jax.vmap(values))(a)
        derivative = jax.jit(jax.vmap(jax.grad(values)))(a)
    np.testing.assert_allclose(answer.value, reference, atol=1e-10)
    seed = torch.arange(1, 5, dtype=p.dtype)
    value, pullback = torch.func.vjp(mapped, p)
    torch.testing.assert_close(value, answer.value, equal_nan=True)
    _, change = torch.func.jvp(mapped, (p,), (seed,))
    for actual in (torch.func.vmap(torch.func.grad(values))(p) * seed, change, pullback(seed)[0]):
        assert torch.isnan(actual[2])
        np.testing.assert_allclose(actual, np.asarray(derivative) * seed.numpy(), atol=1e-10)


@pytest.mark.parametrize("kind", ["root", "minimum", "fixed"])
def test_fullgraph_implicit_batch(kind):
    def solve(p):
        result = _solve(kind, p, batch=True)
        return result.value, result.status, result.diagnostics.iterations

    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    run = torch.compile(solve, fullgraph=True, backend=capture, isolate_recompiles=True)
    aot = torch.compile(solve, fullgraph=True, backend="aot_eager", isolate_recompiles=True)
    p = torch.tensor([1.0, 4.0, -1.0, 9.0], dtype=torch.float64, requires_grad=True)
    for arg in (p, p.flip(0)):
        expected = torch.func.vmap(lambda x: _solve(kind, x))(arg)
        value, status, count = run(arg)
        torch.testing.assert_close(value, expected.value, equal_nan=True)
        torch.testing.assert_close(status, expected.status)
        torch.testing.assert_close(count, expected.diagnostics.iterations)
    assert len(graphs) == 1
    assert any(node.target is torch.ops.higher_order.while_loop for node in graphs[0].graph.nodes)
    value, status, count = aot(p)
    assert status[0] == Status.OK and count[0] == 0
    assert torch.isnan(value[2])
    (grad,) = torch.autograd.grad(value.sum(), p)
    expected_grad = (
        0.5 / p.sqrt() if kind == "root" else torch.where(p > 0, torch.ones_like(p), float("nan"))
    )
    torch.testing.assert_close(grad, expected_grad, equal_nan=True)


def test_compiled_derivative_failure_keeps_primal():
    def solve(p, unused):
        return find_root(lambda x, a, b: x * x - a, torch.zeros_like(p), p, unused)

    p = torch.tensor(0.0, requires_grad=True)
    unused = torch.tensor(2.0, requires_grad=True)
    y = torch.compile(solve, backend="aot_eager", fullgraph=True)(p, unused)
    assert y == 0
    assert all(g.isnan() for g in torch.autograd.grad(y, (p, unused)))


def test_refuse_compiled_outer_vmap():
    fn = torch.func.vmap(lambda x: fixed_point(lambda y, a: y / 2 + a, x, x))
    with pytest.raises(RuntimeError, match="Use ndims and in_axes"):
        torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(2))


def test_compiled_anderson_shared_parameter():
    def solve(p, scale):
        return fixed_point(
            lambda x, a, k: k * x + a,
            torch.zeros_like(p),
            p,
            scale,
            ndims=1,
            in_axes=(0, None),
        )

    p = torch.tensor([[1.0, 2.0], [0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    scale = torch.tensor(0.5, dtype=p.dtype, requires_grad=True)
    answer = torch.compile(solve, fullgraph=True, backend="aot_eager")(p, scale)
    torch.testing.assert_close(answer, 2 * p)
    dp, dk = torch.autograd.grad(answer.sum(), (p, scale))
    torch.testing.assert_close(dp, torch.full_like(p, 2))
    torch.testing.assert_close(dk, 4 * p.sum())


def test_cached_factors_across_transforms():
    from structax.backends import CachedFactors, by_name

    for name in ("torch", "jax"):
        backend = by_name(name)

        def capture(x):
            return CachedFactors.capture(backend, (x, x, x + 1))

        if name == "torch":
            state = torch.compile(torch.func.vmap(capture), fullgraph=True, backend="eager")(
                torch.ones(3)
            )
        else:
            state = jax.jit(jax.vmap(capture))(jnp.ones(3))
        assert len(state.arrays) == 2
        first, second, third = state.restore()
        assert first is second
        np.testing.assert_array_equal(third, 2 * np.ones(3))


def test_vmap_runs_one_body_per_step_with_transposed_pullback():
    calls = []
    matrix = torch.tensor([[2.0, 1.0], [0.0, 4.0]], dtype=torch.float64)

    def residual(x, a):
        calls.append(x.shape)
        return matrix @ x - a

    def solve(p):
        return find_root(residual, torch.zeros_like(p), p)

    params = matrix.new_tensor([[1, 4], [2, 8], [3, 12]])
    mapped = torch.func.vmap(solve)
    mapped(params[:1])
    single = calls.copy()
    calls.clear()
    mapped(params)
    assert single and calls == single
    value, pullback = torch.func.vjp(mapped, params)
    torch.testing.assert_close(value, torch.linalg.solve(matrix, params.T).T)
    for seed in (params, params.flip(-1)):
        (bar,) = pullback(seed)
        torch.testing.assert_close(bar, torch.linalg.solve(matrix.T, seed.T).T)
