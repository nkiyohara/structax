"""Per-call activity, key binding and abstract planning."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import api
from structax.calculus import derivatives, tangents
from structax.planner.differential import Held


def solve(d, b):
    return stx.solve(stx.diag(d, stx.positive_definite), b)


def test_shape_planning():
    d, b = (jax.ShapeDtypeStruct((2,), jnp.float64) for _ in range(2))
    q = solve(d, b)
    f = stx.compute(solve)
    assert f.explain(d, b) and stx.explain(q)
    assert f.cost(d, b).compute == stx.cost(q).compute
    for plan in (stx.plan(q), f.plan(d, b)):
        x, y = jnp.array([2.0, 4.0]), jnp.ones(2)
        np.testing.assert_allclose(plan(x, y), y / x)
        np.testing.assert_allclose(jax.jit(plan)(x, y), y / x)
        np.testing.assert_allclose(jax.grad(lambda z: plan(z, y).sum())(x), -y / x**2)
        with pytest.raises(TypeError, match="ShapeDtypeStruct"):
            plan.compile()
    for run in (
        lambda: stx.compute(q),
        lambda: stx.results(q),
        lambda: f(d, b),
        lambda: stx.factor(stx.diag(d, stx.positive_definite)),
        lambda: stx.plan(q, tune=api.Tuning()),
    ):
        with pytest.raises(TypeError, match="ShapeDtypeStruct"):
            run()


def forbidden(*args, **kwargs):
    raise AssertionError("inactive coefficient variation")


def test_rhs_only(monkeypatch):
    d, b = jnp.array([2.0, 4.0]), jnp.ones(2)

    def queries(x, y):
        return solve(x, y), stx.logdet(stx.diag(x, stx.positive_definite))

    plan = stx.plan(queries(d, b))

    def loss(x, y):
        z, t = plan(queries(x, y))
        return z.sum() + t

    lookup = Held.differential

    def only_solve(self, kind, query, root, path=()):
        assert root == 0, "rule lookup for an inactive log determinant"
        return lookup(self, kind, query, root, path)

    with monkeypatch.context() as guard:
        guard.setattr(Held, "differential", only_solve)
        guard.setattr(derivatives, "operator_variation", forbidden)
        guard.setattr(tangents, "operator_variation", forbidden)

        def rhs(y):
            return loss(stx.stop_gradient(d), y)

        np.testing.assert_allclose(jax.jit(jax.grad(rhs))(b), 1 / d)
        np.testing.assert_allclose(jax.jvp(rhs, (b,), (b,))[1], (b / d).sum())
        np.testing.assert_allclose(jax.vmap(jax.grad(rhs))(b[None]), (1 / d)[None])
        _, bars = jax.lax.scan(lambda carry, y: (carry, jax.grad(rhs)(y)), None, b[None])
        np.testing.assert_allclose(bars, (1 / d)[None])
    np.testing.assert_allclose(jax.grad(loss)(d, b), 1 / d - b / d**2)
    np.testing.assert_allclose(jax.grad(loss, 1)(d, b), 1 / d)
    np.testing.assert_allclose(
        jax.hessian(lambda x: loss(x, b))(d), jnp.diag(2 * b / d**3 - 1 / d**2)
    )
    np.testing.assert_allclose(jax.grad(lambda x: loss(stx.stop_gradient(x), x))(d), 1 / d)


def test_jax_keys():
    d = jnp.ones(3)

    def draw(d, key):
        return stx.sample(stx.diag(d, stx.positive_definite), key=key)

    law = stx.distributions.Gaussian.from_covariance(stx.diag(d, stx.positive_definite))
    np.testing.assert_array_equal(law.sample(0), law.sample(jax.random.key(0)))
    assert stx.plan(draw(d, 0)) is stx.plan(draw(d, 1))
    np.testing.assert_array_equal(stx.compute(draw(d, 0)), stx.compute(draw(d, jax.random.key(0))))
    for seed in (np.int32(0), np.int64(0)):
        np.testing.assert_array_equal(stx.compute(draw(d, seed)), stx.compute(draw(d, 0)))
    with pytest.raises(TypeError, match="bool"):
        draw(d, np.bool_(True))
    with pytest.raises(TypeError, match="bool"):
        draw(d, True)
    rng = np.random.default_rng(0)
    with pytest.raises(TypeError, match="generator"):
        jax.jit(lambda x: draw(x, rng).key)(d)
    with pytest.raises(TypeError, match="generator"):
        stx.batch(lambda x: draw(x, rng), d[None])


def test_numpy_keys():
    with stx.use_backend("numpy"):
        a = stx.diag(np.ones(3), stx.positive_definite)
        law = stx.distributions.Gaussian.from_covariance(a)
        np.testing.assert_array_equal(law.sample(0), law.sample(np.array(0)))
        rng = np.random.default_rng(0)
        expected = np.random.default_rng(0)
        q = stx.sample(a, rng)
        assert q.key == expected.integers(0, 2**63 - 1)
        assert stx.plan(q) is stx.plan(stx.sample(a, 1))
        stx.compute(q)
        assert rng.random() == expected.random()
        with pytest.raises(TypeError, match="bool"):
            stx.trace(a, key=False)


@pytest.mark.torch
@pytest.mark.parametrize("fullgraph", [None, True, False])
def test_torch_rhs(monkeypatch, fullgraph):
    torch = pytest.importorskip("torch")
    d = torch.tensor([2.0, 4.0])
    b = torch.ones_like(d, requires_grad=True)
    monkeypatch.setattr(derivatives, "operator_variation", forbidden)
    monkeypatch.setattr(tangents, "operator_variation", forbidden)
    f = stx.compute(solve)

    def loss(y):
        return f(d, y).sum()

    fn = loss if fullgraph is None else torch.compile(loss, backend="eager", fullgraph=fullgraph)
    torch.testing.assert_close(torch.autograd.grad(fn(b), b)[0], 1 / d)
    if fullgraph is None:
        torch.testing.assert_close(torch.func.grad(loss)(b), 1 / d)
        torch.testing.assert_close(torch.func.jvp(loss, (b,), (b,))[1], (b / d).sum())
        torch.testing.assert_close(torch.func.vmap(torch.func.grad(loss))(b[None]), (1 / d)[None])


@pytest.mark.torch
def test_torch_keys():
    torch = pytest.importorskip("torch")
    d = torch.ones(3)
    law = stx.distributions.Gaussian.from_covariance(stx.diag(d, stx.positive_definite))
    torch.testing.assert_close(law.sample(0), law.sample(torch.tensor(0)), atol=0, rtol=0)
    rng = torch.Generator().manual_seed(0)
    expected = torch.Generator().manual_seed(0)

    def draw(x, key):
        return stx.sample(stx.diag(x, stx.positive_definite), key)

    q = draw(d, rng)
    torch.testing.assert_close(q.key, torch.randint(2**63 - 1, (), generator=expected))
    assert stx.plan(q) is stx.plan(draw(d, 1))
    stx.compute(q)
    torch.testing.assert_close(rng.get_state(), expected.get_state())
    for seed in (np.int32(0), np.int64(0)):
        torch.testing.assert_close(draw(d, seed).key, draw(d, 0).key)
    with pytest.raises(TypeError, match="bool"):
        draw(d, np.bool_(True))
    with pytest.raises(TypeError, match="bool"):
        draw(d, True)
    with pytest.raises(TypeError, match="generator"):
        stx.batch(lambda x: draw(x, rng), d[None])
    for fullgraph in (False, True):
        fn = torch.compile(
            lambda x: draw(x, rng).key,
            backend="eager",
            fullgraph=fullgraph,
            isolate_recompiles=True,
        )
        with pytest.raises(Exception, match="Mutable generators are eager-only"):
            fn(d)
        torch.testing.assert_close(rng.get_state(), expected.get_state())


def test_abstract_batch_binding():
    d, b = (jax.ShapeDtypeStruct((3, 2), jnp.float64) for _ in range(2))
    plan = stx.plan(stx.batch(solve, d, b))
    x, y = jnp.full(d.shape, 2.0), jnp.ones(b.shape)
    with pytest.raises(TypeError, match="stx.batch"):
        plan(x, y)
    np.testing.assert_allclose(plan(stx.batch(solve, x, y)), y / x)


def test_abstract_keys_and_barrier():
    d, b = (jax.ShapeDtypeStruct((2,), jnp.float64) for _ in range(2))
    a = stx.diag(d, stx.positive_definite)
    assert stx.cost(stx.solve(stx.stop_gradient(a), b)) == stx.cost(solve(d, b))
    with pytest.raises(TypeError, match="JAX key"):
        stx.plan(stx.sample(a, key=jax.ShapeDtypeStruct((), jnp.int32)))
    for key in (jax.eval_shape(jax.random.key, 0), jax.ShapeDtypeStruct((2,), jnp.uint32)):
        assert stx.plan(stx.sample(a, key=key))


def test_adaptive_keys():
    with stx.use_backend("numpy"):
        a = stx.diag(np.arange(1.0, 7.0), stx.positive_definite)
        rng = np.random.default_rng(0)
        expected = np.random.default_rng(0)

        def apply(k):
            pre = stx.preconditioning.adaptive_nystrom_preconditioner(a, max_rank=4, key=k)
            return stx.compute(stx.apply(pre, np.ones(6)))

        for key, seed in ((0, 0), (rng, expected.integers(0, 2**63 - 1))):
            np.testing.assert_allclose(apply(key), apply(np.asarray(seed)))
        assert rng.random() == expected.random()


def shifted_diagonal(x, y):
    a = stx.kron_sum(stx.diag(x), stx.diag(y)) - 0.5 * stx.identity(4, dtype=x.dtype)
    return stx.compute(
        stx.diagonal(stx.inv(stx.assume(a, stx.positive_definite))),
        limits=stx.Limits(max_dense_entries=100_000),
    )


def test_shifted_single_axis():
    x, y = jnp.array([1.0, 3.0]), jnp.array([2.0, 5.0])
    partial = -1 / (x[:, None] + y - 0.5) ** 2
    for fn, point, expected in (
        (lambda u: shifted_diagonal(u, y), x, partial.sum(1)),
        (lambda v: shifted_diagonal(x, v), y, partial.sum(0)),
        (lambda u: shifted_diagonal(u, stx.stop_gradient(u + y - x)), x, partial.sum(1)),
    ):

        def total(z):
            return fn(z).sum()

        np.testing.assert_allclose(jax.grad(total)(point), expected)
        direction = jnp.array([1.0, -2.0])
        np.testing.assert_allclose(jax.jvp(total, (point,), (direction,))[1], expected @ direction)


@pytest.mark.torch
def test_torch_shifted_single_axis():
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 3.0], requires_grad=True)
    y = torch.tensor([2.0, 5.0])
    (grad,) = torch.autograd.grad(shifted_diagonal(x, y).sum(), x)
    torch.testing.assert_close(grad, (-1 / (x[:, None] + y - 0.5) ** 2).sum(1))


@pytest.mark.torch
def test_torch_sketch_generator():
    torch = pytest.importorskip("torch")
    sketch = stx.randomized.sparse_sketch((2, 4), key=torch.Generator().manual_seed(0))
    assert isinstance(sketch.buckets, torch.Tensor)
    assert isinstance(sketch.signs, torch.Tensor)


@pytest.mark.parametrize("stop", ["array", "operator", "live"])
def test_joint_abstract_activity(stop):
    @stx.compute(optimize="joint")
    def f(d, b):
        a = stx.diag(stx.stop_gradient(d) if stop == "array" else d, stx.positive_definite)
        return stx.solve(stx.stop_gradient(a) if stop == "operator" else a, b)

    d, b = jnp.arange(2.0, 8.0), jnp.ones(6)
    specs = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (d, b))
    abstract, real = f.cost(*specs).joint, f.cost(d, b).joint
    assert abstract.selected == real.selected == ((0, 1) if stop == "live" else (1,))
    assert abstract.forward == real.forward
    assert abstract.reverse == real.reverse
    assert str(f.cost(*specs)) == str(f.cost(d, b))
    assert f.explain(*specs) == f.explain(d, b)
    plan = f.plan(*specs)
    assert plan.objective.selected == real.selected
    np.testing.assert_allclose(plan(d, b), b / d)


@pytest.mark.parametrize("case", ["first", "last", "live_shift", "shift_only"])
@pytest.mark.parametrize("mode", ["grad", "jvp"])
def test_shifted_dense_axis_budget(case, mode):
    z = jnp.array([[4.0, 0.5], [0.5, 5.0]])
    y = jnp.array([3.0, 4.0])
    shift = jnp.array(-0.5)
    eye = stx.identity(2, dtype=z.dtype)

    def f(point):
        matrix = z if case == "shift_only" else point
        dense, diag = stx.dense(matrix, stx.hermitian), stx.diag(y)
        a = stx.kron_sum(diag, dense) if case == "last" else stx.kron_sum(dense, diag)
        unit = stx.kron(eye, eye)
        if case == "shift_only":
            k = a + point * unit
        elif case == "live_shift":
            k = a + shift * unit
        else:
            k = a - 0.5 * unit
        return stx.compute(stx.logdet(stx.assume(k, stx.positive_definite)))

    point = shift if case == "shift_only" else z
    derivative = sum(np.linalg.inv(z + (v + shift) * jnp.eye(2)) for v in y)
    expected = np.trace(derivative) if case == "shift_only" else derivative
    if mode == "grad":
        np.testing.assert_allclose(jax.grad(f)(point), expected)
    else:
        tangent = jax.jvp(f, (point,), (point,))[1]
        np.testing.assert_allclose(tangent, np.sum(expected * point))


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("mode", ["grad", "jvp"])
def test_scaled_shifted_axis_budget(index, mode):
    z = jnp.array([[4.0, 0.5], [0.5, 5.0]])
    y, scale = jnp.array([3.0, 4.0]), jnp.array(1.5)
    eye = stx.identity(2, dtype=z.dtype)

    def f(point):
        args = [z, y, scale]
        args[index] = point
        matrix, diagonal, amplitude = args
        a = stx.kron_sum(stx.dense(matrix, stx.hermitian), stx.diag(diagonal))
        k = amplitude * (a + 0.5 * stx.kron(eye, eye))
        return stx.compute(stx.logdet(stx.assume(k, stx.positive_definite)))

    inverses = np.linalg.inv(np.asarray(z) + (np.asarray(y)[:, None, None] + 0.5) * np.eye(2))
    point = (z, y, scale)[index]
    expected = (inverses.sum(0), np.trace(inverses, axis1=1, axis2=2), 4 / scale)[index]
    if mode == "grad":
        np.testing.assert_allclose(jax.grad(f)(point), expected)
    else:
        tangent = jax.jvp(f, (point,), (jnp.ones_like(point),))[1]
        np.testing.assert_allclose(tangent, np.sum(expected))


@pytest.mark.parametrize("case", ["derived", "reordered"])
def test_abstract_builder_requires_query_for_indirect_slots(case):
    @stx.compute(optimize="joint")
    def f(d, b):
        return solve(d * 2, b) if case == "derived" else solve(b, d)

    d, b = jnp.array([2.0, 3.0]), jnp.array([4.0, 5.0])
    specs = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (d, b))
    plan = f.plan(*specs)
    with pytest.raises(TypeError, match="build_queries"):
        plan(d, b)
    expected = b / (2 * d) if case == "derived" else d / b
    np.testing.assert_allclose(plan(f.build_queries(d, b)), expected)


@pytest.mark.torch
def test_torch_scaled_shifted_axis():
    torch = pytest.importorskip("torch")
    z = torch.tensor([[4.0, 0.5], [0.5, 5.0]], dtype=torch.float64)
    y = torch.tensor([3.0, 4.0], dtype=z.dtype)
    eye = stx.identity(2, dtype=z.dtype)

    def f(s):
        a = stx.kron_sum(stx.dense(z, stx.hermitian), stx.diag(y))
        k = s * (a + 0.5 * stx.kron(eye, eye))
        return stx.compute(stx.logdet(stx.assume(k, stx.positive_definite)))

    scale = torch.tensor(1.5, dtype=z.dtype, requires_grad=True)
    torch.testing.assert_close(torch.autograd.grad(f(scale), scale)[0], 4 / scale)
    _, tangent = torch.func.jvp(f, (scale.detach(),), (torch.ones_like(scale),))
    torch.testing.assert_close(tangent, 4 / scale)


@pytest.mark.parametrize("mode", ["grad", "jvp", pytest.param("torch", marks=pytest.mark.torch)])
def test_spectral_sum_keeps_frozen_axis_without_column_loops(mode):
    if mode == "torch":
        torch = pytest.importorskip("torch")
        array = torch.as_tensor
    else:
        array = jnp.asarray
    p, q, r, o = map(array, np.array([2.0, -0.2, 3.0, -0.1]))

    def f(value):
        a = stx.structures.tridiagonal_toeplitz(24, diagonal=value, off_diagonal=q)
        b = stx.structures.reflective_tridiagonal(32, diagonal=r, off_diagonal=o)
        k = stx.kron(a, stx.identity(32)) + stx.kron(stx.identity(24), b)
        return stx.compute(
            stx.logdet(stx.assume(k, stx.positive_definite)),
            limits=stx.Limits(max_column_loops=0),
        )

    # Dirichlet and reflective boundary conditions give sine and cosine bases.
    first = 2.0 - 0.4 * np.cos(np.pi * np.arange(1, 25) / 25)
    second = 3.0 - 0.2 * np.cos(np.pi * np.arange(32) / 32)
    expected = np.sum(1 / (first[:, None] + second))
    if mode == "torch":
        p.requires_grad_()
        (actual,) = torch.autograd.grad(f(p), p)
    elif mode == "grad":
        actual = jax.grad(f)(p)
    else:
        actual = jax.jvp(f, (p,), (jnp.ones_like(p),))[1]
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_frozen_jacobi_slots_have_distinct_names_and_zero_cost():
    import json

    from structax.backends import by_name
    from structax.ir import Builder, Value, run
    from structax.kernels import Work
    from structax.serialization.plans import _PlanCodec

    dtype = np.dtype("float64")
    fixed, moving = (Value((2,), dtype) for _ in range(2))
    original = stx.diag(fixed)
    varied = (original, stx.diag(moving), original)
    backend = by_name("numpy")
    with Builder((fixed, moving)) as builder:
        first, second, third = derivatives._jacobi_summands(original, varied)
        assert first.values is third.values and first.values is not fixed
        assert second.values is moving
        assert [ins.op for ins in builder.body] == ["freeze"]
        assert builder.body[0].work == Work()
        raw = builder.raw_program(first.values)
        final = builder.finish(first.values)
    assert final.results[0].value is fixed
    assert all(ins.op != "freeze" for ins in final.body)
    codec = _PlanCodec(api.default_rules, api.default_rules.bind(backend))
    encoded = codec.encode(raw)
    codec.objects = json.loads(json.dumps(codec.objects))
    restored = codec.decode(encoded)
    assert restored.body[0].op == "freeze"
    values = np.array([2.0, 3.0])
    (result,) = run(restored, (values, -values), backend)
    np.testing.assert_array_equal(result.value, values)


def test_freeze_is_an_identity_under_compiled_batched_gradients():
    from structax.kernels import freeze

    x = jnp.array([1.0, 2.0, -3.0])
    gradient = jax.jit(jax.vmap(jax.grad(lambda t: freeze(t) * t)))
    np.testing.assert_array_equal(gradient(x), 2 * x)


@pytest.mark.torch
def test_freeze_preserves_torch_compiled_gradients():
    from structax.backends import by_name

    torch = pytest.importorskip("torch")
    freeze = by_name("torch").kernels["freeze"]
    x = torch.tensor([1.0, 2.0, -3.0], requires_grad=True)
    loss = torch.compile(lambda t: (freeze(t) * t).sum(), fullgraph=True, backend="aot_eager")
    (gradient,) = torch.autograd.grad(loss(x), x)
    torch.testing.assert_close(gradient, 2 * x)
