"""Selected hierarchical inverses, symmetric roots and explicit compression."""

import jax
import numpy as np
import pytest
from test_hierarchical import make_hodlr, make_hss

import structax as sx
from structax.backends import by_name, canonical_dtype
from structax.backends.hierarchical import register_hierarchical
from structax.structures.hierarchical import hodlr, hss


@pytest.fixture(autouse=True)
def hierarchical_backends():
    for name in ("numpy", "jax", "torch"):
        try:
            backend = by_name(name)
        except (ImportError, sx.Unsupported):
            continue
        register_hierarchical(backend, canonical_dtype)
    with jax.enable_x64():
        yield


def compute(query):
    return sx.compute(query, limits=sx.Limits(form=0))


@pytest.mark.parametrize("kind", ["hodlr", "hss"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_selected_inverse(kind, dtype):
    builder, data = (hodlr, make_hodlr) if kind == "hodlr" else (hss, make_hss)
    args, dense = data(3, dtype)
    op = sx.assume(builder(*args), sx.positive_definite)
    rhs = np.ones(len(dense), dtype=dtype)
    queries = (sx.solve(op, rhs), sx.logdet(op), sx.diagonal(sx.inv(op)), sx.trace(sx.inv(op)))
    plan = sx.plan(queries, limits=sx.Limits(form=0))
    assert "column_loop" not in plan.explain()
    results = plan(queries)
    assert all(np.all(x.ok) for x in results)
    expected = np.linalg.inv(dense)
    for result, reference in zip(
        results,
        (expected @ rhs, np.linalg.slogdet(dense)[1], np.diag(expected), np.trace(expected)),
        strict=True,
    ):
        np.testing.assert_allclose(result.value, reference, atol=1e-10, rtol=1e-10)


def test_hss_root_samples():
    args, dense = make_hss(2, np.complex128)
    op = sx.assume(hss(*args), sx.positive_definite)
    factor = sx.factor(op, serve=(sx.solve, sx.logdet, sx.sample), limits=sx.Limits(form=0))
    (root,) = sx.rules.shapes.root.parts(factor.form)
    matrix = np.asarray(root.matvec(np.eye(len(dense), dtype=dense.dtype)))
    np.testing.assert_allclose(matrix @ matrix.conj().T, dense, atol=1e-11)
    determinant = compute(sx.slogdet(root))
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=1e-11)
    queries = (
        sx.sample(op, jax.random.key(8), count=4),
        sx.sample(sx.inv(op), jax.random.key(8), count=4),
    )
    for result in compute(queries):
        assert result.ok


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_general_hss_selected(general, backend):
    args, dense = make_hss(3, np.complex128, general=general, nonuniform=general)
    if backend == "torch":
        pytest.importorskip("torch")
    op = hss(*native(args, backend))
    q = (
        sx.solve(op, native(np.ones(len(dense), dtype=complex), backend)),
        sx.slogdet(op),
        sx.diagonal(sx.inv(op)),
        sx.trace(sx.inv(op)),
    )
    with sx.use_backend(backend):
        results = compute(q)
    assert all(np.all(host(x.ok)) for x in results)
    inverse = np.linalg.inv(dense)
    for result, expected in zip(
        results,
        (
            inverse @ np.ones(len(dense)),
            np.linalg.slogdet(dense),
            np.diag(inverse),
            np.trace(inverse),
        ),
        strict=True,
    ):
        value = (
            tuple(host(x) for x in result.value)
            if isinstance(result.value, tuple)
            else host(result.value)
        )
        np.testing.assert_allclose(value, expected, atol=1e-10)


@pytest.mark.parametrize("count", [1, 2, 3, 5, 6, 7, 9, 10])
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
def test_arbitrary_leaves_and_compression(count, kind):
    from structax.structures.hierarchical import hodlr_compress, hss_compress

    n = count * 3
    x = np.arange(n, dtype=float)
    dense = 4 * np.eye(n) + np.exp(-abs(x[:, None] - x[None, :]) / 5)
    builder = hodlr_compress if kind == "hodlr" else hss_compress
    with sx.use_backend("numpy"):
        op = builder(
            sx.dense(dense, sx.hermitian),
            splits=(3,) * count,
            rank=2,
            key=np.array(4),
            oversampling=2,
        )
        np.testing.assert_allclose(op.matvec(np.eye(n)), dense, atol=1e-10)
        positive = sx.assume(op, sx.positive_definite)
        shifted = sx.assume(positive + sx.diag(np.ones(n)), sx.positive_definite)
        for a, ref in ((positive, dense), (shifted, dense + np.eye(n))):
            queries = (
                sx.solve(a, np.ones(n)),
                sx.logdet(a),
                sx.slogdet(a),
                sx.diagonal(a),
                sx.diagonal(sx.inv(a)),
                sx.trace(sx.inv(a)),
                sx.sample(a, np.array(5), count=2),
            )
            results = compute(queries)
            assert all(x.ok for x in results)
            expected = (
                np.linalg.solve(ref, np.ones(n)),
                np.linalg.slogdet(ref)[1],
                np.linalg.slogdet(ref),
                np.diag(ref),
                np.diag(np.linalg.inv(ref)),
                np.trace(np.linalg.inv(ref)),
            )
            for result, value in zip(results[:-1], expected, strict=True):
                np.testing.assert_allclose(result.value, value, atol=1e-9)


def native(value, backend):
    if isinstance(value, tuple):
        return tuple(native(x, backend) for x in value)
    if not isinstance(value, np.ndarray):
        return value
    if backend == "torch":
        import torch

        return torch.from_numpy(value.copy())
    if backend == "jax":
        import jax.numpy as jnp

        return jnp.asarray(value)
    return value


def host(value):
    if hasattr(value, "detach"):
        return value.detach().numpy()
    return np.asarray(value)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_backend_selected_and_covariance(backend, kind, dtype):
    if backend == "torch":
        pytest.importorskip("torch")
    builder, data = (hodlr, make_hodlr) if kind == "hodlr" else (hss, make_hss)
    args, dense = data(1, dtype)
    key = jax.random.key(42) if backend == "jax" else native(np.array(42), backend)
    with sx.use_backend(backend):
        op = sx.assume(builder(*native(args, backend)), sx.positive_definite)
        rhs = native(np.ones(len(dense), dtype=dtype), backend)
        q = (
            sx.solve(op, rhs),
            sx.logdet(op),
            sx.diagonal(sx.inv(op)),
            sx.sample(op, key, count=12000),
            sx.sample(sx.inv(op), key, count=12000),
        )
        planned = sx.plan(q, limits=sx.Limits(form=0))
        text = planned.explain()
        assert "column_loop" not in text
        results = planned(q)
        assert all(np.all(host(x.ok)) for x in results)
        inverse = np.linalg.inv(dense)
        np.testing.assert_allclose(host(results[2].value), np.diag(inverse), atol=1e-10)
        for result, covariance in ((results[3], dense), (results[4], inverse)):
            samples = host(result.value)
            np.testing.assert_allclose(
                samples @ samples.conj().T / samples.shape[1],
                covariance,
                atol=0.04 * np.max(np.diag(covariance).real),
                rtol=0.04,
            )


@pytest.mark.parametrize("kind", ["hodlr", "hss", "hss_general"])
@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("complex_values", [False, True])
def test_selected_derivative(kind, backend, complex_values):
    if backend == "jax":
        import jax.numpy as xp
    else:
        xp = pytest.importorskip("torch")
    with sx.use_backend(backend):
        d = native(np.array([[3.0, 0.2], [0.2, 2.0]]), backend)
        v = native(np.array([[0.1], [0.3]]) + (0.07j if complex_values else 0), backend)
        u = native(np.array([[0.2], [-0.1]]) + (0.04j if complex_values else 0), backend)
        if complex_values:
            d = native(np.array([[3.0, 0.2], [0.2, 2.0]], dtype=complex), backend)

        def function(u):
            if kind == "hodlr":
                op = hodlr((d, d), (((u, v),),), sx.positive_definite)
            else:
                op = hss((d, d), (u, v), None, ((native(np.ones((1, 1)), backend),),))
                if kind == "hss":
                    op = sx.assume(op, sx.positive_definite)
            return compute(sx.diagonal(sx.inv(op))).value.real.sum()

        def reference(u):
            upper = u @ v.conj().T
            matrix = xp.concatenate(
                (xp.concatenate((d, upper), axis=1), xp.concatenate((upper.conj().T, d), axis=1)),
                axis=0,
            )
            return xp.linalg.inv(matrix).diagonal().real.sum()

        if backend == "jax":
            np.testing.assert_allclose(jax.jit(function)(u), reference(u), atol=1e-10)
            np.testing.assert_allclose(jax.grad(function)(u), jax.grad(reference)(u), atol=1e-9)
            direction = xp.ones_like(u)
            np.testing.assert_allclose(
                jax.jvp(function, (u,), (direction,))[1],
                jax.jvp(reference, (u,), (direction,))[1],
                atol=1e-9,
            )
        else:
            u.requires_grad_()
            actual = xp.autograd.grad(function(u), u)[0]
            expected = xp.autograd.grad(reference(u), u)[0]
            np.testing.assert_allclose(host(actual), host(expected), atol=1e-9)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_hss_false_pd_promise(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    with sx.use_backend(backend):
        d = native(-np.eye(3), backend)
        u = native(np.ones((3, 1)), backend)
        b = native(np.zeros((1, 1)), backend)
        op = sx.assume(hss((d, d), (u, u), None, ((b,),)), sx.positive_definite)
        key = jax.random.key(0) if backend == "jax" else native(np.array(0), backend)
        for result in compute((sx.logdet(op), sx.diagonal(sx.inv(op)), sx.sample(op, key))):
            assert int(host(result.status)) in (sx.Status.VIOLATED, sx.Status.UNRESOLVED)
            assert np.isnan(host(result.value)).all()


@pytest.mark.parametrize("kind", ["hodlr", "hss"])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_matrix_free_compression_determinism(kind, backend):
    from structax.structures.hierarchical import hodlr_compress, hss_compress

    if backend == "torch":
        pytest.importorskip("torch")
    n = 18
    x = np.arange(n)
    phase = np.exp(0.2j * x)
    dense = (
        4 * np.eye(n)
        + phase[:, None] * np.exp(-abs(x[:, None] - x[None, :]) / 5) * phase.conj()[None, :]
    )
    builder = hodlr_compress if kind == "hodlr" else hss_compress
    with sx.use_backend(backend):
        matrix = native(dense, backend)
        key = jax.random.key(9) if backend == "jax" else native(np.array(9), backend)
        calls = []

        def action(x):
            calls.append(x.shape)
            assert len(x.shape) == 1 or x.shape[1] < n
            return matrix @ x

        op = sx.linear(action, (n, n), np.complex128, sx.hermitian, adjoint=action)
        first = builder(op, splits=(6, 6, 6), rank=2, key=key, oversampling=2)
        second = builder(op, splits=(6, 6, 6), rank=2, key=key, oversampling=2)
        identity = native(np.eye(n, dtype=complex), backend)
        np.testing.assert_allclose(host(first.matvec(identity)), dense, atol=1e-10)
        np.testing.assert_array_equal(host(first.matvec(identity)), host(second.matvec(identity)))
        assert calls


@pytest.mark.parametrize("kind", ["hodlr", "hss"])
def test_shared_factor_and_cost_scaling(kind):
    builder, data = (hodlr, make_hodlr) if kind == "hodlr" else (hss, make_hss)
    costs = []
    with sx.use_backend("numpy"):
        for depth in (3, 4):
            args, dense = data(depth, np.float64, leaf_size=6)
            op = sx.assume(builder(*args), sx.positive_definite)
            base = (sx.solve(op, np.ones(len(dense))), sx.logdet(op))
            joint = (
                *base,
                sx.diagonal(sx.inv(op)),
                sx.trace(sx.inv(op)),
                sx.sample(op, np.array(4)),
            )
            base_plan = sx.plan(base, limits=sx.Limits(form=0))
            joint_plan = sx.plan(joint, limits=sx.Limits(form=0))
            for primitive in ("cholesky", "qr", "lu"):
                assert sum(i.op == primitive for i in base_plan.program.body) == sum(
                    i.op == primitive for i in joint_plan.program.body
                )
            assert "column_loop" not in sx.explain(joint, limits=sx.Limits(form=0))
            cost = sx.cost(joint, limits=sx.Limits(form=0))
            total = sum(part.flops for part in (cost.factor, *cost.queries.values(), cost.checks))
            costs.append(total)
            assert total < len(dense) ** 3
        assert costs[1] / costs[0] < (3 if kind == "hodlr" else 2.4)


@pytest.mark.parametrize("count", [3, 5, 10])
def test_general_unbalanced_hss(count):
    from structax.structures.hierarchical import hss_compress

    rng = np.random.default_rng(84)
    n = 6 * count
    u = (rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))) / 20
    v = (rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))) / 20
    dense = 3 * np.eye(n) + u @ v.conj().T
    with sx.use_backend("numpy"):
        op = hss_compress(sx.dense(dense), splits=(6,) * count, rank=2, key=np.array(8))
        np.testing.assert_allclose(op.matvec(np.eye(n)), dense, atol=1e-11)
        for a, matrix in ((op, dense), (op.T, dense.T), (op.H, dense.conj().T)):
            diagonal, trace, solve = compute(
                (sx.diagonal(sx.inv(a)), sx.trace(sx.inv(a)), sx.solve(a, np.ones(n)))
            )
            assert diagonal.ok and trace.ok and solve.ok
            inverse = np.linalg.inv(matrix)
            np.testing.assert_allclose(diagonal.value, np.diag(inverse), atol=1e-11)
            np.testing.assert_allclose(trace.value, np.trace(inverse), atol=1e-11)
            np.testing.assert_allclose(solve.value, inverse @ np.ones(n), atol=1e-11)
