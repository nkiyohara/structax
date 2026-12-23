"""Compact polar factors, singular-coordinate maps and metric singular triplets."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


def _complex(seed, shape):
    gen = np.random.default_rng(seed)
    return gen.normal(size=shape) + 1j * gen.normal(size=shape)


def _reference(a, fn):
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    return (u * fn(s)) @ vh


@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (3, 3)])
def test_polar_and_procrustes(backend, shape):
    a = _complex(81, shape)
    rank = (
        stx.invertible
        if shape[0] == shape[1]
        else (
            stx.properties.full_column_rank if shape[0] > shape[1] else stx.properties.full_row_rank
        )
    )
    op = stx.linalg.polar(stx.dense(backend.array(a), rank))
    p = np.asarray(stx.compute(stx.linalg.dense_entries(op), errors="raise"))
    prop = stx.rules.infer(op, stx.api.default_rules)
    assert (stx.properties.unitary in prop) == (shape[0] == shape[1])
    assert (stx.properties.isometric in prop) == (shape[0] >= shape[1])
    np.testing.assert_allclose(p, _reference(a, np.ones_like), atol=1e-12)
    # Polar attains the Procrustes trace bound and the corresponding distance.
    s = np.linalg.svd(a, compute_uv=False)
    np.testing.assert_allclose(np.vdot(p, a), s.sum(), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(a - p) ** 2, np.sum((s - 1) ** 2))


@pytest.mark.parametrize(
    "rank,s,status",
    [
        (None, (2, 0), stx.Status.VIOLATED),
        (None, (2, 1e-30), stx.Status.UNRESOLVED),
        (1, (2, 2), stx.Status.UNRESOLVED),
        (1, (2, 1), stx.Status.VIOLATED),
        (2, (1, 0), stx.Status.VIOLATED),
        (0, (2, 0), stx.Status.VIOLATED),
        (0, (0, 0), stx.Status.OK),
    ],
)
def test_polar_rank_contract(rank, s, status):
    with stx.use_backend("numpy"):
        op = stx.linalg.polar(stx.dense(np.diag(s).astype(float)), rank=rank)
        ans = stx.results(op @ np.ones(2))
        assert ans.status == status
        if status == stx.Status.OK:
            np.testing.assert_array_equal(ans.value, np.zeros(2))
        else:
            assert np.isnan(ans.value).all()


def test_polar_compositions_preserve_the_rank_check():
    with stx.use_backend("numpy"):
        p = stx.linalg.polar(stx.dense(np.diag([2.0, 0.0])))
        queries = (
            stx.norm(p),
            stx.quadratic_form(p, np.ones(2)),
            stx.trace(p),
            stx.linalg.entries(p, (0,), (0,)),
            (p.H @ p) @ np.ones(2),
        )
        for result in stx.results(queries):
            assert result.status == stx.Status.VIOLATED


@pytest.mark.parametrize("rank", [-1, 4, 1.5, True])
def test_rank_is_static_and_in_range(rank):
    with pytest.raises((TypeError, ValueError)):
        stx.linalg.polar(stx.dense(np.ones((3, 4))), rank=rank)


def test_compact_factor_gauge_and_gram_identities():
    basis, dual = _complex(1, (27, 2)), _complex(2, (17, 2))
    q = np.linalg.qr(_complex(3, (2, 2)))[0]
    a = basis @ dual.conj().T
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    u, s, vh = u[:, :2], s[:2], vh[:2]
    with stx.use_backend("numpy"):
        for left, right in ((basis, dual), (basis @ q, dual @ q)):
            op = stx.low_rank(left, right)
            query = stx.linalg.polar(op, rank=2) @ np.eye(17)
            plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
            assert "thin_lowrank_svd" in {rule.name for rule in plan.rules_used}
            p = plan(query, errors="raise")
            np.testing.assert_allclose(p @ (vh.conj().T * s) @ vh, a, atol=2e-13)
            np.testing.assert_allclose(p.conj().T @ p, vh.conj().T @ vh, atol=2e-13)
            np.testing.assert_allclose(p @ p.conj().T, u @ u.conj().T, atol=2e-13)
            assert stx.results(stx.linalg.polar(op) @ np.ones(17)).status == stx.Status.VIOLATED


@pytest.mark.parametrize(
    "fn,scalar,shape",
    [
        (stx.expm, np.exp, (3, 3)),
        (stx.linalg.logm, np.log, (3, 3)),
        (stx.linalg.sqrtm, np.sqrt, (4, 3)),
        (stx.linalg.inv_sqrtm, lambda x: x**-0.5, (3, 3)),
        (partial(stx.linalg.fractional_matrix_power, p=2), np.square, (3, 5)),
        (stx.linalg.cosm, np.cos, (3, 3)),
        (np.sin, np.sin, (4, 3)),
        (stx.linalg.sinm, np.sin, (3, 5)),
        (stx.linalg.tanhm, np.tanh, (4, 3)),
    ],
)
def test_scalar_maps_and_readouts(backend, fn, scalar, shape):
    a = _complex(7, shape)
    b = _complex(8, shape[1])
    expected = _reference(a, scalar)
    op = stx.linalg.singular_value_function(stx.dense(backend.array(a)), fn)
    queries = [
        op @ backend.array(b),
        stx.norm(op),
        stx.norm(op, 2),
        stx.linalg.entries(op, (2, 0), (1, 2)),
    ]
    wanted = [
        expected @ b,
        np.linalg.norm(expected),
        np.linalg.norm(expected, 2),
        expected[[2, 0], [1, 2]],
    ]
    if shape[0] == shape[1]:
        queries.extend((stx.trace(op), stx.quadratic_form(op, backend.array(b))))
        wanted.extend((np.trace(expected), np.vdot(b, expected @ b)))
    for result, reference in zip(stx.results(tuple(queries)), wanted, strict=True):
        np.testing.assert_allclose(np.asarray(result.unwrap()), reference, rtol=1e-12, atol=1e-12)


def test_scalar_zero_domain():
    with stx.use_backend("numpy"):
        for a in (np.diag([2.0, 0]), np.eye(3, 2)):
            for fn in (stx.expm, stx.linalg.logm, stx.linalg.inv_sqrtm, stx.linalg.cosm):
                result = stx.results(
                    stx.linalg.singular_value_function(stx.dense(a), fn) @ np.ones(2)
                )
                assert result.status == stx.Status.VIOLATED
            op = stx.linalg.singular_value_function(stx.dense(a), stx.linalg.sinm)
            np.testing.assert_allclose(
                stx.compute(stx.linalg.dense_entries(op), errors="raise"), _reference(a, np.sin)
            )


def _check_jax_derivatives(f, point, direction, reference, atol=2e-8):
    point, direction = jnp.asarray(point), jnp.asarray(direction)
    primal, change = jax.jvp(f, (point,), (direction,))
    h = 2e-6
    plus, minus = (
        reference(np.asarray(point + h * direction)),
        reference(np.asarray(point - h * direction)),
    )
    changes = jax.tree.leaves(change)
    for dx, p, m in zip(changes, jax.tree.leaves(plus), jax.tree.leaves(minus), strict=True):
        np.testing.assert_allclose(dx, (p - m) / (2 * h), atol=atol, rtol=atol)

    def seed(x):
        z = _complex(38, x.shape)
        return jnp.asarray(z if x.dtype.kind == "c" else z.real, dtype=x.dtype)

    bar = jax.tree.map(seed, primal)
    # JAX transposes the complex bilinear pairing. Conjugate Hilbert seeds at its boundary.
    (grad,) = jax.vjp(f, point)[1](jax.tree.map(jnp.conj, bar))
    expected = sum(np.vdot(g, d).real for g, d in zip(jax.tree.leaves(bar), changes, strict=True))
    np.testing.assert_allclose(np.sum(grad * direction).real, expected, atol=atol, rtol=atol)


@pytest.mark.parametrize("kind", ["polar", "compact", "zero", "scalar", "callback"])
def test_jax_rectangular_differential(kind):
    a = np.eye(3, 5, dtype=complex) * (1 + 1j)
    b = _complex(19, (5, 2))
    with jax.enable_x64():
        if kind == "compact":
            left = _complex(4, (3, 2))
            right = _complex(5, (5, 2))

            def f(basis):
                return stx.compute(
                    stx.linalg.polar(stx.low_rank(basis, jnp.asarray(right)), rank=2)
                    @ jnp.asarray(b)
                )

            def ref(basis):
                return _reference(basis @ right.conj().T, lambda s: np.array([1, 1, 0])) @ b

            _check_jax_derivatives(f, left, _complex(12, left.shape), ref)
        else:

            def make(x):
                op = stx.dense(0 * x if kind == "zero" else x)
                if kind in ("polar", "zero"):
                    return stx.linalg.polar(op, rank=0 if kind == "zero" else None)
                return stx.linalg.singular_value_function(
                    op, stx.linalg.sinm if kind == "scalar" else lambda s: s * s
                )

            scalar = {
                "polar": np.ones_like,
                "zero": np.zeros_like,
                "scalar": np.sin,
                "callback": np.square,
            }[kind]
            _check_jax_derivatives(
                lambda x: stx.compute(make(x) @ jnp.asarray(b)),
                a,
                _complex(9, a.shape),
                lambda x: _reference(x, scalar) @ b,
            )


def test_polar_of_an_inverse():
    a = _complex(39, (2, 2)) + 3 * np.eye(2)
    b = _complex(40, 2)

    def f(x):
        op = stx.linalg.polar(stx.inv(stx.dense(x)))
        return stx.compute(op @ jnp.asarray(b))

    with jax.enable_x64():
        _check_jax_derivatives(
            f, a, _complex(41, a.shape), lambda x: _reference(np.linalg.inv(x), np.ones_like) @ b
        )


def test_readout_differentials():
    a = _complex(91, (3, 3))
    b = _complex(92, 3)

    def function(x):
        op = stx.linalg.singular_value_function(stx.dense(x), stx.linalg.tanhm)
        qs = (
            stx.quadratic_form(op, jnp.asarray(b)),
            stx.linalg.entries(op, (0, 1), (1, 2)),
            stx.trace(op),
            stx.norm(op),
            stx.norm(op, 2),
        )
        return stx.compute(qs)

    def reference(x):
        y = _reference(x, np.tanh)
        return (
            np.vdot(b, y @ b),
            y[[0, 1], [1, 2]],
            np.trace(y),
            np.linalg.norm(y),
            np.linalg.norm(y, 2),
        )

    with jax.enable_x64():
        _check_jax_derivatives(function, a, _complex(93, a.shape), reference)


def _metric_reference(a, m, n, count):
    c, d = np.linalg.cholesky(m).conj().T, np.linalg.cholesky(n).conj().T
    b = np.linalg.solve(d.T, (c @ a).T).T
    u, s, vh = np.linalg.svd(b, full_matrices=False)
    u, v = np.linalg.solve(c, u), np.linalg.solve(d, vh.conj().T)
    pivot = v[np.argmax(np.abs(v) >= np.max(np.abs(v), axis=0) / 2, axis=0), np.arange(len(s))]
    phase = pivot.conj() / abs(pivot)
    return (u * phase)[:, :count], s[:count], (v * phase)[:, :count]


@pytest.mark.parametrize("side", ["left", "right", "both"])
def test_metric_equations(backend, side):
    a = _complex(31, (3, 5))
    c, d = _complex(32, (3, 3)), _complex(33, (5, 5))
    m, n = c.conj().T @ c + np.eye(3), d.conj().T @ d + np.eye(5)
    left = stx.dense(backend.array(m), stx.positive_definite) if side != "right" else None
    right = stx.dense(backend.array(n), stx.positive_definite) if side != "left" else None
    q = stx.singular_triplets(
        stx.dense(backend.array(a)), k=2, left_metric=left, right_metric=right
    )
    u, s, v = map(np.asarray, stx.compute(q, errors="raise"))
    if left is None:
        m = np.eye(3)
    if right is None:
        n = np.eye(5)
    np.testing.assert_allclose(s, _metric_reference(a, m, n, 2)[1])
    np.testing.assert_allclose(u.conj().T @ m @ u, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(v.conj().T @ n @ v, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(a @ v, u * s, atol=1e-12)
    np.testing.assert_allclose(a.conj().T @ m @ u, (n @ v) * s, atol=1e-12)


@pytest.mark.parametrize(
    "kind,rule",
    [("banded", "banded_cholesky"), ("sparse", "sparse_cholesky"), ("kron", "sqrt_factor_kron")],
)
def test_structured_metric_factors(kind, rule):
    m = np.diag(np.full(6, 3.0)) + np.diag(np.ones(5), 1) + np.diag(np.ones(5), -1)
    a = _complex(5, (6, 4))
    with stx.use_backend("numpy"):
        if kind == "sparse":
            rows, cols = m.nonzero()
            metric = stx.sparsity.static_sparse(m[rows, cols], rows, cols, m.shape)
        elif kind == "banded":
            metric = stx.banded(tuple(np.diag(m, i) for i in (0, -1, 1)), (0, -1, 1))
        else:

            def positive(n):
                return stx.diag(np.arange(n) + 1.0, stx.positive_definite)

            metric = stx.kron(positive(2), positive(3))
            m = np.kron(np.diag([1, 2]), np.diag([1, 2, 3]))
        n = np.diag(np.arange(4) + 2.0)
        query = stx.singular_triplets(
            stx.dense(a),
            left_metric=stx.assume(metric, stx.positive_definite),
            right_metric=stx.diag(np.diag(n), stx.positive_definite),
        )
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        assert rule in {r.name for r in plan.rules_used}
        np.testing.assert_allclose(
            plan(query, errors="raise")[1], _metric_reference(a, m, n, None)[1]
        )


@pytest.mark.parametrize("shape", [(4, 3), (3, 4)])
def test_metric_differentials(shape):
    a = _complex(58, shape)

    def metrics(x):
        left, right = x + _complex(60, shape), x - _complex(61, shape)
        return left @ left.conj().T + np.eye(shape[0]), right.conj().T @ right + 2 * np.eye(
            shape[1]
        )

    def f(x):
        m, n = metrics(x)
        return stx.compute(
            stx.singular_triplets(
                stx.dense(x),
                k=2,
                left_metric=stx.dense(m, stx.positive_definite),
                right_metric=stx.dense(n, stx.positive_definite),
            )
        )

    with jax.enable_x64():
        _check_jax_derivatives(
            f, a, _complex(59, shape), lambda x: _metric_reference(x, *metrics(x), 2)
        )


def test_keyed_metric_triplets():
    with stx.use_backend("numpy"):
        a = np.eye(9, 6) * np.array([4.0, 2.0, 0.0, 0.0, 0.0, 0.0])
        query = stx.singular_triplets(
            stx.dense(a),
            k=1,
            left_metric=stx.diag(np.arange(9) + 1.0, stx.positive_definite),
            method=stx.methods.RandomizedSVD(oversampling=1),
            key=np.asarray(7),
        )
        u, s, v = stx.compute(query, limits=stx.Limits(max_dense_entries=0), errors="raise")
        np.testing.assert_allclose(s, [4.0])
        np.testing.assert_allclose(a @ v, u * s, atol=1e-12)


def test_metric_contracts():
    with stx.use_backend("numpy"):
        a = stx.dense(np.eye(3, 2))
        with pytest.raises(ValueError, match="shape"):
            stx.singular_triplets(a, left_metric=stx.identity(2))
        with pytest.raises(stx.PlanningError):
            stx.compute(stx.singular_triplets(a, right_metric=stx.dense(np.eye(2))))
        for m in (np.diag([2.0, -1]), np.array([[2.0, 1.0], [0.0, 3.0]])):
            answer = stx.results(
                stx.singular_triplets(a, right_metric=stx.dense(m, stx.positive_definite)),
            )
            assert answer.status == stx.Status.VIOLATED


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["compact", "scalar", "metric"])
def test_torch_real_pairing(kind):
    torch = pytest.importorskip("torch")
    a = torch.as_tensor(_complex(61, (4, 2)))
    da = torch.as_tensor(_complex(62, (4, 2)))
    b = torch.as_tensor(_complex(63, 3))
    right = torch.as_tensor(_complex(64, (3, 2)))

    def compute(x):
        op = stx.low_rank(x, right)
        if kind == "compact":
            return stx.compute(stx.linalg.polar(op, rank=2) @ b)
        if kind == "scalar":
            return stx.compute(stx.linalg.singular_value_function(op, stx.linalg.sinm) @ b)
        metric = stx.dense(x.mH @ x + torch.eye(2), stx.positive_definite)
        return stx.compute(stx.singular_triplets(stx.dense(x), right_metric=metric))[1]

    with stx.use_backend("torch"):
        y, dy = torch.func.jvp(compute, (a,), (da,))
        seed = torch.ones_like(y)
        (grad,) = torch.func.vjp(compute, a)[1](seed)
        fd = (compute(a + 1e-6 * da) - compute(a - 1e-6 * da)) / 2e-6
        torch.testing.assert_close(dy, fd, atol=2e-8, rtol=2e-8)
        torch.testing.assert_close(
            torch.vdot(seed, dy).real, torch.vdot(grad.flatten(), da.flatten()).real
        )


@pytest.mark.parametrize(
    "column", [[2.0, 0.2, 0.04, 0.2], [2.0, 0.2, 0.0, 0.1], [0.0, 1.0, 2.0, 2.0, 1.0]]
)
def test_real_circulant_singular_vectors(backend, column):
    c = stx.circulant(backend.array(np.array(column)))
    u, s, v = map(np.asarray, stx.compute(stx.singular_triplets(c), errors="raise"))
    matrix = np.asarray(stx.to_dense(c))
    np.testing.assert_allclose(s, np.linalg.svd(matrix, compute_uv=False), atol=1e-13)
    np.testing.assert_allclose((u * s) @ v.T, matrix, atol=1e-13)
    for basis in (u, v):
        np.testing.assert_allclose(basis.T @ basis, np.eye(len(s)), atol=1e-13)


@pytest.mark.parametrize(
    "solver", [None, stx.methods.GMRES(), stx.methods.BiCGSTAB(), stx.methods.LSMR()]
)
def test_checked_singular_map_solves(backend, solver):
    a = np.array([[1.0, 0.2], [0.1, 2.0]])
    b = backend.array(np.array([1.0, 2.0]))
    op = stx.dense(backend.array(a), stx.invertible)
    for mapped, values in (
        (stx.linalg.polar(op), np.ones_like),
        (stx.linalg.singular_value_function(op, stx.linalg.sinm), np.sin),
    ):
        query = stx.lstsq if isinstance(solver, stx.methods.LSMR) else stx.solve
        x = stx.compute(query(mapped, b, method=solver), errors="raise")
        np.testing.assert_allclose(_reference(a, values) @ np.asarray(x), b, atol=1e-8)
        if solver is None:
            np.testing.assert_allclose(stx.compute(stx.lstsq(mapped, b), errors="raise"), x)


def test_diagonal_singular_operations_without_formation(backend):
    a = stx.diag(backend.array(np.array([-2.0, 0.1, 3.0])))
    b = backend.array(np.ones(3))
    strict = stx.Limits(max_dense_entries=0, max_column_loops=0)
    for op, expected in (
        (stx.linalg.polar(a), [-1, 1, 1]),
        (stx.linalg.polar(a, rtol=0.1), [-1, 0, 1]),
        (stx.linalg.singular_value_function(a, stx.linalg.sinm), np.sin([-2.0, 0.1, 3.0])),
    ):
        np.testing.assert_allclose(stx.compute(op @ b, limits=strict, errors="raise"), expected)
    metric = stx.diag(backend.array(np.array([4.0, 2.0, 1.0])), stx.positive_definite)
    u, s, v = stx.compute(
        stx.singular_triplets(a, left_metric=metric), limits=strict, errors="raise"
    )
    np.testing.assert_allclose(s, [4.0, 3.0, 0.1 * np.sqrt(2.0)])
    np.testing.assert_allclose(
        np.asarray(u) * np.asarray(s), np.asarray(v) * np.array([-2.0, 0.1, 3.0])[:, None]
    )


@pytest.mark.parametrize("width", [1, 3])
def test_rank_deficient_stored_gram_root(backend, width):
    u = np.array([[1.0], [2.0]]) * np.ones((1, width))
    gram = stx.assume(stx.low_rank(backend.array(u)), stx.positive_semidefinite)
    root = np.asarray(
        stx.compute(
            stx.linalg.sqrt_factor(gram), limits=stx.Limits(max_dense_entries=4), errors="raise"
        )
    )
    np.testing.assert_allclose(root @ root.T, u @ u.T)
    assert root.shape == (2, 2)


@pytest.mark.parametrize("name", ["jax", "torch"])
@pytest.mark.parametrize("product", [True, False])
def test_fixed_polar_in_composed_derivatives(name, product):
    torch = pytest.importorskip("torch") if name == "torch" else None
    array = torch.as_tensor if torch else jnp.asarray
    matrix = np.array([[1.0, 0.2], [0.1, 2.0]])
    expected = np.trace(_reference(matrix, np.ones_like)) if product else 2.0

    def f(t):
        varying = stx.diag(t * array(np.ones(2)))
        op = fixed @ varying if product else fixed + varying
        return stx.compute(stx.trace(op), limits=stx.Limits(max_dense_entries=16))

    with stx.use_backend(name), jax.enable_x64():
        fixed = stx.linalg.polar(stx.dense(array(matrix), stx.invertible))
        point, direction = array(np.array(0.5)), array(np.array(1.0))
        if torch:
            reverse = torch.func.grad(f)(point)
            _, forward = torch.func.jvp(f, (point,), (direction,))
        else:
            reverse = jax.jit(jax.grad(f))(point)
            _, forward = jax.jvp(f, (point,), (direction,))
        np.testing.assert_allclose(forward, expected, rtol=1e-7)
        np.testing.assert_allclose(reverse, expected, rtol=1e-7)


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_varying_nested_polar_derivative(name):
    torch = pytest.importorskip("torch") if name == "torch" else None
    array = torch.as_tensor if torch else jnp.asarray
    a = np.array([[1.0, 0.2], [0.1, 2.0]])
    change = np.array([[0.0, 1.0], [0.0, 0.0]])

    def f(t):
        varied = stx.dense(array(a) + t * array(change), stx.invertible)
        return stx.compute(stx.trace(stx.linalg.polar(varied) + stx.identity(2)))

    with stx.use_backend(name), jax.enable_x64():
        point, direction = array(np.array(0.5)), array(np.array(1.0))
        if torch:
            reverse = torch.func.grad(f)(point)
            _, forward = torch.func.jvp(f, (point,), (direction,))
        else:
            reverse = jax.grad(f)(point)
            _, forward = jax.jvp(f, (point,), (direction,))
        # For a positive-determinant 2x2 matrix the polar trace is
        # 2 tr(A) / hypot(tr(A), A[0,1] - A[1,0]).
        delta = a[0, 1] + 0.5 - a[1, 0]
        expected = -2 * np.trace(a) * delta / np.hypot(np.trace(a), delta) ** 3
        np.testing.assert_allclose(forward, expected, rtol=1e-9)
        np.testing.assert_allclose(reverse, expected, rtol=1e-9)
