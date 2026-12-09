"""Known-kernel constraints, moving gauges and homogeneous pencil residuals."""

from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import linalg

import structax as stx


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")
        array = torch.as_tensor
    else:
        array = jnp.asarray if name == "jax" else np.asarray
    with stx.use_backend(name), jax.enable_x64() if name == "jax" else nullcontext():
        yield name, array


def _laplacian():
    edges = np.eye(7)[:-1] - np.eye(7)[1:]
    edges = edges[[0, 1, 3, 4, 5]]
    a = edges.T @ edges
    n = np.zeros((7, 2))
    n[:3, 0], n[3:, 1] = 1 / np.sqrt(3), 0.5
    return a, n


@pytest.mark.parametrize("solver", [stx.CG, stx.MINRES, stx.GMRES])
def test_sparse_components(backend, solver):
    _, arr = backend
    a, n = _laplacian()
    rows, cols = np.nonzero(a)
    op = stx.sparse(arr(a[rows, cols]), arr(rows), arr(cols), a.shape, stx.positive_semidefinite)
    b = a @ np.arange(7.0) ** 2
    rhs = np.column_stack((b, n[:, 1], -2 * b))
    q = stx.compatible_solve(op, arr(rhs), kernel=stx.dense(arr(n)), method=solver(rtol=1e-11))
    plan = stx.plan(q, limits=stx.Limits(form=0))
    answer = plan(q, return_result=True)
    np.testing.assert_array_equal(
        answer.status, [stx.Status.OK, stx.Status.VIOLATED, stx.Status.OK]
    )
    assert np.isnan(np.asarray(answer.value)[:, 1]).all()
    np.testing.assert_allclose(
        np.asarray(answer.value)[:, [0, 2]], np.linalg.pinv(a) @ rhs[:, [0, 2]], atol=2e-11
    )


def test_matrix_free_iteration_budget(backend):
    _, arr = backend
    a, n = _laplacian()
    op = stx.linear(lambda x, mat: mat @ x, a.shape, np.float64, stx.hermitian, inputs=(arr(a),))
    q = stx.compatible_solve(
        op,
        arr(a @ np.arange(7.0) ** 2),
        kernel=stx.dense(arr(n)),
        method=stx.MINRES(rtol=1e-12, max_iterations=1, preconditioner=None),
    )
    assert (
        int(stx.compute(q, limits=stx.Limits(form=0), return_result=True).status)
        == stx.Status.NOT_CONVERGED
    )


def test_direct_status_and_scaling(backend):
    _, arr = backend
    n = np.eye(4)[:, :2]
    b = np.array([0.0, 0.0, 1.0, 3.0])
    for scale in (1e-70, 1.0, 1e70):
        a = np.diag([0.0, 0.0, -1.0, 2.0]) * scale

        def result(matrix, basis):
            return stx.compute(
                stx.compatible_solve(
                    stx.dense(arr(matrix), stx.hermitian),
                    arr(b * scale),
                    kernel=stx.dense(arr(basis)),
                ),
                return_result=True,
            )

        np.testing.assert_allclose(result(a, n).unwrap(), [0.0, 0.0, -1.0, 1.5])
        assert int(result(a, 1.2 * n).status) == stx.Status.VIOLATED
        assert int(result(a, np.eye(4)[:, 1:3]).status) == stx.Status.VIOLATED
        a[2, 2] = 1e-17 * scale
        assert int(result(a, n).status) == stx.Status.UNRESOLVED
    q = stx.compatible_solve(
        stx.diag(arr(np.arange(1.0, 5.0))), arr(b), kernel=stx.dense(arr(n[:, :0]))
    )
    np.testing.assert_allclose(stx.compute(q, return_result=True).unwrap(), b / np.arange(1.0, 5.0))


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("library", ["jax", "torch"])
@pytest.mark.parametrize("method", [None, stx.MINRES(rtol=1e-13)])
def test_moving_kernel_derivatives(library, complex_data, method):
    # A unitary orbit with changing nonzero eigenvalues and compatible loads.
    rng = np.random.default_rng(32)

    def draw(shape):
        x = rng.normal(size=shape)
        return x + 1j * rng.normal(size=shape) if complex_data else x

    h = draw((4, 4))
    h = h - h.conj().T
    d = np.diag([0.0, 0.0, -2.0, 4.0])
    dd = np.diag([0.0, 0.0, 1.0, -0.5])
    b, db, bar = (draw((4, 2)) for _ in range(3))
    b[:2], db[:2] = 0, 0

    def family(t):
        u = linalg.expm(h * t)
        return u @ (d + t * dd) @ u.conj().T, u[:, :2].copy(), u @ (b + t * db)

    inputs = family(0.0)
    dirs = (h @ d - d @ h + dd, h[:, :2].copy(), h @ b + db)

    def reference(t):
        a, _, rhs = family(t)
        return np.linalg.pinv(a) @ rhs

    step = 1e-5
    expected = (reference(step) - reference(-step)) / (2 * step)

    def run(a, n, b):
        q = stx.compatible_solve(stx.dense(a, stx.hermitian), b, kernel=stx.dense(n), method=method)
        return stx.compute(q, limits=stx.Limits(form=0) if method else stx.Limits())

    if library == "jax":
        with jax.enable_x64():
            xs, ds = tuple(map(jnp.asarray, inputs)), tuple(map(jnp.asarray, dirs))
            _, dx = jax.jit(lambda xs, ds: jax.jvp(run, xs, ds))(xs, ds)
            _, pull = jax.vjp(run, *xs)
            grads = pull(jnp.asarray(bar.conj()))
            paired = sum(np.sum(np.asarray(g) * v).real for g, v in zip(grads, dirs, strict=True))
    else:
        torch = pytest.importorskip("torch")
        with stx.use_backend("torch"):
            xs, ds = tuple(map(torch.as_tensor, inputs)), tuple(map(torch.as_tensor, dirs))
            _, dx = torch.func.jvp(run, xs, ds)
            _, pull = torch.func.vjp(run, *xs)
            grads = pull(torch.as_tensor(bar))
            paired = sum(
                np.vdot(np.asarray(g.resolve_conj()), v).real
                for g, v in zip(grads, dirs, strict=True)
            )
    np.testing.assert_allclose(dx, expected, rtol=2e-7, atol=1e-8)
    np.testing.assert_allclose(paired, np.vdot(bar, expected).real, rtol=2e-7, atol=1e-8)


@pytest.mark.parametrize("structure", ["diagonal", "banded", "sparse"])
def test_nonhermitian_metric(backend, structure):
    _, arr = backend
    n = 6
    d = np.arange(2.0, n + 2)
    side = np.full(n - 1, 0.3)
    m = np.diag(d)
    if structure == "diagonal":
        metric = stx.diag(arr(d), stx.positive_definite)
    else:
        m += np.diag(side, 1) + np.diag(side, -1)
        if structure == "banded":
            metric = stx.banded((arr(d), arr(side), arr(side)), (0, 1, -1), stx.positive_definite)
        else:
            rows, cols = np.nonzero(m)
            metric = stx.static_sparse(
                arr(m[rows, cols]), tuple(rows), tuple(cols), m.shape, stx.positive_definite
            )
    # The two largest eigenvalues in magnitude form a complex conjugate pair.
    core = np.diag(np.arange(1.0, n + 1))
    core[-2:, -2:] = [[3.0, -8.0], [7.0, 3.0]]
    core[0, -1] = 2.0
    a = m @ core
    q = stx.eigenpairs(stx.dense(arr(a)), metric=metric, k=2)
    plan = stx.plan(q, limits=stx.Limits(form=0))
    w, v = map(np.asarray, plan(q, return_result=True).unwrap())
    np.testing.assert_allclose(np.sort(w.imag), [-np.sqrt(56), np.sqrt(56)], atol=1e-11)
    np.testing.assert_allclose(a @ v, (m @ v) * w, atol=1e-11)
    np.testing.assert_allclose(np.sum(v.conj() * (m @ v), axis=0), 1, atol=1e-12)
    assert "cholesky" not in {ins.op for ins in plan._program.body}


def test_homogeneous_pencil(backend):
    name, arr = backend
    a = np.array([[1, 2j, 3], [0, 2, -1], [0, 1j, -2]], dtype=complex)
    b = np.diag([0.0, 1.0, 3.0])

    def run(a, b):
        pair = stx.dense(a), stx.dense(b)
        qz, eig = stx.compute(
            (stx.generalized_schur(*pair), stx.pencil_eigenpairs(*pair)), return_result=True
        )
        return qz.value, eig.value, qz.status, eig.status

    out, eig, sq, se = (jax.jit(run) if name == "jax" else run)(arr(a), arr(b))
    assert int(sq) == int(se) == stx.Status.OK
    s, t, q, z = map(np.asarray, out)
    for original, core in ((a, s), (b, t)):
        np.testing.assert_allclose(q @ core @ z.conj().T, original, atol=1e-12)
        np.testing.assert_array_equal(core, np.triu(core))
    for base in (q, z):
        np.testing.assert_allclose(base.conj().T @ base, np.eye(3), atol=1e-12)
    (alpha, beta), v = map(np.asarray, eig)
    finite = beta != 0
    assert sum(finite) == 2
    reference = linalg.eigvals(a, b)
    np.testing.assert_allclose(
        np.sort_complex(alpha[finite] / beta[finite]),
        np.sort_complex(reference[np.isfinite(reference)]),
    )
    np.testing.assert_allclose((a @ v) * beta, (b @ v) * alpha, atol=1e-12)


def test_indeterminate_pencil(backend):
    _, arr = backend
    op = stx.dense(arr(np.diag([1.0, 0.0])))
    assert (
        int(stx.compute(stx.pencil_eigenpairs(op, op), return_result=True).status)
        == stx.Status.UNRESOLVED
    )


def test_pencil_separate_scales(backend):
    _, arr = backend
    # The first two affine eigenvalues overflow double precision or are infinite.
    a = np.diag([1e240, 2e240, 0.0])
    b = np.diag([1e-240, 0.0, 3e-240])
    for build, limits in ((stx.dense, stx.Limits()), (stx.diag, stx.Limits(form=0))):
        data = (a, b) if build is stx.dense else (np.diag(a).copy(), np.diag(b).copy())
        pairs, v = stx.compute(
            stx.pencil_eigenpairs(*(build(arr(x)) for x in data)), limits=limits, return_result=True
        ).unwrap()
        alpha, beta = np.asarray(pairs)
        assert sum(beta == 0) == sum(alpha == 0) == 1
        assert np.all((alpha != 0) | (beta != 0))
        np.testing.assert_allclose(
            ((a / 1e240) @ np.asarray(v)) * (beta / 1e-240),
            ((b / 1e-240) @ np.asarray(v)) * (alpha / 1e240),
            atol=1e-12,
        )


def test_unresolved_common_null_direction(backend):
    _, arr = backend
    x = np.arange(1.0, 4.0)
    a = stx.dense(arr(np.outer(x, x)))
    assert (
        int(stx.compute(stx.pencil_eigenpairs(a, a), return_result=True).status)
        == stx.Status.UNRESOLVED
    )
    bad = stx.dense(arr(np.diag([1.0, np.nan, 0.0])))
    assert (
        int(stx.compute(stx.generalized_schur(bad, a), return_result=True).status)
        == stx.Status.UNRESOLVED
    )


def test_empty_pencils(backend):
    _, arr = backend
    a = stx.dense(arr(np.empty((0, 0))))
    b = stx.assume(a, stx.positive_definite)
    for query, shapes in (
        (stx.eigenpairs(a, metric=b), ((0,), (0, 0))),
        (stx.generalized_schur(a, b), ((0, 0),) * 4),
        (stx.pencil_eigenpairs(a, b), ((2, 0), (0, 0))),
    ):
        assert (
            tuple(tuple(x.shape) for x in stx.compute(query, return_result=True).unwrap()) == shapes
        )


def test_metric_hermitian_promise(backend):
    _, arr = backend
    # The false entry is outside the selected invariant subspace.
    metric = stx.dense(arr(np.array([[1.0, 2.0], [0.0, 1.0]])), stx.positive_definite)
    a = stx.dense(arr(np.array([[3.0, 1.0], [0.0, 1.0]])))
    assert (
        int(stx.compute(stx.eigenpairs(a, metric=metric, k=1), return_result=True).status)
        == stx.Status.VIOLATED
    )


def test_diagonal_schur_and_compatible_solve_without_formation(backend):
    _, array = backend
    strict = stx.Limits(form=0, column_loops=0)
    a = stx.diag(array(np.array([0.0, 2.0, -3.0])), stx.hermitian)
    b = stx.diag(array(np.array([1.0, 0.0, 3.0])))
    s, t, q, z = map(
        np.asarray,
        stx.compute(stx.generalized_schur(a, b), limits=strict, return_result=True).unwrap(),
    )
    np.testing.assert_allclose(q @ s @ z.conj().T, np.diag([0.0, 2.0, -3.0]))
    np.testing.assert_allclose(q @ t @ z.conj().T, np.diag([1.0, 0.0, 3.0]))
    basis = stx.dense(array(np.eye(3)[:, :1].copy()))
    solution = stx.compute(
        stx.compatible_solve(a, array(np.array([0.0, 4.0, 6.0])), kernel=basis),
        limits=strict,
        return_result=True,
    )
    np.testing.assert_allclose(solution.unwrap(), [0.0, 2.0, -2.0])


def test_direct_optional_residual_preserves_rhs_compatibility(backend, monkeypatch):
    from structax import checks

    _, arr = backend
    a = stx.diag(arr(np.array([0, 2, 3], np.float32)), stx.hermitian)
    n = stx.dense(arr(np.array([[1], [0], [0]], np.float32)))
    b = arr(np.array([[0, 1], [4, 4], [6, 6]], np.float32))
    query = stx.compatible_solve(a, b, kernel=n)

    def unexpected_residual(*args):
        pytest.fail("a direct unchecked solve requested its optional backward error")

    monkeypatch.setattr(checks, "backward_error", unexpected_residual)
    result = stx.compute(query, check=False, return_result=True)
    np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.VIOLATED])
    np.testing.assert_allclose(result.value[:, 0], [0, 2, 2])
