"""Wave 1 scalar closures: values, planner complexity, guards and differentiation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax.operators import Inverse
from structax.rules.core import infer
from structax.structures.sparse_direct.analysis import SparseTriangular


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def convert(x):
            return torch.from_numpy(np.asarray(x))
    else:
        convert = jnp.asarray if name == "jax" else np.asarray
    with sx.use_backend(name):
        yield convert


def value(query, expected, *, limits=0):
    p = sx.plan(query, limits=sx.Limits(form=limits))
    result = p(query)
    assert result.ok, result
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=2e-10, atol=2e-10)
    return p


def no_columns(p):
    assert "diagonal_by_columns" not in {r.name for r in p.rules_used}
    assert all(i.op != "map" for i in p.program.body)


@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
@pytest.mark.parametrize("n", [0, 1, 5])
def test_diagonal_inverse(backend, orientation, n):
    d = np.arange(1.0, n + 1) + 0.3j
    a = sx.diag(backend(d))
    a = {"plain": a, "transpose": a.T, "adjoint": a.H, "conjugate": a.H.T}[orientation]
    expected = np.conj(d) if orientation in ("adjoint", "conjugate") else d
    no_columns(value(sx.diagonal(sx.inv(a)), 1 / expected))
    no_columns(value(sx.diagonal(sx.inv(a), 1), np.zeros(max(0, n - 1))))
    no_columns(value(sx.diagonal(Inverse(a @ a)), 1 / expected**2))
    no_columns(value(sx.diagonal(sx.inv(sx.kron(a, a))), np.kron(1 / expected, 1 / expected)))


@pytest.mark.parametrize(
    "entries,properties,status",
    [
        ([1.0, 0.0], (), sx.Status.UNRESOLVED),
        ([1.0, np.inf], (), sx.Status.UNRESOLVED),
        ([1.0, -1.0], (sx.positive_definite,), sx.Status.VIOLATED),
        ([1.0, 0.0], (sx.positive_definite,), sx.Status.VIOLATED),
    ],
)
def test_inverse_guards(backend, entries, properties, status):
    a = sx.diag(backend(entries), *properties)
    for offset in (0, 1):
        result = sx.compute(sx.diagonal(sx.inv(a), offset))
        assert result.status == status


@pytest.mark.parametrize("family", ["dense", "unit", "banded", "semiseparable", "sparse", "lti"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_triangle_inverse(backend, family, adjoint):
    d = np.arange(2.0, 6.0) + 0.2j
    n = len(d)
    if family in ("dense", "unit"):
        a = sx.triangular(backend(np.diag(d) + np.diag(np.ones(3), -1)), unit=family == "unit")
        if family == "unit":
            d = np.ones(n)
    elif family == "banded":
        a = sx.banded((backend(d), backend(np.ones(3))), (0, -1))
    elif family == "semiseparable":
        a = sx.semiseparable_triangular(
            backend(d), backend(np.ones((n, 1))), backend(np.ones((n, 1)))
        )
    elif family == "sparse":
        a = SparseTriangular(backend(d), tuple(range(n)), tuple(range(n)), (n, n))
    else:
        a = sx.lti_ssm(
            sx.diag(backend(np.array([0.3]))),
            backend(np.array([1.0])),
            backend(np.array([2.0])),
            length=n,
            d=backend(np.array(0.5)),
        )
        d = np.full(n, 2.5)
    if adjoint:
        a, d = a.H, d.conj()
    no_columns(value(sx.diagonal(sx.inv(a)), 1 / d))


def test_thin_and_outer_products(backend):
    rng = np.random.default_rng(2)
    u = rng.normal(size=(9, 2)) + 1j * rng.normal(size=(9, 2))
    v = rng.normal(size=(2, 9)) + 1j * rng.normal(size=(2, 9))
    d = np.arange(1.0, 10.0)
    a = sx.dense(backend(u)) @ sx.dense(backend(v))
    no_columns(value(sx.diagonal(a), np.diag(u @ v)))
    D = sx.diag(backend(d))
    no_columns(value(sx.diagonal(sx.inv(D) @ a @ D), np.diag(u @ v)))
    m = np.array([[2.0, 0.1], [0.1, 3.0]])
    a = (
        sx.inv(D)
        @ sx.dense(backend(u))
        @ sx.inv(sx.dense(backend(m), sx.positive_definite))
        @ sx.dense(backend(u)).H
        @ sx.inv(D)
    )
    no_columns(value(sx.diagonal(a), np.diag(u @ np.linalg.solve(m, u.conj().T)) / d**2))


@pytest.mark.parametrize("family", ["circulant", "toeplitz", "kron_sum"])
def test_spectral_closures(backend, family):
    if family == "circulant":
        a = sx.circulant(backend(np.array([4.0, 0.2, 0.1, 0.2])))
    elif family == "toeplitz":
        a = sx.tridiagonal_toeplitz(5, backend(np.array(3.0)), backend(np.array(-0.2)))
    else:
        x = sx.tridiagonal_toeplitz(3, backend(np.array(3.0)), backend(np.array(-0.2)))
        a = sx.kron_sum(x, x)
    matrix = np.asarray(sx.to_dense(a))
    no_columns(value(sx.trace(sx.inv(a)), np.trace(np.linalg.inv(matrix))))
    no_columns(value(sx.svdvals(a), np.linalg.svd(matrix, compute_uv=False)))
    if family == "circulant":
        no_columns(value(sx.diagonal(sx.inv(a)), np.diag(np.linalg.inv(matrix))))


@pytest.mark.parametrize("adjoint", [False, True])
def test_permutation(backend, adjoint):
    p = sx.permutation(backend(np.array([2, 0, 1])))
    if adjoint:
        p = p.H
    a = sx.diag(backend(np.array([2.0, 3.0, 4.0])))
    q = sx.diagonal(p @ sx.inv(a) @ p.H)
    no_columns(value(q, np.asarray(p.matvec(backend(np.array([0.5, 1 / 3, 0.25]))))))


def test_congruence_and_banded_gram(backend):
    b = sx.banded((backend(np.full(5, 2.0)), backend(np.full(4, 0.2))), (0, -1))
    d = sx.diag(backend(np.arange(1.0, 6.0)), sx.positive_definite)
    B = np.diag(np.full(5, 2.0)) + np.diag(np.full(4, 0.2), -1)
    value(sx.logdet(b.H @ d @ b), np.linalg.slogdet(B.T @ np.diag(np.arange(1.0, 6.0)) @ B)[1])
    rhs = backend(np.ones(5))
    value(
        sx.solve(b.H @ b + d, rhs),
        np.linalg.solve(B.T @ B + np.diag(np.arange(1.0, 6.0)), np.ones(5)),
    )
    a = sx.inv(b.H @ b) + sx.inv(d)
    target = np.linalg.inv(B.T @ B) + np.diag(1 / np.arange(1.0, 6.0))
    value(sx.solve(a, rhs), np.linalg.solve(target, np.ones(5)))
    value(sx.logdet(a), np.linalg.slogdet(target)[1])


def test_recursive_block(backend):
    blocks = np.array([[4.0, 0.2, 0.3], [0.2, 3.0, 0.1], [0.3, 0.1, 2.0]])
    a = sx.block([[sx.diag(backend(np.full(2, x))) for x in row] for row in blocks])
    value(sx.solve(a, backend(np.ones(6))), np.linalg.solve(np.kron(blocks, np.eye(2)), np.ones(6)))


def test_hadamard(backend):
    rng = np.random.default_rng(3)
    u, v, p, q = [rng.normal(size=(7, 2)) + 1j * rng.normal(size=(7, 2)) for _ in range(4)]
    left, right = sx.low_rank(backend(u), backend(v)), sx.low_rank(backend(p), backend(q))
    expected = (u @ v.conj().T) * (p @ q.conj().T)
    no_columns(
        value(sx.apply(sx.hadamard(left, right), backend(np.ones(7))), expected @ np.ones(7))
    )
    a = sx.banded((backend(np.ones(7) * 2), backend(np.ones(6))), (0, 1))
    A = np.diag(np.ones(7) * 2) + np.diag(np.ones(6), 1)
    no_columns(
        value(
            sx.apply(sx.hadamard(a, left), backend(np.ones(7))), (A * (u @ v.conj().T)) @ np.ones(7)
        )
    )


def test_gems_and_builders(backend):
    d = np.array([1.0, 2.0, 3.0])
    a = sx.diag(backend(d), sx.positive_definite)
    value(sx.logdet(2 * a), np.log(2 * d).sum())
    value(sx.logdet(sx.exp(a)), d.sum())
    value(sx.logdet(sx.power(a, 0.3)), 0.3 * np.log(d).sum())
    for f in (sx.exp, sx.cosh, sx.sqrt, sx.inv_sqrt, lambda a: sx.power(a, -0.5)):
        assert sx.positive_definite in infer(f(a), sx.rules.default_rules)
    column, row = backend(np.array([1.0, 2.0, 3.0])), backend(np.array([3.0, 4.0, 5.0]))
    value(sx.apply(sx.hankel(column, row), backend(np.ones(3))), np.array([6.0, 9.0, 12.0]))
    mu, lam, w, v = map(backend, ([1.0, 2.0, 3.0], [4.0, 5.0], [2.0, 4.0, 8.0], [3.0, 7.0]))
    expected = (np.asarray(w)[:, None] - np.asarray(v)) / (
        np.asarray(mu)[:, None] - np.asarray(lam)
    )
    value(sx.apply(sx.loewner(mu, lam, w, v), backend(np.ones(2))), expected @ np.ones(2))


def test_gp_nll_has_no_column_maps_and_exact_ad():
    d = jnp.arange(1.0, 17.0)
    u = jnp.sin(jnp.arange(32.0).reshape(16, 2))
    y = jnp.cos(d)

    def queries(d, u):
        k = sx.diag(d, sx.positive_definite) + sx.low_rank(u)
        return sx.quad(sx.inv(k), y), sx.logdet(k)

    p = sx.plan(queries(d, u))
    for program in (p.program, p.reverse.scalar_program):
        assert all(i.op != "map" for i in program.body)

    def actual(d, u):
        q, det = p(queries(d, u))
        return q.value + det.value

    def expected(d, u):
        k = jnp.diag(d) + u @ u.T
        return y @ jnp.linalg.solve(k, y) + jnp.linalg.slogdet(k)[1]

    for x, z in zip(
        jax.grad(actual, argnums=(0, 1))(d, u),
        jax.grad(expected, argnums=(0, 1))(d, u),
        strict=True,
    ):
        np.testing.assert_allclose(x, z, rtol=1e-10, atol=1e-10)
    directions = (jnp.ones_like(d), jnp.ones_like(u))
    np.testing.assert_allclose(
        jax.jvp(actual, (d, u), directions)[1], jax.jvp(expected, (d, u), directions)[1], rtol=1e-10
    )


def test_torch_gp_nll_forward_and_reverse():
    torch = pytest.importorskip("torch")
    d = torch.arange(1.0, 9.0, dtype=torch.float64, requires_grad=True)
    u = torch.sin(torch.arange(16.0, dtype=torch.float64).reshape(8, 2)).requires_grad_()
    y = torch.cos(d.detach())

    def actual(d, u):
        k = sx.diag(d, sx.positive_definite) + sx.low_rank(u)
        q, det = sx.compute((sx.quad(sx.inv(k), y), sx.logdet(k)))
        return q.value + det.value

    def expected(d, u):
        k = torch.diag(d) + u @ u.T
        return y @ torch.linalg.solve(k, y) + torch.linalg.slogdet(k)[1]

    expected_grads = torch.autograd.grad(expected(d, u), (d, u))
    actual_grads = torch.autograd.grad(actual(d, u), (d, u))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
    directions = (torch.ones_like(d), torch.ones_like(u))
    torch.testing.assert_close(
        torch.func.jvp(actual, (d.detach(), u.detach()), directions)[1],
        torch.func.jvp(expected, (d.detach(), u.detach()), directions)[1],
    )


@pytest.mark.parametrize("exponent", [-3, 0, 2, 3])
def test_integer_power_determinant(backend, exponent):
    d = np.array([2.0 + 0.3j, -3.0 + 0.2j])
    query = sx.slogdet(sx.power(sx.diag(backend(d)), exponent))
    result = sx.compute(query)
    assert result.ok
    expected = np.linalg.slogdet(np.diag(d**exponent))
    for a, b in zip(result.value, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_banded_products_boundaries(backend, orientation):
    n = 6
    a = sx.banded((backend(np.arange(1.0, n + 1) + 0.2j), backend(np.ones(n - 2))), (0, 2))
    a = {"plain": a, "transpose": a.T, "adjoint": a.H, "conjugate": a.H.T}[orientation]
    b = sx.banded((backend(np.full(n, 3.0)), backend(np.full(n - 1, 0.3j))), (0, -1))
    A, B = np.asarray(sx.to_dense(a)), np.asarray(sx.to_dense(b))
    target = A @ B + np.eye(n)
    query = sx.solve(a @ b + sx.identity(n), backend(np.ones(n)))
    value(query, np.linalg.solve(target, np.ones(n)))


def test_hadamard_promises_remain_on_outer_expression(backend):
    from structax.operators import BlockDiagonal, Kronecker

    d = sx.diag(backend(np.array([1.0, 2.0])))
    for combine, kind in ((sx.kron, Kronecker), (sx.block_diag, BlockDiagonal)):
        left = sx.assume(combine(d, d), sx.positive_definite)
        right = sx.assume(combine(d, d), sx.positive_definite)
        result = sx.hadamard(left, right)
        assert isinstance(result, kind)
        assert sx.positive_definite in result.properties
        parts = result.factors if isinstance(result, Kronecker) else result.blocks
        assert all(not part.properties for part in parts)
        expected = np.asarray(sx.to_dense(left)) * np.asarray(sx.to_dense(right))
        value(sx.apply(result, backend(np.ones(4))), expected @ np.ones(4))


def test_scaled_solve_shares_factorization_and_dynamic_weight_guards(backend):
    a = sx.dense(backend(np.array([[2.0, 0.2], [0.2, 3.0]])), sx.positive_definite)
    rhs = backend(np.ones(2))
    queries = sx.solve(a, rhs), sx.solve(2 * a, rhs)
    p = sx.plan(queries)
    assert sum(i.op == "cholesky" for i in p.program.body) == 1
    first, second = p(queries)
    np.testing.assert_allclose(first.value, 2 * np.asarray(second.value))
    for weight in (0.0, np.inf, np.nan):
        query = sx.solve(backend(np.array(weight)) * a, rhs)
        assert sx.compute(query).status != sx.Status.OK


@pytest.mark.parametrize("bad", [1e-30, 0.0, np.inf])
def test_triangular_pivot_checks(backend, bad):
    a = sx.triangular(backend(np.array([[2.0, 0.0], [1.0, bad]])))
    sparse = SparseTriangular(backend(np.array([2.0, 1.0, bad])), (0, 1, 1), (0, 0, 1), (2, 2))
    for operator in (a, sparse):
        result = sx.compute(sx.diagonal(sx.inv(operator)))
        assert result.status != sx.Status.OK


@pytest.mark.parametrize("shape", [(2, 4), (4, 2), (3, 3)])
def test_rectangular_hankel_and_complex_loewner(backend, shape):
    m, n = shape
    c = np.arange(m) + 0.3j
    r = 1 + np.arange(n) + 0.5j
    entries = np.concatenate((c, r[1:]))
    expected = entries[np.arange(m)[:, None] + np.arange(n)]
    h = sx.hankel(backend(c), backend(r))
    value(sx.apply(h, backend(np.ones(n))), expected @ np.ones(n))
    mu = np.arange(m) + 1j
    lam = np.arange(n) + 2j
    w = np.arange(m) * 0.2j
    v = np.arange(n) - 0.5j
    expected = (w[:, None] - v) / (mu[:, None] - lam)
    a = sx.loewner(*map(backend, (mu, lam, w, v)))
    value(sx.apply(a, backend(np.ones(n))), expected @ np.ones(n))


def test_recursive_block_with_structural_zeros(backend):
    d = sx.diag(backend(np.array([2.0, 3.0])))
    a = sx.block([[d, None, None], [None, d, None], [None, None, d]])
    value(sx.solve(a, backend(np.ones(6))), np.tile([0.5, 1 / 3], 3))


@pytest.mark.parametrize("shape", [(3, 5), (5, 3)])
def test_rectangular_outer_diagonals(backend, shape):
    m, n = shape
    a = np.arange(m * n).reshape(m, n) + 0.2j
    left, right = np.arange(1.0, m + 1), np.arange(1.0, n + 1)
    operator = sx.diag(backend(left)) @ sx.dense(backend(a)) @ sx.diag(backend(right))
    no_columns(value(sx.diagonal(operator), np.diag(left[:, None] * a * right)))


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_unitary_eigen_singular_values_retain_derivative_bases(name):
    entries = np.array([4.0 + 0.1j, 0.2 + 0.3j, 0.1 - 0.1j])
    direction = np.array([0.1 + 0.2j, -0.1j, 0.2 - 0.1j])

    def actual(c):
        return sx.compute(sx.svdvals(sx.circulant(c)), limits=sx.Limits(form=0)).value

    if name == "jax":
        c, dc = jnp.asarray(entries), jnp.asarray(direction)

        def expected(c):
            return jnp.sort(jnp.abs(jnp.fft.fft(c)))[::-1]

        np.testing.assert_allclose(
            jax.jvp(actual, (c,), (dc,))[1],
            jax.jvp(expected, (c,), (dc,))[1],
            rtol=1e-10,
            atol=1e-12,
        )
        seed = jnp.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(
            jax.vjp(actual, c)[1](seed)[0], jax.vjp(expected, c)[1](seed)[0], rtol=1e-10
        )
    else:
        torch = pytest.importorskip("torch")
        c = torch.from_numpy(entries).requires_grad_()
        dc = torch.from_numpy(direction)

        def expected(c):
            return torch.sort(torch.abs(torch.fft.fft(c)), descending=True).values

        torch.testing.assert_close(
            torch.func.jvp(actual, (c.detach(),), (dc,))[1],
            torch.func.jvp(expected, (c.detach(),), (dc,))[1],
        )
        seed = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        torch.testing.assert_close(
            torch.autograd.grad(actual(c), c, seed)[0],
            torch.autograd.grad(expected(c), c, seed)[0],
        )
