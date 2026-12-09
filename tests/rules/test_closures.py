"""Wave 1 scalar closures: values, planner complexity, guards and differentiation."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.operators import Inverse
from structax.rules.core import infer
from structax.structures.sparse_direct.analysis import SparseTriangular


@pytest.fixture(autouse=False)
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
    with stx.use_backend(name):
        yield convert


def value(query, expected, *, limits=0):
    p = stx.plan(query, limits=stx.Limits(form=limits))
    result = p(query, return_result=True)
    assert result.ok, result
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=2e-10, atol=2e-10)
    return p


def no_columns(p):
    assert "diagonal_by_columns" not in {r.name for r in p.rules_used}
    assert all(i.op != "map" for i in p._program.body)


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
@pytest.mark.parametrize("n", [0, 1, 5])
def test_diagonal_inverse(backend, orientation, n):
    d = np.arange(1.0, n + 1) + 0.3j
    a = stx.diag(backend(d))
    a = {"plain": a, "transpose": a.T, "adjoint": a.H, "conjugate": a.H.T}[orientation]
    expected = np.conj(d) if orientation in ("adjoint", "conjugate") else d
    no_columns(value(stx.diagonal(stx.inv(a)), 1 / expected))
    no_columns(value(stx.diagonal(stx.inv(a), 1), np.zeros(max(0, n - 1))))
    no_columns(value(stx.diagonal(Inverse(a @ a)), 1 / expected**2))
    no_columns(value(stx.diagonal(stx.inv(stx.kron(a, a))), np.kron(1 / expected, 1 / expected)))


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize(
    "entries,properties,status",
    [
        ([1.0, 0.0], (), stx.Status.UNRESOLVED),
        ([1.0, np.inf], (), stx.Status.UNRESOLVED),
        ([1.0, -1.0], (stx.positive_definite,), stx.Status.VIOLATED),
        ([1.0, 0.0], (stx.positive_definite,), stx.Status.VIOLATED),
    ],
)
def test_inverse_guards(backend, entries, properties, status):
    a = stx.diag(backend(entries), *properties)
    for offset in (0, 1):
        result = stx.compute(stx.diagonal(stx.inv(a), offset), return_result=True)
        assert result.status == status


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("family", ["dense", "unit", "banded", "semiseparable", "sparse", "lti"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_triangle_inverse(backend, family, adjoint):
    d = np.arange(2.0, 6.0) + 0.2j
    n = len(d)
    if family in ("dense", "unit"):
        a = stx.triangular(backend(np.diag(d) + np.diag(np.ones(3), -1)), unit=family == "unit")
        if family == "unit":
            d = np.ones(n)
    elif family == "banded":
        a = stx.banded((backend(d), backend(np.ones(3))), (0, -1))
    elif family == "semiseparable":
        a = stx.semiseparable_triangular(
            backend(d), backend(np.ones((n, 1))), backend(np.ones((n, 1)))
        )
    elif family == "sparse":
        a = SparseTriangular(backend(d), tuple(range(n)), tuple(range(n)), (n, n))
    else:
        a = stx.lti_ssm(
            stx.diag(backend(np.array([0.3]))),
            backend(np.array([1.0])),
            backend(np.array([2.0])),
            length=n,
            d=backend(np.array(0.5)),
        )
        d = np.full(n, 2.5)
    if adjoint:
        a, d = a.H, d.conj()
    no_columns(value(stx.diagonal(stx.inv(a)), 1 / d))


@pytest.mark.usefixtures("precision")
def test_thin_and_outer_products(backend):
    rng = np.random.default_rng(2)
    u = rng.normal(size=(9, 2)) + 1j * rng.normal(size=(9, 2))
    v = rng.normal(size=(2, 9)) + 1j * rng.normal(size=(2, 9))
    d = np.arange(1.0, 10.0)
    a = stx.dense(backend(u)) @ stx.dense(backend(v))
    no_columns(value(stx.diagonal(a), np.diag(u @ v)))
    D = stx.diag(backend(d))
    no_columns(value(stx.diagonal(stx.inv(D) @ a @ D), np.diag(u @ v)))
    m = np.array([[2.0, 0.1], [0.1, 3.0]])
    a = (
        stx.inv(D)
        @ stx.dense(backend(u))
        @ stx.inv(stx.dense(backend(m), stx.positive_definite))
        @ stx.dense(backend(u)).H
        @ stx.inv(D)
    )
    no_columns(value(stx.diagonal(a), np.diag(u @ np.linalg.solve(m, u.conj().T)) / d**2))


@pytest.mark.slow
@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("family", ["circulant", "toeplitz", "kron_sum"])
def test_spectral_closures(backend, family):
    if family == "circulant":
        a = stx.circulant(backend(np.array([4.0, 0.2, 0.1, 0.2])))
    elif family == "toeplitz":
        a = stx.tridiagonal_toeplitz(5, backend(np.array(3.0)), backend(np.array(-0.2)))
    else:
        x = stx.tridiagonal_toeplitz(3, backend(np.array(3.0)), backend(np.array(-0.2)))
        a = stx.kron_sum(x, x)
    matrix = np.asarray(stx.to_dense(a))
    no_columns(value(stx.trace(stx.inv(a)), np.trace(np.linalg.inv(matrix))))
    no_columns(value(stx.svdvals(a), np.linalg.svd(matrix, compute_uv=False)))
    if family == "circulant":
        no_columns(value(stx.diagonal(stx.inv(a)), np.diag(np.linalg.inv(matrix))))


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("adjoint", [False, True])
def test_permutation(backend, adjoint):
    p = stx.permutation(backend(np.array([2, 0, 1])))
    if adjoint:
        p = p.H
    a = stx.diag(backend(np.array([2.0, 3.0, 4.0])))
    q = stx.diagonal(p @ stx.inv(a) @ p.H)
    no_columns(value(q, np.asarray(p.matvec(backend(np.array([0.5, 1 / 3, 0.25]))))))


@pytest.mark.usefixtures("precision")
def test_congruence_and_banded_gram(backend):
    b = stx.banded((backend(np.full(5, 2.0)), backend(np.full(4, 0.2))), (0, -1))
    d = stx.diag(backend(np.arange(1.0, 6.0)), stx.positive_definite)
    B = np.diag(np.full(5, 2.0)) + np.diag(np.full(4, 0.2), -1)
    value(stx.logdet(b.H @ d @ b), np.linalg.slogdet(B.T @ np.diag(np.arange(1.0, 6.0)) @ B)[1])
    rhs = backend(np.ones(5))
    value(
        stx.solve(b.H @ b + d, rhs),
        np.linalg.solve(B.T @ B + np.diag(np.arange(1.0, 6.0)), np.ones(5)),
    )
    a = stx.inv(b.H @ b) + stx.inv(d)
    target = np.linalg.inv(B.T @ B) + np.diag(1 / np.arange(1.0, 6.0))
    value(stx.solve(a, rhs), np.linalg.solve(target, np.ones(5)))
    value(stx.logdet(a), np.linalg.slogdet(target)[1])


@pytest.mark.usefixtures("precision")
def test_recursive_block(backend):
    blocks = np.array([[4.0, 0.2, 0.3], [0.2, 3.0, 0.1], [0.3, 0.1, 2.0]])
    a = stx.block([[stx.diag(backend(np.full(2, x))) for x in row] for row in blocks])
    value(
        stx.solve(a, backend(np.ones(6))), np.linalg.solve(np.kron(blocks, np.eye(2)), np.ones(6))
    )


@pytest.mark.usefixtures("precision")
def test_hadamard(backend):
    rng = np.random.default_rng(3)
    u, v, p, q = [rng.normal(size=(7, 2)) + 1j * rng.normal(size=(7, 2)) for _ in range(4)]
    left, right = stx.low_rank(backend(u), backend(v)), stx.low_rank(backend(p), backend(q))
    expected = (u @ v.conj().T) * (p @ q.conj().T)
    no_columns(
        value(stx.apply(stx.hadamard(left, right), backend(np.ones(7))), expected @ np.ones(7))
    )
    a = stx.banded((backend(np.ones(7) * 2), backend(np.ones(6))), (0, 1))
    A = np.diag(np.ones(7) * 2) + np.diag(np.ones(6), 1)
    no_columns(
        value(
            stx.apply(stx.hadamard(a, left), backend(np.ones(7))),
            (A * (u @ v.conj().T)) @ np.ones(7),
        )
    )


@pytest.mark.usefixtures("precision")
def test_gems_and_builders(backend):
    d = np.array([1.0, 2.0, 3.0])
    a = stx.diag(backend(d), stx.positive_definite)
    value(stx.logdet(2 * a), np.log(2 * d).sum())
    value(stx.logdet(stx.exp(a)), d.sum())
    value(stx.logdet(stx.power(a, 0.3)), 0.3 * np.log(d).sum())
    for f in (stx.exp, stx.cosh, stx.sqrt, stx.inv_sqrt, lambda a: stx.power(a, -0.5)):
        assert stx.positive_definite in infer(f(a), stx.rules.default_rules)
    column, row = backend(np.array([1.0, 2.0, 3.0])), backend(np.array([3.0, 4.0, 5.0]))
    value(stx.apply(stx.hankel(column, row=row), backend(np.ones(3))), np.array([6.0, 9.0, 12.0]))
    mu, lam, w, v = map(backend, ([1.0, 2.0, 3.0], [4.0, 5.0], [2.0, 4.0, 8.0], [3.0, 7.0]))
    expected = (np.asarray(w)[:, None] - np.asarray(v)) / (
        np.asarray(mu)[:, None] - np.asarray(lam)
    )
    value(stx.apply(stx.loewner(mu, lam, w, v), backend(np.ones(2))), expected @ np.ones(2))


@pytest.mark.usefixtures("precision")
def test_gp_nll_has_no_column_maps_and_exact_ad():
    d = jnp.arange(1.0, 17.0)
    u = jnp.sin(jnp.arange(32.0).reshape(16, 2))
    y = jnp.cos(d)

    def queries(d, u):
        k = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        return stx.quad(stx.inv(k), y), stx.logdet(k)

    p = stx.plan(queries(d, u))
    for program in (p._program, p.reverse.scalar_program):
        assert all(i.op != "map" for i in program.body)

    def actual(d, u):
        q, det = p(queries(d, u))
        return q + det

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


@pytest.mark.usefixtures("precision")
def test_torch_gp_nll_forward_and_reverse():
    torch = pytest.importorskip("torch")
    d = torch.arange(1.0, 9.0, dtype=torch.float64, requires_grad=True)
    u = torch.sin(torch.arange(16.0, dtype=torch.float64).reshape(8, 2)).requires_grad_()
    y = torch.cos(d.detach())

    def actual(d, u):
        k = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        q, det = stx.compute((stx.quad(stx.inv(k), y), stx.logdet(k)))
        return q + det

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


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("exponent", [-3, 0, 2, 3])
def test_integer_power_determinant(backend, exponent):
    d = np.array([2.0 + 0.3j, -3.0 + 0.2j])
    query = stx.slogdet(stx.power(stx.diag(backend(d)), exponent))
    result = stx.compute(query, return_result=True)
    assert result.ok
    expected = np.linalg.slogdet(np.diag(d**exponent))
    for a, b in zip(result.value, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_banded_products_boundaries(backend, orientation):
    n = 6
    a = stx.banded((backend(np.arange(1.0, n + 1) + 0.2j), backend(np.ones(n - 2))), (0, 2))
    a = {"plain": a, "transpose": a.T, "adjoint": a.H, "conjugate": a.H.T}[orientation]
    b = stx.banded((backend(np.full(n, 3.0)), backend(np.full(n - 1, 0.3j))), (0, -1))
    A, B = np.asarray(stx.to_dense(a)), np.asarray(stx.to_dense(b))
    target = A @ B + np.eye(n)
    query = stx.solve(a @ b + stx.identity(n), backend(np.ones(n)))
    value(query, np.linalg.solve(target, np.ones(n)))


@pytest.mark.usefixtures("precision")
def test_hadamard_promises_remain_on_outer_expression(backend):
    from structax.operators import BlockDiagonal, Kronecker

    d = stx.diag(backend(np.array([1.0, 2.0])))
    for combine, kind in ((stx.kron, Kronecker), (stx.block_diag, BlockDiagonal)):
        left = stx.assume(combine(d, d), stx.positive_definite)
        right = stx.assume(combine(d, d), stx.positive_definite)
        result = stx.hadamard(left, right)
        assert isinstance(result, kind)
        assert stx.positive_definite in result.properties
        parts = result.factors if isinstance(result, Kronecker) else result.blocks
        assert all(not part.properties for part in parts)
        expected = np.asarray(stx.to_dense(left)) * np.asarray(stx.to_dense(right))
        value(stx.apply(result, backend(np.ones(4))), expected @ np.ones(4))


@pytest.mark.usefixtures("precision")
def test_scaled_solve_shares_factorization_and_dynamic_weight_guards(backend):
    a = stx.dense(backend(np.array([[2.0, 0.2], [0.2, 3.0]])), stx.positive_definite)
    rhs = backend(np.ones(2))
    queries = stx.solve(a, rhs), stx.solve(2 * a, rhs)
    p = stx.plan(queries)
    assert sum(i.op == "cholesky" for i in p._program.body) == 1
    first, second = p(queries)
    np.testing.assert_allclose(first, 2 * np.asarray(second))
    for weight in (0.0, np.inf, np.nan):
        query = stx.solve(backend(np.array(weight)) * a, rhs)
        assert stx.compute(query, return_result=True).status != stx.Status.OK


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("bad", [1e-30, 0.0, np.inf])
def test_triangular_pivot_checks(backend, bad):
    a = stx.triangular(backend(np.array([[2.0, 0.0], [1.0, bad]])))
    sparse = SparseTriangular(backend(np.array([2.0, 1.0, bad])), (0, 1, 1), (0, 0, 1), (2, 2))
    for operator in (a, sparse):
        result = stx.compute(stx.diagonal(stx.inv(operator)), return_result=True)
        assert result.status != stx.Status.OK


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("shape", [(2, 4), (4, 2), (3, 3)])
def test_rectangular_hankel_and_complex_loewner(backend, shape):
    m, n = shape
    c = np.arange(m) + 0.3j
    r = 1 + np.arange(n) + 0.5j
    entries = np.concatenate((c, r[1:]))
    expected = entries[np.arange(m)[:, None] + np.arange(n)]
    h = stx.hankel(backend(c), row=backend(r))
    value(stx.apply(h, backend(np.ones(n))), expected @ np.ones(n))
    mu = np.arange(m) + 1j
    lam = np.arange(n) + 2j
    w = np.arange(m) * 0.2j
    v = np.arange(n) - 0.5j
    expected = (w[:, None] - v) / (mu[:, None] - lam)
    a = stx.loewner(*map(backend, (mu, lam, w, v)))
    value(stx.apply(a, backend(np.ones(n))), expected @ np.ones(n))


@pytest.mark.usefixtures("precision")
def test_recursive_block_with_structural_zeros(backend):
    d = stx.diag(backend(np.array([2.0, 3.0])))
    a = stx.block([[d, None, None], [None, d, None], [None, None, d]])
    value(stx.solve(a, backend(np.ones(6))), np.tile([0.5, 1 / 3], 3))


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("shape", [(3, 5), (5, 3)])
def test_rectangular_outer_diagonals(backend, shape):
    m, n = shape
    a = np.arange(m * n).reshape(m, n) + 0.2j
    left, right = np.arange(1.0, m + 1), np.arange(1.0, n + 1)
    operator = stx.diag(backend(left)) @ stx.dense(backend(a)) @ stx.diag(backend(right))
    no_columns(value(stx.diagonal(operator), np.diag(left[:, None] * a * right)))


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("name", ["jax", "torch"])
def test_unitary_eigen_singular_values_retain_derivative_bases(name):
    entries = np.array([4.0 + 0.1j, 0.2 + 0.3j, 0.1 - 0.1j])
    direction = np.array([0.1 + 0.2j, -0.1j, 0.2 - 0.1j])

    def actual(c):
        return stx.compute(stx.svdvals(stx.circulant(c)), limits=stx.Limits(form=0))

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


@pytest.fixture(autouse=False)
def _prune_closure_precision():
    with jax.enable_x64():
        yield


@pytest.fixture(params=["numpy", "jax", "torch"])
def _prune_closure_backend(request):
    name = request.param
    array = (
        pytest.importorskip("torch").as_tensor
        if name == "torch"
        else jnp.asarray
        if name == "jax"
        else np.asarray
    )
    with stx.use_backend(name):
        yield name, array


def _names(plan):
    return {rule.name for rule in plan.rules_used}


def _flops(plan):
    cost = plan.cost()
    return int(cost.factor.flops + cost.checks.flops + sum(w.flops for w in cost.queries.values()))


def _audit_leaf_projection(query):
    # The direct rule remains necessary for shared-goal selection budgets, even
    # though the generic projection has the same runtime instructions and cost.
    direct = stx.plan(
        query,
        rules=stx.rules.default_rules.without("logabsdet_unitary", "logabsdet_symplectic"),
        limits=stx.Limits(form=0),
    )
    projected = stx.plan(
        query,
        rules=stx.rules.default_rules.without(
            "logabsdet_leaf", "logabsdet_unitary", "logabsdet_symplectic"
        ),
        limits=stx.Limits(form=0),
    )
    assert "logabsdet_leaf" in _names(direct)
    assert {"logabsdet_from_slogdet", "slogdet_leaf"} <= _names(projected)

    def operations(plan):
        return Counter(
            (i.op, tuple((tuple(map(int, v.shape)), str(v.dtype)) for v in i.outputs))
            for i in plan._program.body
        )

    assert operations(direct) == operations(projected)
    assert _flops(direct) == _flops(projected)
    expected, answer = direct(query, return_result=True), projected(query, return_result=True)
    np.testing.assert_equal(np.asarray(answer.value), np.asarray(expected.value))
    np.testing.assert_array_equal(answer.status, expected.status)
    return projected, answer


def _oriented(a, orientation):
    return {"plain": a, "transpose": a.T, "adjoint": a.H, "conjugate": a.H.T}[orientation]


def _leaf(values, kind):
    return stx.diag(values) if kind == "diagonal" else stx.triangular(values, unit=kind == "unit")


@pytest.mark.usefixtures("_prune_closure_precision")
@pytest.mark.parametrize("kind", ["diagonal", "triangular", "unit"])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("edge", [2.0, 0.0, np.inf, np.nan])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_leaf_magnitude_projection(_prune_closure_backend, kind, complex_, edge, orientation):
    _, array = _prune_closure_backend
    entries = np.array([edge, -3.0], dtype=np.complex128 if complex_ else np.float64)
    if complex_:
        entries[1] += 0.5j
    matrix = np.diag(entries)
    if kind != "diagonal":
        matrix[1, 0] = 0.25
    a = _oriented(_leaf(array(entries if kind == "diagonal" else matrix), kind), orientation)
    query = stx.logabsdet(a)
    plan, answer = _audit_leaf_projection(query)
    ops = [i.op for i in plan._program.body]
    assert not {"prod", "div", "permutation_sign", "matmul", "slogdet"} & set(ops)
    if kind != "unit":
        assert ops.count("abs") == ops.count("log") == ops.count("sum") == 1
    else:
        assert not {"abs", "log", "sum", "diagonal"} & set(ops)
        np.fill_diagonal(matrix, 1)
    if not complex_:
        assert all(v.dtype.kind != "c" for i in plan._program.body for v in i.outputs)
    if kind != "unit" and (not np.isfinite(edge) or edge == 0):
        assert answer.status == stx.Status.UNRESOLVED
        assert np.isnan(np.asarray(answer.value))
    else:
        assert answer.status == stx.Status.OK
        np.testing.assert_allclose(answer.value, np.linalg.slogdet(matrix)[1], atol=1e-12)
    signed = stx.compute(stx.slogdet(a), limits=stx.Limits(form=0), return_result=True)
    np.testing.assert_equal(np.asarray(answer.value), np.asarray(signed.value[1]))
    np.testing.assert_array_equal(answer.status, signed.status)


@pytest.mark.usefixtures("_prune_closure_precision")
@pytest.mark.parametrize("indices", [[1, 0], [0, 0], [0, 2], [-1, 0], []])
def test_permutation_phase_is_dead_but_bijection_checks_survive(_prune_closure_backend, indices):
    _, array = _prune_closure_backend
    a = stx.permutation(array(np.array(indices, dtype=np.int32)))
    query = stx.logabsdet(a)
    plan, answer = _audit_leaf_projection(query)
    assert "permutation_sign" not in {i.op for i in plan._program.body}
    if indices in ([1, 0], []):
        assert answer.status == stx.Status.OK and answer.value == 0
    else:
        assert answer.status == stx.Status.VIOLATED and np.isnan(np.asarray(answer.value))


@pytest.mark.usefixtures("_prune_closure_precision")
@pytest.mark.parametrize("n", [0, 3])
def test_identity_generic_projection_has_no_phase_or_diagonal_work(_prune_closure_backend, n):
    query = stx.logabsdet(stx.identity(n))
    plan, answer = _audit_leaf_projection(query)
    assert not {"prod", "div", "diagonal", "ones"} & {i.op for i in plan._program.body}
    assert answer.ok and answer.value == 0


@pytest.mark.slow
@pytest.mark.usefixtures("_prune_closure_precision")
@pytest.mark.parametrize("kind", ["diagonal", "triangular", "unit"])
@pytest.mark.parametrize("complex_", [False, True])
def test_leaf_derivatives_after_projection(_prune_closure_backend, kind, complex_):
    name, array = _prune_closure_backend
    entries = np.array([2.0, -3.0])
    direction = np.array([0.2, 0.4])
    if complex_:
        entries = entries + np.array([0.3j, -0.2j])
        direction = direction + np.array([0.1j, 0.3j])
    if kind != "diagonal":
        entries = np.diag(entries) + np.array([[0, 0], [0.4, 0]])
        direction = np.diag(direction) + np.array([[0, 0], [0.2, 0]])

    def value(x):
        return stx.compute(
            stx.logabsdet(_leaf(x, kind).H),
            rules=stx.rules.default_rules.without("logabsdet_leaf"),
            limits=stx.Limits(form=0),
        )

    def reference(x):
        matrix = np.diag(x) if kind == "diagonal" else np.tril(x).copy()
        if kind == "unit":
            np.fill_diagonal(matrix, 1)
        return np.linalg.slogdet(matrix)[1]

    step = 1e-5
    expected = (reference(entries + step * direction) - reference(entries - step * direction)) / (
        2 * step
    )
    point, tangent = array(entries), array(direction)
    if name == "jax":
        _, actual = jax.jvp(value, (point,), (tangent,))
        gradient = jax.grad(value)(point)
        np.testing.assert_allclose(jnp.real(jnp.sum(gradient * tangent)), expected, atol=1e-9)
        np.testing.assert_allclose(jax.jit(value)(point), reference(entries), atol=1e-12)
    elif name == "torch":
        torch = pytest.importorskip("torch")
        point.requires_grad_()
        _, actual = torch.func.jvp(value, (point,), (tangent,))
        actual = actual.detach()
        (gradient,) = torch.autograd.grad(value(point), point)
        np.testing.assert_allclose(
            torch.real(torch.sum(gradient.conj() * tangent)).detach(), expected, atol=1e-9
        )
    else:
        actual = (value(point + step * tangent) - value(point - step * tangent)) / (2 * step)
    np.testing.assert_allclose(actual, expected, atol=1e-9)


@pytest.mark.usefixtures("_prune_closure_precision")
@pytest.mark.parametrize("kind", ["product", "kron", "blocks"])
def test_magnitude_composition_preserves_unitary_shortcuts(_prune_closure_backend, kind):
    _, array = _prune_closure_backend
    q = stx.dense(array(np.array([[0.0, -1.0], [1.0, 0.0]])), stx.unitary)
    d = stx.diag(array(np.array([2.0, 3.0])))
    a = {
        "product": lambda: q @ d,
        "kron": lambda: stx.kron(q, d),
        "blocks": lambda: stx.block_diag(q, d),
    }[kind]()
    rule = "logabsdet_product" if kind == "product" else "logabsdet_kron"
    query = stx.logabsdet(a)
    plan = stx.plan(query, limits=stx.Limits(form=0))
    assert {rule, "logabsdet_unitary"} <= _names(plan)
    assert plan(query, return_result=True).ok
    np.testing.assert_allclose(plan(query), (2 if kind == "kron" else 1) * np.log(6))
    with pytest.raises(stx.PlanningError):
        stx.plan(query, rules=stx.rules.default_rules.without(rule), limits=stx.Limits(form=0))


@pytest.mark.usefixtures("_prune_closure_precision")
def test_inverse_magnitude_avoids_live_phase_checks(_prune_closure_backend):
    _, array = _prune_closure_backend
    query = stx.logabsdet(stx.inv(stx.diag(array(np.array([2.0, -3.0])))))
    direct = stx.plan(query, limits=stx.Limits(form=0))
    generic = stx.plan(
        query, rules=stx.rules.default_rules.without("logabsdet_inverse"), limits=stx.Limits(form=0)
    )
    assert "logabsdet_inverse" in _names(direct)
    assert _flops(direct) < _flops(generic)
    assert "prod" not in {i.op for i in direct._program.body}
    assert "prod" in {i.op for i in generic._program.body}
    np.testing.assert_allclose(direct(query), generic(query))


@pytest.mark.usefixtures("_prune_closure_precision")
@pytest.mark.parametrize("orthonormal", [False, True])
def test_unitary_magnitude_stays_constant(_prune_closure_backend, orthonormal):
    _, array = _prune_closure_backend
    data = array(np.array([[0.0, -1.0], [1.0, 0.0]]))
    a = stx.orthonormal(data) if orthonormal else stx.dense(data, stx.unitary)
    query = stx.logabsdet(a)
    plan = stx.plan(query, limits=stx.Limits(form=0))
    assert "logabsdet_unitary" in _names(plan)
    assert not {"matmul", "slogdet", "qr", "cholesky"} & {i.op for i in plan._program.body}
    assert plan(query, return_result=True).ok and plan(query) == 0


@pytest.mark.usefixtures("_prune_closure_precision")
def test_congruence_and_positive_logdet_keep_specialized_paths(_prune_closure_backend):
    _, array = _prune_closure_backend
    x = stx.triangular(array(np.array([[1.0, 0.0], [0.2, 2.0]])))
    d = stx.diag(array(np.array([2.0, 3.0])))
    query = stx.logabsdet(x @ d @ x.H)
    plan = stx.plan(query, limits=stx.Limits(form=0))
    assert "logabsdet_congruent" in _names(plan)
    np.testing.assert_allclose(plan(query), np.log(24))
    for lower, status in [(4.0, stx.Status.OK), (-4.0, stx.Status.VIOLATED)]:
        matrix = np.array([[3.0, 0.2], [0.2, lower]])
        query = stx.logdet(stx.dense(array(matrix), stx.positive_definite))
        plan = stx.plan(query)
        assert {"logdet_congruent", "cholesky"} <= _names(plan)
        answer = plan(query, return_result=True)
        assert answer.status == status
        if status == stx.Status.OK:
            np.testing.assert_allclose(answer.value, np.linalg.slogdet(matrix)[1], atol=1e-12)


@pytest.mark.usefixtures("_prune_closure_precision")
@pytest.mark.parametrize("kind", ["sum", "kron", "product"])
@pytest.mark.parametrize("complex_", [False, True])
def test_cheaper_trace_contractions_remain(_prune_closure_backend, kind, complex_):
    _, array = _prune_closure_backend
    left = np.array([[3.0, 1.0], [0.5, 4.0]])
    right = np.array([[2.0, 0.3], [1.0, 2.0]])
    if complex_:
        left = left + 0.2j
        right = right - 0.3j
    a, b = stx.dense(array(left)), stx.dense(array(right))
    if kind == "sum":
        operator, matrix, rule = a + b, left + right, "trace_sum"
    elif kind == "kron":
        operator, matrix, rule = stx.kron(a, b), np.kron(left, right), "trace_kron"
    else:
        operator, matrix, rule = a @ b, left @ right, "trace_of_stored_product"
    query = stx.trace(operator)
    plan = stx.plan(query, limits=stx.Limits(form=0))
    assert rule in _names(plan)
    assert not {"kron", "matmul", "map"} & {i.op for i in plan._program.body}
    assert plan(query, return_result=True).ok
    np.testing.assert_allclose(plan(query), np.trace(matrix), atol=1e-12)


@pytest.mark.usefixtures("_prune_closure_precision")
def test_leaf_rule_preserves_shared_goal_selection_budget():
    rng = np.random.default_rng(892)
    n, rank = 30, 6
    diagonal = rng.uniform(1, 2, n)
    factors = rng.normal(size=(n, rank)) / np.sqrt(n)
    rhs = rng.normal(size=n)
    a = sum(
        (stx.low_rank(factors[:, i : i + 1]) for i in range(rank)),
        stx.diag(diagonal, stx.positive_definite),
    )
    queries = stx.solve(a, rhs), stx.logdet(a)
    # Removing the leaf rule makes this query exceed the default selection budget.
    plan = stx.plan(queries)
    assert "logabsdet_leaf" in _names(plan)
    solution, magnitude = plan(queries, return_result=True)
    assert solution.ok and magnitude.ok
    matrix = np.diag(diagonal) + factors @ factors.T
    np.testing.assert_allclose(solution.value, np.linalg.solve(matrix, rhs), atol=1e-12)
    np.testing.assert_allclose(magnitude.value, np.linalg.slogdet(matrix)[1], atol=1e-12)


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize(*representative_cases(("family", ["circulant", "toeplitz", "kron_sum"])))
def test_spectral_closures_smoke(backend, family):
    test_spectral_closures(backend, family)


@pytest.mark.usefixtures("_prune_closure_precision")
@pytest.mark.parametrize(
    *representative_cases(("complex_", [False, True]), ("kind", ["diagonal", "triangular", "unit"]))
)
def test_leaf_derivatives_after_projection_smoke(_prune_closure_backend, kind, complex_):
    test_leaf_derivatives_after_projection(_prune_closure_backend, kind, complex_)
