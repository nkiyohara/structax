"""Generator closure, general elimination and vector state recurrences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm
from support.cases import representative_cases

import structax as stx
from structax.backends import by_name, canonical_dtype, use_backend
from structax.backends.semisep_mimo import register_semisep_mimo
from structax.structures.lti_state_space import lti_ssm, zoh_step
from structax.structures.semiseparable import BlockSemiseparable, causal_ssm, semiseparable

LIMITS = stx.Limits(form=0)


@pytest.fixture(autouse=True)
def registered():
    import importlib.util

    names = ("numpy", "jax", "torch") if importlib.util.find_spec("torch") else ("numpy", "jax")
    with jax.enable_x64():
        for name in names:
            register_semisep_mimo(by_name(name), canonical_dtype)
        yield


@pytest.fixture(params=("numpy", "jax", "torch"))
def arrays(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def convert(x):
            return torch.as_tensor(np.array(x))
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with use_backend(name):
        yield name, convert


def host(x):
    return (
        x.detach().resolve_conj().resolve_neg().cpu().numpy()
        if hasattr(x, "detach")
        else np.asarray(x)
    )


def close(actual, expected, tol=2e-11):
    np.testing.assert_allclose(host(actual), expected, atol=tol, rtol=tol)


def value(query, *, rules=None):
    options = {} if rules is None else {"rules": rules}
    answer = stx.compute(query, limits=LIMITS, **options, return_result=True)
    assert np.all(host(answer.status) == stx.Status.OK), answer
    return answer.value


def draw(rng, shape, complex_):
    x = rng.normal(size=shape)
    return x + 1j * rng.normal(size=shape) if complex_ else x


def generator_matrix(d, u, v, a, p, q, z):
    n = len(d)
    matrix = np.diag(d).copy()
    for j in range(n):
        state = v[j]
        for i in range(j + 1, n):
            state = a[i - 1] @ state
            matrix[i, j] = u[i] @ state
        state = q[j]
        for i in range(j - 1, -1, -1):
            state = z[i] @ state
            matrix[i, j] = p[i] @ state
    return matrix


@pytest.mark.slow
@pytest.mark.parametrize("complex_", (False, True))
def test_general_qr_all_orientations(arrays, complex_):
    _, array = arrays
    rng = np.random.default_rng(31)
    n, r = 4, 1
    d = draw(rng, n, complex_)
    u, v, p, q = [draw(rng, (n, r), complex_) / 3 for _ in range(4)]
    a, z = [draw(rng, (n - 1, r, r), complex_) / 3 for _ in range(2)]
    op = semiseparable(
        *map(array, (d, u, v, a)), upper_u=array(p), upper_v=array(q), upper_transitions=array(z)
    )
    matrix = generator_matrix(d, u, v, a, p, q, z)
    rhs = draw(rng, (n, 2), complex_)
    for current, reference in ((op, matrix), (op.T, matrix.T), (op.H, matrix.conj().T)):
        close(value(stx.solve(current, array(rhs))), np.linalg.solve(reference, rhs))
        sign, log = value(stx.slogdet(current))
        expected_sign, expected_log = np.linalg.slogdet(reference)
        close(sign, expected_sign)
        close(log, expected_log)
        close(value(stx.diagonal(stx.inv(current))), np.diag(np.linalg.inv(reference)))
        close(value(stx.trace(stx.inv(current))), np.trace(np.linalg.inv(reference)))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ("skew", "indefinite", "singular"))
def test_zero_leading_pivots_and_singularity(arrays, kind):
    _, array = arrays
    n = 4
    d = np.zeros(n) if kind != "indefinite" else np.array([-2.0, 3.0, -4.0, 5.0])
    u = np.zeros((n, 1)) if kind == "singular" else np.ones((n, 1))
    p = -u if kind == "skew" else u
    op = semiseparable(array(d), array(u), array(u), upper_u=array(p), upper_v=array(u))
    matrix = np.diag(d) + np.tril(u @ u.T, -1) + np.triu(p @ u.T, 1)
    rhs = np.arange(1.0, n + 1)
    answer = stx.compute(stx.solve(op, array(rhs)), limits=LIMITS, return_result=True)
    if kind == "singular":
        assert np.all(host(answer.status) == stx.Status.UNRESOLVED)
        assert np.isnan(host(answer.value)).all()
        det = stx.compute(stx.slogdet(op), limits=LIMITS, return_result=True)
        assert np.all(host(det.status) == stx.Status.UNRESOLVED)
    else:
        assert np.all(host(answer.status) == stx.Status.OK)
        close(answer.value, np.linalg.solve(matrix, rhs))
        close(value(stx.slogdet(op))[1], np.linalg.slogdet(matrix)[1])


def test_generator_closure(arrays):
    _, array = arrays
    rng = np.random.default_rng(7)
    n = 4
    a = semiseparable(
        array(np.arange(1.0, n + 1)), array(draw(rng, (n, 1), True)), array(draw(rng, (n, 1), True))
    )
    b = semiseparable(
        array(np.arange(2.0, n + 2)),
        array(draw(rng, (n, 2), True)),
        array(draw(rng, (n, 2), True)),
        array(draw(rng, (n - 1, 2, 2), True)),
    )
    u, v = draw(rng, (n, 1), True), draw(rng, (n, 1), True)
    middle = np.array([[0.7 + 0.2j]])
    update = stx.dense(array(u)) @ stx.dense(array(middle)) @ stx.dense(array(v)).H
    for expression, rank in ((2 * a.H - 0.3 * b.T, 3), (a + update, 2)):
        matrix = host(expression.matvec(array(np.eye(n))))
        query = stx.apply(expression, array(np.eye(n)))
        planned = stx.plan(query, rules=stx.rules.default_rules.without("apply_sum"), limits=LIMITS)
        assert "combine_semiseparable_generators" in {r.name for r in planned.rules_used}
        saved = stx.factor(
            expression,
            serve=stx.apply,
            rules=stx.rules.default_rules.without("apply_sum"),
            limits=LIMITS,
        )
        assert saved.factorization.u.shape == (n, rank)
        close(planned(query), matrix)
        close(value(stx.solve(expression, array(np.ones(n)))), np.linalg.solve(matrix, np.ones(n)))
        close(value(stx.diagonal(expression)), np.diag(matrix))
        close(value(stx.trace(expression)), np.trace(matrix))
        close(value(stx.slogdet(expression))[1], np.linalg.slogdet(matrix)[1])


def block_matrix(a, b, c, d):
    n, _, p = b.shape
    q = c.shape[1]
    matrix = np.zeros((n * q, n * p), dtype=np.result_type(a, b, c, d))
    for j in range(n):
        state = b[j]
        matrix[j * q : (j + 1) * q, j * p : (j + 1) * p] = c[j] @ state + d[j]
        for i in range(j + 1, n):
            state = a[i] @ state
            matrix[i * q : (i + 1) * q, j * p : (j + 1) * p] = c[i] @ state
    return matrix


@pytest.mark.slow
@pytest.mark.parametrize("complex_", (False, True))
@pytest.mark.parametrize("time_varying", (False, True))
def test_mimo_actions_solves_and_diagonals(arrays, complex_, time_varying):
    _, array = arrays
    rng = np.random.default_rng(19)
    n, r, p = 5, 3, 2
    a = draw(rng, (n, r, r), complex_) / 8
    b = draw(rng, (n, r, p), complex_) / 5
    c = draw(rng, (n, p, r), complex_) / 5
    d = draw(rng, (n, p, p), complex_) / 5 + 2 * np.eye(p)
    if time_varying:
        op = causal_ssm(*map(array, (a, b, c, d)))
    else:
        a, b, c, d = [np.broadcast_to(x[0], x.shape) for x in (a, b, c, d)]
        op = lti_ssm(stx.dense(array(a[0])), array(b[0]), array(c[0]), length=n, d=array(d[0]))
    assert isinstance(op, BlockSemiseparable)
    matrix = block_matrix(a, b, c, d)
    rhs = draw(rng, (n * p, 2), complex_)
    for current, reference in ((op, matrix), (op.T, matrix.T), (op.H, matrix.conj().T)):
        close(current.matvec(array(rhs[:, 0])), reference @ rhs[:, 0])
        close(value(stx.apply(current, array(rhs))), reference @ rhs)
        close(value(stx.solve(current, array(rhs))), np.linalg.solve(reference, rhs))
        close(value(stx.diagonal(current)), np.diag(reference))
        close(value(stx.trace(current)), np.trace(reference))
        close(value(stx.diagonal(stx.inv(current))), np.diag(np.linalg.inv(reference)))
        close(value(stx.trace(stx.inv(current))), np.trace(np.linalg.inv(reference)))
        sign, log = value(stx.slogdet(current))
        expected_sign, expected_log = np.linalg.slogdet(reference)
        close(sign, expected_sign)
        close(log, expected_log)
        assert host(current.norm_bound()) >= np.linalg.norm(reference, 2) * (1 - 1e-12)
    close(value(stx.apply(op.H @ op, array(rhs))), matrix.conj().T @ matrix @ rhs)


def test_mimo_rectangular_empty_and_singular(arrays):
    _, array = arrays
    a = stx.diag(array(np.array([0.2, 0.3])))
    op = lti_ssm(a, array(np.ones((2, 1))), array(np.ones((3, 2))), length=3)
    matrix = block_matrix(
        np.broadcast_to(np.diag([0.2, 0.3]), (3, 2, 2)),
        np.ones((3, 2, 1)),
        np.ones((3, 3, 2)),
        np.zeros((3, 3, 1)),
    )
    assert op.shape == (9, 3) and op.H.shape == (3, 9)
    close(value(stx.apply(op, array(np.ones(3)))), matrix @ np.ones(3))
    close(value(stx.apply(op.H, array(np.ones(9)))), matrix.T @ np.ones(9))
    empty = lti_ssm(a, array(np.ones((2, 2))), array(np.ones((2, 2))), length=0, d=1)
    close(value(stx.apply(empty, array(np.empty(0)))), np.empty(0))
    singular = lti_ssm(
        a, array(np.ones((2, 2))), array(np.ones((2, 2))), length=3, d=array(np.zeros((2, 2)))
    )
    result = stx.compute(stx.solve(singular, array(np.ones(6))), limits=LIMITS, return_result=True)
    assert np.all(host(result.status) == stx.Status.UNRESOLVED)
    assert np.isnan(host(result.value)).all()


@pytest.mark.parametrize("kind", ("dense", "dplr", "diagonal"))
@pytest.mark.parametrize("singular", (False, True))
@pytest.mark.parametrize("complex_", (False, True))
def test_zoh_singular_dense_and_dplr(arrays, kind, complex_, singular):
    _, array = arrays
    rng = np.random.default_rng(2)
    diagonal = np.array([0.0 if singular else -0.4, -0.2, 0.1])
    if complex_:
        diagonal = diagonal + 1j * np.array([0.0, 0.1, -0.2])
    u, v = (
        np.array([[0.0], [0.1], [0.2]], dtype=diagonal.dtype),
        np.array([[0.0], [0.2], [-0.1]], dtype=diagonal.dtype),
    )
    matrix = np.diag(diagonal) if kind == "diagonal" else np.diag(diagonal) + u @ v.conj().T
    transition = stx.dense(array(matrix)) if kind == "dense" else stx.diag(array(diagonal))
    if kind == "dplr":
        transition = transition + stx.low_rank(array(u), array(v))
    b = draw(rng, (3, 2), complex_)
    for inputs in (b, b[:, 0]):
        ad, bd = zoh_step(transition, array(inputs), 0.17)
        columns = inputs[:, None] if inputs.ndim == 1 else inputs
        p = columns.shape[1]
        augmented = np.block([[matrix, columns], [np.zeros((p, 3 + p))]])
        reference = expm(0.17 * augmented)
        close(ad.matvec(array(np.eye(3))), reference[:3, :3])
        close(bd, reference[:3, 3] if inputs.ndim == 1 else reference[:3, 3:])


def test_parallel_inverse_uses_logarithmic_depth(arrays):
    _, array = arrays
    n = 17
    op = lti_ssm(
        stx.diag(array(np.array([0.1, 0.2]))),
        array(np.array([0.2, 0.3])),
        array(np.array([0.4, 0.1])),
        length=n,
        d=2,
    )
    rules = stx.rules.default_rules.without("solve_lti_scan", "query_lti_toeplitz")
    query = stx.solve(op, array(np.ones(n)))
    planned = stx.plan(query, limits=LIMITS, rules=rules)
    assert "solve_lti_parallel" in {r.name for r in planned.rules_used}
    matrix = host(op.matvec(array(np.eye(n))))
    close(planned(query), np.linalg.solve(matrix, np.ones(n)))
    from structax import kernels as k

    transfer = array(np.broadcast_to(np.eye(2), (n, 2, 2)))
    source = array(np.ones((n, 2, 1)))
    _, work = k.describe("matrix_affine_prefix", transfer, source)
    assert int(work.depth) == 1 + int(np.ceil(np.log2(n)))


def test_jax_solve_forward_reverse_and_jit():
    d = jnp.array([-0.7, 0.8, 1.2, -0.9])
    u = jnp.array([[0.2], [0.3], [0.1], [-0.2]])
    rhs = jnp.arange(1.0, 5.0)

    def solve(diagonal, rhs):
        op = semiseparable(diagonal, u, u, upper_u=-u, upper_v=u)
        return stx.compute(stx.solve(op, rhs), limits=LIMITS)

    matrix = np.diag(d) + np.tril(np.asarray(u @ u.T), -1) - np.triu(np.asarray(u @ u.T), 1)
    x, dx = jax.jvp(jax.jit(solve), (d, rhs), (jnp.ones_like(d), jnp.ones_like(rhs)))
    close(x, np.linalg.solve(matrix, rhs))
    close(dx, np.linalg.solve(matrix, np.ones(4) - x))
    grad = jax.grad(lambda diagonal: jnp.sum(solve(diagonal, rhs)))(d)
    close(grad, -np.linalg.solve(matrix.T, np.ones(4)) * np.linalg.solve(matrix, rhs))


def test_torch_mimo_solve_forward_reverse():
    torch = pytest.importorskip("torch")

    dtype = torch.float64
    transition = stx.diag(torch.tensor([0.1, 0.2], dtype=dtype))
    b = torch.tensor([[0.2, 0.3], [0.1, -0.2]], dtype=dtype)
    c = torch.tensor([[0.1, 0.2], [0.3, -0.1]], dtype=dtype)
    d = torch.tensor([[2.0, 0.1], [-0.1, 3.0]], dtype=dtype)
    rhs = torch.arange(1.0, 7.0, dtype=dtype)

    def solve(d, rhs):
        op = lti_ssm(transition, b, c, length=3, d=d)
        return stx.compute(stx.solve(op, rhs), limits=LIMITS)

    matrix = host(lti_ssm(transition, b, c, length=3, d=d).matvec(torch.eye(6, dtype=dtype)))
    x, dx = torch.func.jvp(solve, (d, rhs), (torch.ones_like(d), torch.ones_like(rhs)))
    close(x, np.linalg.solve(matrix, host(rhs)))
    perturbation = np.kron(np.eye(3), np.ones((2, 2)))
    close(dx, np.linalg.solve(matrix, np.ones(6) - perturbation @ host(x)))
    gradient = torch.func.grad(lambda d: solve(d, rhs).sum())(d)
    expected = -np.linalg.solve(matrix.T, np.ones(6)).reshape(3, 2).T @ host(x).reshape(3, 2)
    close(gradient, expected)


def test_saved_general_factor_reuses_rotations(arrays):
    _, array = arrays
    u = np.ones((4, 1), dtype=complex)
    op = semiseparable(
        array(1j * np.arange(4)), array(u), array(u), upper_u=array(-u), upper_v=array(u)
    )
    matrix = np.diag(1j * np.arange(4)) + np.tril(u @ u.T, -1) - np.triu(u @ u.T, 1)
    saved = stx.factor(op, serve=(stx.solve, stx.slogdet), limits=LIMITS)
    assert saved.factorization.__class__.__name__ == "SemiseparableQR"
    rhs = np.arange(4.0)
    for current, reference in ((saved, matrix), (saved.T, matrix.T), (saved.H, matrix.conj().T)):
        query = stx.solve(current, array(rhs))
        planned = stx.plan(query, limits=LIMITS)
        assert all(i.op != "semisep_banded_qr" for i in planned._program.body)
        close(planned(query), np.linalg.solve(reference, rhs))


def test_parallel_triangular_solve(arrays):
    from structax.structures.semiseparable import semiseparable_triangular

    _, array = arrays
    rng = np.random.default_rng(65)
    n, r = 13, 2
    d = np.linspace(1.0, 2.0, n)
    u, v = [rng.normal(size=(n, r)) / 8 for _ in range(2)]
    t = rng.normal(size=(n - 1, r, r)) / 8
    zero = np.zeros_like(u)
    matrix = generator_matrix(d, u, v, t, zero, zero, t)
    op = semiseparable_triangular(*map(array, (d, u, v, t)))
    rhs = np.arange(n, dtype=float)
    rules = stx.rules.default_rules.without(
        "solve_semiseparable_triangular", "substitute_semiseparable_triangular"
    )
    for current, reference in ((op, matrix), (op.T, matrix.T)):
        query = stx.solve(current, array(rhs))
        planned = stx.plan(query, rules=rules, limits=LIMITS)
        assert "solve_semiseparable_parallel" in {r.name for r in planned.rules_used}
        close(planned(query), np.linalg.solve(reference, rhs))


def test_positive_block_logdet(arrays):
    _, array = arrays
    d = np.array([[2.0, 0.2], [0.2, 3.0]])
    op = lti_ssm(
        stx.diag(array(np.array([0.1, 0.2]))),
        array(np.zeros((2, 2))),
        array(np.zeros((2, 2))),
        length=3,
        d=array(d),
    )
    op = stx.assume(op, stx.positive_definite)
    close(value(stx.logdet(op)), 3 * np.linalg.slogdet(d)[1])


def test_jax_mimo_parameter_derivatives():
    a = jnp.array([[0.2, 0.1j], [0.1, -0.1]])
    b = jnp.array([[0.2, 0.3j], [0.1j, -0.2]])
    c = jnp.array([[0.1j, 0.2], [0.3, -0.1j]])
    d = jnp.array([[2.0, 0.1j], [-0.1j, 3.0]])
    rhs = jnp.arange(1.0, 7.0) + 0.2j

    def solve(a, b, c, d):
        op = lti_ssm(stx.dense(a), b, c, length=3, d=d)
        return stx.compute(stx.solve(op, rhs), limits=LIMITS)

    def reference(a, b, c, d):
        zero = jnp.zeros_like(d)
        diag = c @ b + d
        matrix = jnp.block(
            [[diag, zero, zero], [c @ a @ b, diag, zero], [c @ a @ a @ b, c @ a @ b, diag]]
        )
        return jnp.linalg.solve(matrix, rhs)

    args = (a, b, c, d)
    directions = tuple(jnp.ones_like(x) * (0.1 + 0.2j) for x in args)
    actual, tangent = jax.jvp(jax.jit(solve), args, directions)
    expected, expected_tangent = jax.jvp(reference, args, directions)
    close(actual, expected)
    close(tangent, expected_tangent)

    def loss(f):
        return lambda *args: jnp.real(jnp.vdot(f(*args), f(*args)))

    actual_bars = jax.grad(loss(solve), argnums=(0, 1, 2, 3))(*args)
    expected_bars = jax.grad(loss(reference), argnums=(0, 1, 2, 3))(*args)
    for actual_bar, expected_bar in zip(actual_bars, expected_bars, strict=True):
        close(actual_bar, expected_bar)


def test_torch_general_equation_derivatives():
    torch = pytest.importorskip("torch")

    d = torch.tensor([-0.7, 0.8, 1.2, -0.9], dtype=torch.float64)
    u = torch.tensor([[0.2], [0.3], [0.1], [-0.2]], dtype=torch.float64)
    rhs = torch.arange(1.0, 5.0, dtype=torch.float64)

    def solve(d):
        op = semiseparable(d, u, u, upper_u=-u, upper_v=u)
        return stx.compute(stx.solve(op, rhs), limits=LIMITS)

    matrix = np.diag(host(d)) + np.tril(host(u @ u.T), -1) - np.triu(host(u @ u.T), 1)
    x, dx = torch.func.jvp(solve, (d,), (torch.ones_like(d),))
    close(dx, np.linalg.solve(matrix, -host(x)))
    close(
        torch.func.grad(lambda d: solve(d).sum())(d),
        -np.linalg.solve(matrix.T, np.ones(4)) * host(x),
    )


@pytest.mark.parametrize(
    *representative_cases(("time_varying", (False, True)), ("complex_", (False, True)))
)
def test_mimo_actions_solves_and_diagonals_smoke(arrays, complex_, time_varying):
    test_mimo_actions_solves_and_diagonals(arrays, complex_, time_varying)


@pytest.mark.parametrize(*representative_cases(("complex_", (False, True))))
def test_general_qr_all_orientations_smoke(arrays, complex_):
    test_general_qr_all_orientations(arrays, complex_)


@pytest.mark.parametrize(*representative_cases(("kind", ("skew", "indefinite", "singular"))))
def test_zero_leading_pivots_and_singularity_smoke(arrays, kind):
    test_zero_leading_pivots_and_singularity(arrays, kind)
