"""Generator closure, general elimination and vector state recurrences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm
from support.arrays import assert_close, to_host_array
from support.cases import representative_cases

import structax as stx
from structax.backends import by_name, canonical_dtype, use_backend
from structax.backends.semisep_mimo import register_semisep_mimo
from structax.structures.lti_state_space import lti_state_space, zoh_step
from structax.structures.semiseparable import BlockSemiseparable, causal_state_space, semiseparable

LIMITS = stx.Limits(max_dense_entries=0)


@pytest.fixture(autouse=True)
def registered():
    import importlib.util

    names = ("numpy", "jax", "torch") if importlib.util.find_spec("torch") else ("numpy", "jax")
    for name in names:
        register_semisep_mimo(by_name(name), canonical_dtype)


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


def value(query, *, rules=None):
    options = {} if rules is None else {"rules": rules}
    answer = stx.results(query, limits=LIMITS, **options)
    assert np.all(to_host_array(answer.status) == stx.Status.OK), answer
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
        assert_close(
            value(stx.solve(current, array(rhs))),
            np.linalg.solve(reference, rhs),
            rtol=2e-11,
            atol=2e-11,
        )
        sign, log = value(stx.slogdet(current))
        expected_sign, expected_log = np.linalg.slogdet(reference)
        assert_close(sign, expected_sign, rtol=2e-11, atol=2e-11)
        assert_close(log, expected_log, rtol=2e-11, atol=2e-11)
        assert_close(
            value(stx.diagonal(stx.inv(current))),
            np.diag(np.linalg.inv(reference)),
            rtol=2e-11,
            atol=2e-11,
        )
        assert_close(
            value(stx.trace(stx.inv(current))),
            np.trace(np.linalg.inv(reference)),
            rtol=2e-11,
            atol=2e-11,
        )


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
    answer = stx.results(stx.solve(op, array(rhs)), limits=LIMITS)
    if kind == "singular":
        assert np.all(to_host_array(answer.status) == stx.Status.UNRESOLVED)
        assert np.isnan(to_host_array(answer.value)).all()
        det = stx.results(stx.slogdet(op), limits=LIMITS)
        assert np.all(to_host_array(det.status) == stx.Status.UNRESOLVED)
    else:
        assert np.all(to_host_array(answer.status) == stx.Status.OK)
        assert_close(answer.value, np.linalg.solve(matrix, rhs), rtol=2e-11, atol=2e-11)
        assert_close(
            value(stx.slogdet(op))[1], np.linalg.slogdet(matrix)[1], rtol=2e-11, atol=2e-11
        )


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
        matrix = to_host_array(expression.matvec(array(np.eye(n))))
        query = stx.apply(expression, array(np.eye(n)))
        planned = stx.plan(query, rules=stx.default_rules.without("apply_sum"), limits=LIMITS)
        assert "combine_semiseparable_generators" in {r.name for r in planned.rules_used}
        saved = stx.factor(
            expression,
            for_queries=stx.apply,
            rules=stx.default_rules.without("apply_sum"),
            limits=LIMITS,
        )
        assert saved.factorization.u.shape == (n, rank)
        assert_close(planned(query), matrix, rtol=2e-11, atol=2e-11)
        assert_close(
            value(stx.solve(expression, array(np.ones(n)))),
            np.linalg.solve(matrix, np.ones(n)),
            rtol=2e-11,
            atol=2e-11,
        )
        assert_close(value(stx.diagonal(expression)), np.diag(matrix), rtol=2e-11, atol=2e-11)
        assert_close(value(stx.trace(expression)), np.trace(matrix), rtol=2e-11, atol=2e-11)
        assert_close(
            value(stx.slogdet(expression))[1], np.linalg.slogdet(matrix)[1], rtol=2e-11, atol=2e-11
        )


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
        op = causal_state_space(*map(array, (a, b, c, d)))
    else:
        a, b, c, d = [np.broadcast_to(x[0], x.shape) for x in (a, b, c, d)]
        op = lti_state_space(
            stx.dense(array(a[0])), array(b[0]), array(c[0]), length=n, d=array(d[0])
        )
    assert isinstance(op, BlockSemiseparable)
    matrix = block_matrix(a, b, c, d)
    rhs = draw(rng, (n * p, 2), complex_)
    for current, reference in ((op, matrix), (op.T, matrix.T), (op.H, matrix.conj().T)):
        assert_close(
            current.matvec(array(rhs[:, 0])), reference @ rhs[:, 0], rtol=2e-11, atol=2e-11
        )
        assert_close(value(stx.apply(current, array(rhs))), reference @ rhs, rtol=2e-11, atol=2e-11)
        assert_close(
            value(stx.solve(current, array(rhs))),
            np.linalg.solve(reference, rhs),
            rtol=2e-11,
            atol=2e-11,
        )
        assert_close(value(stx.diagonal(current)), np.diag(reference), rtol=2e-11, atol=2e-11)
        assert_close(value(stx.trace(current)), np.trace(reference), rtol=2e-11, atol=2e-11)
        assert_close(
            value(stx.diagonal(stx.inv(current))),
            np.diag(np.linalg.inv(reference)),
            rtol=2e-11,
            atol=2e-11,
        )
        assert_close(
            value(stx.trace(stx.inv(current))),
            np.trace(np.linalg.inv(reference)),
            rtol=2e-11,
            atol=2e-11,
        )
        sign, log = value(stx.slogdet(current))
        expected_sign, expected_log = np.linalg.slogdet(reference)
        assert_close(sign, expected_sign, rtol=2e-11, atol=2e-11)
        assert_close(log, expected_log, rtol=2e-11, atol=2e-11)
        assert to_host_array(current.norm_bound()) >= np.linalg.norm(reference, 2) * (1 - 1e-12)
    assert_close(
        value(stx.apply(op.H @ op, array(rhs))),
        matrix.conj().T @ matrix @ rhs,
        rtol=2e-11,
        atol=2e-11,
    )


def test_mimo_rectangular_empty_and_singular(arrays):
    _, array = arrays
    a = stx.diag(array(np.array([0.2, 0.3])))
    op = lti_state_space(a, array(np.ones((2, 1))), array(np.ones((3, 2))), length=3)
    matrix = block_matrix(
        np.broadcast_to(np.diag([0.2, 0.3]), (3, 2, 2)),
        np.ones((3, 2, 1)),
        np.ones((3, 3, 2)),
        np.zeros((3, 3, 1)),
    )
    assert op.shape == (9, 3) and op.H.shape == (3, 9)
    assert_close(
        value(stx.apply(op, array(np.ones(3)))), matrix @ np.ones(3), rtol=2e-11, atol=2e-11
    )
    assert_close(
        value(stx.apply(op.H, array(np.ones(9)))), matrix.T @ np.ones(9), rtol=2e-11, atol=2e-11
    )
    empty = lti_state_space(a, array(np.ones((2, 2))), array(np.ones((2, 2))), length=0, d=1)
    assert_close(value(stx.apply(empty, array(np.empty(0)))), np.empty(0), rtol=2e-11, atol=2e-11)
    singular = lti_state_space(
        a, array(np.ones((2, 2))), array(np.ones((2, 2))), length=3, d=array(np.zeros((2, 2)))
    )
    result = stx.results(stx.solve(singular, array(np.ones(6))), limits=LIMITS)
    assert np.all(to_host_array(result.status) == stx.Status.UNRESOLVED)
    assert np.isnan(to_host_array(result.value)).all()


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
        assert_close(ad.matvec(array(np.eye(3))), reference[:3, :3], rtol=2e-11, atol=2e-11)
        assert_close(
            bd, reference[:3, 3] if inputs.ndim == 1 else reference[:3, 3:], rtol=2e-11, atol=2e-11
        )


def test_parallel_inverse_uses_logarithmic_depth(arrays):
    _, array = arrays
    n = 17
    op = lti_state_space(
        stx.diag(array(np.array([0.1, 0.2]))),
        array(np.array([0.2, 0.3])),
        array(np.array([0.4, 0.1])),
        length=n,
        d=2,
    )
    rules = stx.default_rules.without("solve_lti_scan", "query_lti_toeplitz")
    query = stx.solve(op, array(np.ones(n)))
    planned = stx.plan(query, limits=LIMITS, rules=rules)
    assert "solve_lti_parallel" in {r.name for r in planned.rules_used}
    matrix = to_host_array(op.matvec(array(np.eye(n))))
    assert_close(planned(query), np.linalg.solve(matrix, np.ones(n)), rtol=2e-11, atol=2e-11)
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
    assert_close(x, np.linalg.solve(matrix, rhs), rtol=2e-11, atol=2e-11)
    assert_close(dx, np.linalg.solve(matrix, np.ones(4) - x), rtol=2e-11, atol=2e-11)
    grad = jax.grad(lambda diagonal: jnp.sum(solve(diagonal, rhs)))(d)
    assert_close(
        grad,
        -np.linalg.solve(matrix.T, np.ones(4)) * np.linalg.solve(matrix, rhs),
        rtol=2e-11,
        atol=2e-11,
    )


def test_torch_mimo_solve_forward_reverse():
    torch = pytest.importorskip("torch")

    dtype = torch.float64
    transition = stx.diag(torch.tensor([0.1, 0.2], dtype=dtype))
    b = torch.tensor([[0.2, 0.3], [0.1, -0.2]], dtype=dtype)
    c = torch.tensor([[0.1, 0.2], [0.3, -0.1]], dtype=dtype)
    d = torch.tensor([[2.0, 0.1], [-0.1, 3.0]], dtype=dtype)
    rhs = torch.arange(1.0, 7.0, dtype=dtype)

    def solve(d, rhs):
        op = lti_state_space(transition, b, c, length=3, d=d)
        return stx.compute(stx.solve(op, rhs), limits=LIMITS)

    matrix = to_host_array(
        lti_state_space(transition, b, c, length=3, d=d).matvec(torch.eye(6, dtype=dtype))
    )
    x, dx = torch.func.jvp(solve, (d, rhs), (torch.ones_like(d), torch.ones_like(rhs)))
    assert_close(x, np.linalg.solve(matrix, to_host_array(rhs)), rtol=2e-11, atol=2e-11)
    perturbation = np.kron(np.eye(3), np.ones((2, 2)))
    assert_close(
        dx,
        np.linalg.solve(matrix, np.ones(6) - perturbation @ to_host_array(x)),
        rtol=2e-11,
        atol=2e-11,
    )
    gradient = torch.func.grad(lambda d: solve(d, rhs).sum())(d)
    expected = -np.linalg.solve(matrix.T, np.ones(6)).reshape(3, 2).T @ to_host_array(x).reshape(
        3, 2
    )
    assert_close(gradient, expected, rtol=2e-11, atol=2e-11)


def test_saved_general_factor_reuses_rotations(arrays):
    _, array = arrays
    u = np.ones((4, 1), dtype=complex)
    op = semiseparable(
        array(1j * np.arange(4)), array(u), array(u), upper_u=array(-u), upper_v=array(u)
    )
    matrix = np.diag(1j * np.arange(4)) + np.tril(u @ u.T, -1) - np.triu(u @ u.T, 1)
    saved = stx.factor(op, for_queries=(stx.solve, stx.slogdet), limits=LIMITS)
    assert saved.factorization.__class__.__name__ == "SemiseparableQR"
    rhs = np.arange(4.0)
    for current, reference in ((saved, matrix), (saved.T, matrix.T), (saved.H, matrix.conj().T)):
        query = stx.solve(current, array(rhs))
        planned = stx.plan(query, limits=LIMITS)
        assert all(i.op != "semisep_banded_qr" for i in planned._program.body)
        assert_close(planned(query), np.linalg.solve(reference, rhs), rtol=2e-11, atol=2e-11)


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
    rules = stx.default_rules.without(
        "solve_semiseparable_triangular", "substitute_semiseparable_triangular"
    )
    for current, reference in ((op, matrix), (op.T, matrix.T)):
        query = stx.solve(current, array(rhs))
        planned = stx.plan(query, rules=rules, limits=LIMITS)
        assert "solve_semiseparable_parallel" in {r.name for r in planned.rules_used}
        assert_close(planned(query), np.linalg.solve(reference, rhs), rtol=2e-11, atol=2e-11)


def test_positive_block_logdet(arrays):
    _, array = arrays
    d = np.array([[2.0, 0.2], [0.2, 3.0]])
    op = lti_state_space(
        stx.diag(array(np.array([0.1, 0.2]))),
        array(np.zeros((2, 2))),
        array(np.zeros((2, 2))),
        length=3,
        d=array(d),
    )
    op = stx.assume(op, stx.positive_definite)
    assert_close(value(stx.logdet(op)), 3 * np.linalg.slogdet(d)[1], rtol=2e-11, atol=2e-11)


def test_jax_mimo_parameter_derivatives():
    a = jnp.array([[0.2, 0.1j], [0.1, -0.1]])
    b = jnp.array([[0.2, 0.3j], [0.1j, -0.2]])
    c = jnp.array([[0.1j, 0.2], [0.3, -0.1j]])
    d = jnp.array([[2.0, 0.1j], [-0.1j, 3.0]])
    rhs = jnp.arange(1.0, 7.0) + 0.2j

    def solve(a, b, c, d):
        op = lti_state_space(stx.dense(a), b, c, length=3, d=d)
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
    assert_close(actual, expected, rtol=2e-11, atol=2e-11)
    assert_close(tangent, expected_tangent, rtol=2e-11, atol=2e-11)

    def loss(f):
        return lambda *args: jnp.real(jnp.vdot(f(*args), f(*args)))

    actual_bars = jax.grad(loss(solve), argnums=(0, 1, 2, 3))(*args)
    expected_bars = jax.grad(loss(reference), argnums=(0, 1, 2, 3))(*args)
    for actual_bar, expected_bar in zip(actual_bars, expected_bars, strict=True):
        assert_close(actual_bar, expected_bar, rtol=2e-11, atol=2e-11)


def test_torch_general_equation_derivatives():
    torch = pytest.importorskip("torch")

    d = torch.tensor([-0.7, 0.8, 1.2, -0.9], dtype=torch.float64)
    u = torch.tensor([[0.2], [0.3], [0.1], [-0.2]], dtype=torch.float64)
    rhs = torch.arange(1.0, 5.0, dtype=torch.float64)

    def solve(d):
        op = semiseparable(d, u, u, upper_u=-u, upper_v=u)
        return stx.compute(stx.solve(op, rhs), limits=LIMITS)

    matrix = (
        np.diag(to_host_array(d))
        + np.tril(to_host_array(u @ u.T), -1)
        - np.triu(to_host_array(u @ u.T), 1)
    )
    x, dx = torch.func.jvp(solve, (d,), (torch.ones_like(d),))
    assert_close(dx, np.linalg.solve(matrix, -to_host_array(x)), rtol=2e-11, atol=2e-11)
    assert_close(
        torch.func.grad(lambda d: solve(d).sum())(d),
        -np.linalg.solve(matrix.T, np.ones(4)) * to_host_array(x),
        rtol=2e-11,
        atol=2e-11,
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
