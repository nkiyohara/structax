"""Compact transition recurrences, exact closures, and generator logdet adjoints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array
from support.cases import representative_cases

import structax as stx
from structax.backends import use_backend
from structax.families.semiseparable import (
    causal_state_space,
    compact_wy_transitions,
    diagonal_low_rank_transitions,
    householder_transitions,
    semiseparable,
    semiseparable_triangular,
)

LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)


@pytest.fixture(params=("numpy", "jax", "torch"))
def arrays(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def convert(x):
            return torch.as_tensor(np.asarray(x).copy())
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with use_backend(name):
        yield convert


def value(query):
    answer = stx.results(query, limits=LIMITS)
    if not isinstance(answer.status, jax.core.Tracer):
        assert np.all(to_host_array(answer.status) == stx.Status.OK)
    return answer.value


def example(n=9, state=5, rank=1, *, complex_=False):
    rng = np.random.default_rng(83)

    def draw(shape):
        a = rng.normal(size=shape)
        return a + 1j * rng.normal(size=shape) if complex_ else a

    w = 0.8 + draw((n - 1, state)) * 0.03
    left, right = (draw((n - 1, state, rank)) * 0.15 for _ in range(2))
    b, c = (draw((n, state)) * 0.2 for _ in range(2))
    x = draw((n, 3))
    return w, left, right, b, c, x


def dense_recurrence(a, b, c, x, *, direct=0, xp=np):
    state = b[0, :, None] * x[0]
    rows = [(c[0] @ state + direct * x[0])[None]]
    for i in range(1, b.shape[0]):
        state = a[i - 1] @ state + b[i, :, None] * x[i]
        rows.append((c[i] @ state + direct * x[i])[None])
    return xp.concatenate(rows, axis=0)


@pytest.mark.slow
@pytest.mark.parametrize("chunk", (1, 4, 16))
@pytest.mark.parametrize("form", ("scalar", "negative", "householder", "diagonal"))
def test_four_transition_forms(arrays, chunk, form):
    w, left, right, b, c, x = example(rank=2 if form == "householder" else 1)
    n, state = b.shape
    if form == "diagonal":
        w[2, 1] = 0  # No division by a diagonal decay is permitted.
        structured = diagonal_low_rank_transitions(*map(arrays, (w, left, right)))
        dense = w[:, :, None] * np.eye(state) - left @ right.conj().transpose(0, 2, 1)
    else:
        y = left / np.linalg.norm(left, axis=1, keepdims=True)
        beta = np.full((n - 1, y.shape[-1]), 1.8 if form != "scalar" else 0.6)
        scale = np.linspace(0.7, 0.95, n - 1)
        structured = householder_transitions(arrays(y), arrays(beta), arrays(scale))
        dense = []
        for i in range(n - 1):
            a = np.eye(state)
            for j in range(y.shape[-1]):
                a = a @ (np.eye(state) - beta[i, j] * np.outer(y[i, :, j], y[i, :, j]))
            dense.append(scale[i] * a)
        dense = np.array(dense)
    operator = causal_state_space(structured, arrays(b), arrays(c), 2.0, chunk_size=chunk)
    expected = dense_recurrence(dense, b, c, x, direct=2)
    assert_close(value(stx.apply(operator, arrays(x))), expected, rtol=1e-12, atol=1e-12)
    matrix = dense_recurrence(dense, b, c, np.eye(n), direct=2)
    for op, a in ((operator, matrix), (operator.H, matrix.conj().T), (operator.T, matrix.T)):
        assert_close(value(stx.solve(op, arrays(x))), np.linalg.solve(a, x), rtol=1e-12, atol=1e-12)
        assert_close(value(stx.apply(op, arrays(x[:, 0]))), a @ x[:, 0], rtol=1e-12, atol=1e-12)


def test_complex_rank_two_and_compact_wy(arrays):
    w, left, right, b, c, x = example(rank=2, complex_=True)
    a = w[:, :, None] * np.eye(b.shape[1]) - left @ right.conj().transpose(0, 2, 1)
    op = causal_state_space(
        diagonal_low_rank_transitions(*map(arrays, (w, left, right))),
        arrays(b),
        arrays(c),
        2,
        chunk_size=4,
    )
    matrix = dense_recurrence(a, b, c, np.eye(len(b)), direct=2)
    assert_close(value(stx.apply(op.H, arrays(x))), matrix.conj().T @ x, rtol=1e-12, atol=1e-12)
    assert_close(
        value(stx.solve(op.H, arrays(x))),
        np.linalg.solve(matrix.conj().T, x),
        rtol=1e-12,
        atol=1e-12,
    )
    t = np.broadcast_to(np.array([[0.7, 0.1j], [0, 0.5]]), (len(b) - 1, 2, 2))
    op = causal_state_space(
        compact_wy_transitions(arrays(left), arrays(t), 0.9), arrays(b), arrays(c), chunk_size=3
    )
    a = 0.9 * (np.eye(b.shape[1]) - left @ t @ left.conj().transpose(0, 2, 1))
    assert_close(
        value(stx.apply(op, arrays(x))), dense_recurrence(a, b, c, x), rtol=1e-12, atol=1e-12
    )


def test_structured_jax_nested_batch_forward_reverse():
    data = tuple(jnp.asarray(x) for x in example(n=5, state=4, rank=2))

    def actual(w, left, right, b, c, x):
        op = causal_state_space(
            diagonal_low_rank_transitions(w, left, right), b, c, 2.0, chunk_size=3
        )
        return value(stx.apply(op, x))

    def reference(w, left, right, b, c, x):
        a = w[:, :, None] * jnp.eye(b.shape[1]) - left @ right.conj().swapaxes(-1, -2)
        return dense_recurrence(a, b, c, x, direct=2, xp=jnp)

    batch = tuple(jnp.broadcast_to(a, (2, 3, *a.shape)) for a in data)
    batched = jax.jit(jax.vmap(jax.vmap(actual)))
    expected = jax.jit(jax.vmap(jax.vmap(reference)))
    assert_close(batched(*batch), expected(*batch), rtol=1e-12, atol=1e-12)

    def gradients(fn):
        return jax.jit(jax.grad(lambda *a: jnp.sum(fn(*a) ** 2), argnums=tuple(range(6))))

    for a, b in zip(gradients(batched)(*batch), gradients(expected)(*batch), strict=True):
        assert_close(a, b, rtol=1e-12, atol=1e-12)
    direction = tuple(jnp.ones_like(a) * 0.01 for a in batch)
    assert_close(
        jax.jvp(batched, batch, direction)[1],
        jax.jvp(expected, batch, direction)[1],
        rtol=1e-12,
        atol=1e-12,
    )


def test_householder_jax_derivatives():
    w, left, _, b, c, x = map(jnp.asarray, example(n=5, state=4, rank=2))
    alpha, beta = w[:, 0], jnp.ones((4, 2)) * 1.8

    def actual(alpha, beta, y, b, c, x):
        return value(
            stx.apply(
                causal_state_space(householder_transitions(y, beta, alpha), b, c, chunk_size=3), x
            )
        )

    def reference(alpha, beta, y, b, c, x):
        eye = jnp.eye(b.shape[1])
        a = (eye - beta[:, 0, None, None] * y[:, :, 0, None] * y[:, None, :, 0]) @ (
            eye - beta[:, 1, None, None] * y[:, :, 1, None] * y[:, None, :, 1]
        )
        return dense_recurrence(alpha[:, None, None] * a, b, c, x, xp=jnp)

    data = (alpha, beta, left, b, c, x)
    for fn in (
        lambda f: jax.jit(jax.grad(lambda *a: jnp.sum(f(*a) ** 2), argnums=tuple(range(6)))),
    ):
        for a, b in zip(fn(actual)(*data), fn(reference)(*data), strict=True):
            assert_close(a, b, rtol=1e-12, atol=1e-12)
    direction = tuple(jnp.ones_like(a) * 0.01 for a in data)
    assert_close(
        jax.jvp(actual, data, direction)[1],
        jax.jvp(reference, data, direction)[1],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.torch
def test_structured_torch_gradients():
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        data = tuple(torch.tensor(x, requires_grad=True) for x in example(n=5, state=4, rank=2))
        w, left, right, b, c, x = data
        actual = value(
            stx.apply(
                causal_state_space(
                    diagonal_low_rank_transitions(w, left, right), b, c, 2.0, chunk_size=3
                ),
                x,
            )
        )
        a = w[:, :, None] * torch.eye(4, dtype=w.dtype) - left @ right.transpose(-1, -2)
        expected = dense_recurrence(a, b, c, x, direct=2, xp=torch)
        for p, q in zip(
            torch.autograd.grad((actual**2).sum(), data, retain_graph=True),
            torch.autograd.grad((expected**2).sum(), data),
            strict=True,
        ):
            assert_close(p, q, rtol=1e-12, atol=1e-12)


def total_flops(cost):
    return sum(int(work.flops) for work in (cost.factor, cost.checks, *cost.queries.values()))


def test_linear_state_cost():
    costs = []
    for state in (32, 64, 128):
        w, left, right, b, c, x = example(n=16, state=state)
        op = causal_state_space(diagonal_low_rank_transitions(w, left, right), b, c, chunk_size=4)
        costs.append(total_flops(stx.cost(stx.apply(op, x), limits=LIMITS)))
    assert 3.6 < costs[2] / costs[0] < 4.1


@pytest.mark.parametrize("bad", ("nonfinite", "singular"))
def test_structured_runtime_failures(arrays, bad):
    w, left, right, b, c, x = example()
    d = np.ones(len(b))
    if bad == "nonfinite":
        left[1, 0, 0] = np.nan
    else:
        d[3] = 0
    op = semiseparable_triangular(
        arrays(d),
        arrays(c),
        arrays(b),
        diagonal_low_rank_transitions(*map(arrays, (w, left, right))),
        chunk_size=4,
    )
    answer = stx.results(stx.solve(op, arrays(x)), limits=LIMITS)
    assert np.all(to_host_array(answer.status) != stx.Status.OK)
    assert np.isnan(to_host_array(answer.value)).all()


def dense_semiseparable(d, u, v, t, *, xp=np):
    n = len(d)
    eye = xp.eye(n, dtype=d.dtype)
    lower = dense_recurrence(t, v, u, eye, xp=xp) - xp.diag(xp.sum(u * v, axis=1))
    return xp.diag(d) + lower + lower.conj().T


@pytest.mark.slow
@pytest.mark.parametrize("dense_steps", (False, True))
def test_hadamard_and_subsequence(arrays, dense_steps):
    w, left, right, b, c, _ = example(n=6, state=2, complex_=True)
    t = w[:, :, None] * np.eye(2) - left @ right.conj().transpose(0, 2, 1)
    if not dense_steps:
        t = w[:, :, None] * np.eye(2)
    d = np.arange(3.0, 9.0)
    op = semiseparable(arrays(d), arrays(c), arrays(b), transitions=arrays(t if dense_steps else w))
    matrix = dense_semiseparable(d, c, b, t)
    x = np.arange(6.0)
    assert_close(
        value(stx.apply(stx.tensor_ops.multiply(op, op.H), arrays(x))),
        (matrix * matrix.conj().T) @ x,
        rtol=1e-12,
        atol=1e-12,
    )
    indices = np.array([0, 2, 5])
    selection = stx.selection(arrays(indices), 6, distinct=True)
    assert_close(
        value(stx.apply(selection @ op @ selection.H, arrays(x[:3]))),
        matrix[np.ix_(indices, indices)] @ x[:3],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.slow
@pytest.mark.parametrize("dense_steps", (False, True))
@pytest.mark.parametrize("complex_", (False, True))
def test_logdet_generator_jax_gradient(dense_steps, complex_):
    w, left, right, b, c, _ = example(n=6, state=2, complex_=complex_)
    t = w[:, :, None] * np.eye(2) - left @ right.conj().transpose(0, 2, 1) if dense_steps else w
    data = tuple(map(jnp.asarray, (np.arange(3.0, 9.0), c, b, t)))

    def actual(d, u, v, t):
        return value(stx.logdet(semiseparable(d, u, v, stx.positive_definite, transitions=t)))

    def reference(d, u, v, t):
        t = t if dense_steps else t[:, :, None] * jnp.eye(2)
        return jnp.linalg.slogdet(dense_semiseparable(d, u, v, t, xp=jnp))[1]

    assert_close(actual(*data), reference(*data), rtol=1e-12, atol=1e-12)
    for a, b in zip(
        jax.jit(jax.grad(actual, argnums=(0, 1, 2, 3)))(*data),
        jax.grad(reference, argnums=(0, 1, 2, 3))(*data),
        strict=True,
    ):
        assert_close(a, b, rtol=1e-12, atol=1e-12)


def test_logdet_reverse_linear_cost():
    costs = []
    for n in (32, 64, 128):
        op = semiseparable(
            np.full(n, 3.0),
            np.full((n, 1), 0.2),
            np.full((n, 1), 0.3),
            stx.positive_definite,
            transitions=np.full((n - 1, 1), 0.8),
        )
        costs.append(total_flops(stx.cost(stx.logdet(op), derivative="reverse", limits=LIMITS)))
    assert 3.8 < costs[2] / costs[0] < 4.2


@pytest.mark.parametrize("indices", ([2, 0, 5], [1, 1, 5]))
def test_subsequence_order_is_checked(arrays, indices):
    u = arrays(np.full((6, 1), 0.1))
    op = semiseparable(arrays(np.ones(6)), u, u, transitions=arrays(np.full((5, 1), 0.8)))
    selection = stx.selection(arrays(np.array(indices)), 6, distinct=True)
    result = stx.results(
        stx.apply(selection @ op @ selection.H, arrays(np.ones(3))),
        limits=LIMITS,
    )
    assert np.all(to_host_array(result.status) == stx.Status.VIOLATED)
    assert np.isnan(to_host_array(result.value)).all()


def test_general_semiseparable_uses_qr_without_positive_promise():
    u = np.full((5, 1), 0.1)
    op = semiseparable(np.arange(1.0, 6.0), u, u, upper_u=-u, upper_v=u)
    rhs = np.arange(5.0)
    dense = np.diag(np.arange(1.0, 6.0)) + np.tril(u @ u.T, -1) - np.triu(u @ u.T, 1)
    assert_close(value(stx.solve(op, rhs)), np.linalg.solve(dense, rhs), rtol=1e-12, atol=1e-12)
    explanation = stx.explain(stx.solve(op, rhs), limits=LIMITS)
    assert "factor_semiseparable_general" in explanation
    assert "positive_definite" not in explanation


@pytest.mark.slow
@pytest.mark.parametrize("dense_steps", (False, True))
def test_independent_upper_logdet_gradient(dense_steps):
    w, left, right, b, c, _ = example(n=5, state=2, complex_=True)
    t = w[:, :, None] * np.eye(2) - left @ right.conj().transpose(0, 2, 1) if dense_steps else w
    z = t.conj().transpose(0, 2, 1) if dense_steps else t.conj()
    data = tuple(map(jnp.asarray, (np.arange(3.0, 8.0), c, b, t, b.conj(), c.conj(), z)))

    def actual(d, u, v, t, p, q, z):
        return value(
            stx.logdet(
                semiseparable(
                    d,
                    u,
                    v,
                    stx.hermitian,
                    stx.positive_definite,
                    transitions=t,
                    upper_u=p,
                    upper_v=q,
                    upper_transitions=z,
                )
            )
        )

    def reference(d, u, v, t, p, q, z):
        if not dense_steps:
            t, z = (a[:, :, None] * jnp.eye(2) for a in (t, z))
        eye = jnp.eye(len(d))
        lower = dense_recurrence(t, v, u, eye, xp=jnp) - jnp.diag(jnp.sum(u * v, axis=1))
        upper = dense_recurrence(z[::-1], q[::-1], p[::-1], eye, xp=jnp)
        upper = (upper - jnp.diag(jnp.sum(p[::-1] * q[::-1], axis=1)))[::-1, ::-1]
        return jnp.linalg.slogdet(jnp.diag(d) + lower + upper)[1]

    assert_close(actual(*data), reference(*data), rtol=1e-12, atol=1e-12)
    for a, b in zip(
        jax.jit(jax.grad(actual, argnums=tuple(range(7))))(*data),
        jax.grad(reference, argnums=tuple(range(7)))(*data),
        strict=True,
    ):
        assert_close(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.torch
def test_logdet_torch_gradient():
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        w, _, _, b, c, _ = example(n=5, state=2, complex_=True)
        data = tuple(torch.tensor(x, requires_grad=True) for x in (np.arange(3.0, 8.0), c, b, w))
        d, u, v, t = data
        actual = value(stx.logdet(semiseparable(d, u, v, stx.positive_definite, transitions=t)))
        dense = dense_semiseparable(d, u, v, t[:, :, None] * torch.eye(2), xp=torch)
        expected = torch.linalg.slogdet(dense)[1]
        for a, b in zip(
            torch.autograd.grad(actual, data, retain_graph=True),
            torch.autograd.grad(expected, data),
            strict=True,
        ):
            assert_close(a, b, rtol=1e-12, atol=1e-12)


def test_structured_solve_jax_derivatives():
    data = tuple(map(jnp.asarray, example(n=5, state=4, rank=2)))
    diagonal = jnp.linspace(2.0, 3.0, 5)

    def actual(w, left, right, b, c, x, d):
        operator = semiseparable_triangular(
            d, c, b, diagonal_low_rank_transitions(w, left, right), chunk_size=3
        )
        return value(stx.solve(operator, x))

    def reference(w, left, right, b, c, x, d):
        a = w[:, :, None] * jnp.eye(4) - left @ right.swapaxes(-1, -2)
        matrix = dense_recurrence(a, b, c, jnp.eye(5), xp=jnp)
        matrix += jnp.diag(d - jnp.sum(b * c, axis=1))
        return jnp.linalg.solve(matrix, x)

    data += (diagonal,)
    batch = tuple(jnp.broadcast_to(a, (2, 2, *a.shape)) for a in data)
    actual, reference = (jax.jit(jax.vmap(jax.vmap(f))) for f in (actual, reference))
    assert_close(actual(*batch), reference(*batch), rtol=1e-12, atol=1e-12)
    for a, b in zip(
        jax.grad(lambda *a: jnp.sum(actual(*a) ** 2), argnums=tuple(range(7)))(*batch),
        jax.grad(lambda *a: jnp.sum(reference(*a) ** 2), argnums=tuple(range(7)))(*batch),
        strict=True,
    ):
        assert_close(a, b, rtol=1e-12, atol=1e-12)
    direction = tuple(jnp.ones_like(a) * 0.01 for a in batch)
    assert_close(
        jax.jvp(actual, batch, direction)[1],
        jax.jvp(reference, batch, direction)[1],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.torch
def test_householder_torch_derivatives():
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        w, y, _, b, c, x = example(n=5, state=4, rank=2)
        data = tuple(
            torch.tensor(a, requires_grad=True) for a in (w[:, 0], np.full((4, 2), 1.8), y, b, c, x)
        )
        alpha, beta, y, b, c, x = data
        actual = value(
            stx.apply(
                causal_state_space(householder_transitions(y, beta, alpha), b, c, chunk_size=3), x
            )
        )
        eye = torch.eye(4, dtype=b.dtype)
        a = (eye - beta[:, 0, None, None] * y[:, :, 0, None] * y[:, None, :, 0]) @ (
            eye - beta[:, 1, None, None] * y[:, :, 1, None] * y[:, None, :, 1]
        )
        expected = dense_recurrence(alpha[:, None, None] * a, b, c, x, xp=torch)
        for p, q in zip(
            torch.autograd.grad((actual**2).sum(), data, retain_graph=True),
            torch.autograd.grad((expected**2).sum(), data),
            strict=True,
        ):
            assert_close(p, q, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("n,state,rank", ((0, 3, 1), (1, 3, 1), (5, 3, 0)))
def test_empty_structured_dimensions(arrays, n, state, rank):
    w = np.ones((max(0, n - 1), state))
    u = np.zeros((max(0, n - 1), state, rank))
    b = np.ones((n, state)) * 0.1
    op = causal_state_space(
        diagonal_low_rank_transitions(*map(arrays, (w, u, u))),
        arrays(b),
        arrays(b),
        2.0,
        chunk_size=3,
    )
    x = np.ones((n, 2))
    matrix = (
        dense_recurrence(w[:, :, None] * np.eye(state), b, b, np.eye(n), direct=2)
        if n
        else np.zeros((0, 0))
    )
    assert_close(value(stx.apply(op, arrays(x))), matrix @ x, rtol=1e-12, atol=1e-12)
    assert_close(
        value(stx.solve(op, arrays(x))), np.linalg.solve(matrix, x), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    *representative_cases(
        ("form", ("scalar", "negative", "householder", "diagonal")), ("chunk", (1, 4, 16))
    )
)
def test_four_transition_forms_smoke(arrays, chunk, form):
    test_four_transition_forms(arrays, chunk, form)


@pytest.mark.parametrize(
    *representative_cases(("complex_", (False, True)), ("dense_steps", (False, True)))
)
def test_logdet_generator_jax_gradient_smoke(dense_steps, complex_):
    test_logdet_generator_jax_gradient(dense_steps, complex_)


@pytest.mark.parametrize(*representative_cases(("dense_steps", (False, True))))
def test_hadamard_and_subsequence_smoke(arrays, dense_steps):
    test_hadamard_and_subsequence(arrays, dense_steps)


@pytest.mark.parametrize(*representative_cases(("dense_steps", (False, True))))
def test_independent_upper_logdet_gradient_smoke(dense_steps):
    test_independent_upper_logdet_gradient(dense_steps)


@pytest.mark.parametrize(*representative_cases(("n,state,rank", ((0, 3, 1), (1, 3, 1), (5, 3, 0)))))
def test_empty_structured_dimensions_smoke(arrays, n, state, rank):
    test_empty_structured_dimensions(arrays, n, state, rank)


@use_backend("numpy")
def test_low_rank_principal_selection():
    u = np.full((3, 1), 0.1)
    z = np.full((2, 1, 1), 0.1)
    steps = diagonal_low_rank_transitions(np.full((2, 1), 0.8), z, z)
    a = semiseparable(np.ones(3), u, u, stx.positive_definite, transitions=steps)
    compact = stx.apply(a, np.ones(3))
    assert "apply_semiseparable_structured" in stx.explain(compact, limits=LIMITS)
    s = stx.selection(np.array([0, 2]), 3, distinct=True)
    selected = stx.apply(s @ a @ s.H, np.ones(2))
    for limits in (stx.Limits(), LIMITS):
        result = stx.compute(selected, limits=limits)
        assert_close(result, [1.006241, 1.006241], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("side", ("lower", "upper", "both"))
@use_backend("numpy")
def test_low_rank_independent_sides(side):
    w, left, right, b, c, x = example(n=7, state=2, complex_=True)
    d = np.arange(3.0, 10.0)
    lower = diagonal_low_rank_transitions(w, left, right)
    upper = diagonal_low_rank_transitions(w, right, left)
    a = semiseparable(
        d,
        c,
        b,
        transitions=w if side == "upper" else lower,
        upper_u=b,
        upper_v=c,
        upper_transitions=w if side == "lower" else upper,
    )
    t = z = w[:, :, None] * np.eye(2)
    if side != "upper":
        t = t - left @ right.conj().swapaxes(-1, -2)
    if side != "lower":
        z = z - right @ left.conj().swapaxes(-1, -2)
    eye = np.eye(len(d))
    below = dense_recurrence(t, b, c, eye)
    above = dense_recurrence(z[::-1], c[::-1], b[::-1], eye)[::-1, ::-1]
    matrix = np.diag(d) + np.tril(below, -1) + np.triu(above, 1)
    indices = np.array([0, 2, 6])
    s = stx.selection(indices, len(d), distinct=True)
    for op, ref in ((a, matrix), (a.T, matrix.T), (a.H, matrix.conj().T)):
        selected = stx.compute(stx.apply(s @ op @ s.H, x[:3]))
        assert_close(selected, ref[np.ix_(indices, indices)] @ x[:3], rtol=1e-12, atol=1e-12)
        assert_close(stx.compute(stx.solve(op, x)), np.linalg.solve(ref, x), rtol=1e-12, atol=1e-12)
        assert_close(stx.compute(stx.slogdet(op)), np.linalg.slogdet(ref), rtol=1e-12, atol=1e-12)


def low_rank_example(scale=1.0):
    w, left, right, b, c, x = example(n=8, state=2)
    left *= scale
    d = np.arange(3.0, 11.0)
    steps = diagonal_low_rank_transitions(w, left, right)
    a = semiseparable(d, c, b, stx.positive_definite, transitions=steps)
    dense = w[:, :, None] * np.eye(2) - left @ right.swapaxes(-1, -2)
    return a, dense_semiseparable(d, c, b, dense), x[:, 0]


@pytest.mark.parametrize("indices", ([2, 0, 5], [1, 1, 5], [0, 3, 8]))
@use_backend("numpy")
def test_low_rank_invalid_selection(indices):
    a, _, x = low_rank_example()
    s = stx.selection(np.array(indices), len(x), distinct=True)
    result = stx.results(stx.apply(s @ a @ s.H, x[:3]))
    assert np.all(result.status == stx.Status.VIOLATED)
    assert np.isnan(result.value).all()


def check_expansion_limits(query, n, state):
    entries = (n - 1) * state**2
    for limits in (
        stx.Limits(max_stored_entries=entries - 1),
        stx.Limits(max_dense_entries=entries - 1),
    ):
        with pytest.raises(stx.PlanningError):
            stx.plan(query, limits=limits)


@pytest.mark.parametrize("operation", ("solve", "logdet", "slogdet", "inverse_diagonal"))
@use_backend("numpy")
def test_low_rank_factorization(operation):
    a, matrix, x = low_rank_example()
    query, expected = {
        "solve": (stx.solve(a, x), np.linalg.solve(matrix, x)),
        "logdet": (stx.logdet(a), np.linalg.slogdet(matrix)[1]),
        "slogdet": (stx.slogdet(a), np.linalg.slogdet(matrix)),
        "inverse_diagonal": (stx.diagonal(stx.inv(a)), np.diag(np.linalg.inv(matrix))),
    }[operation]
    assert_close(stx.compute(query), expected, rtol=1e-12, atol=1e-12)
    check_expansion_limits(query, len(x), 2)


@pytest.mark.parametrize("operation", ("shift", "bands", "sum", "product", "hadamard"))
@use_backend("numpy")
def test_low_rank_composites(operation):
    a, matrix, x = low_rank_example()
    b, other, _ = low_rank_example(scale=-0.5)
    band = np.full(len(x) - 1, 0.2)
    op, ref = {
        "shift": (a + stx.diag(x), matrix + np.diag(x)),
        "bands": (a + stx.banded([band], (-1,)), matrix + np.diag(band, -1)),
        "sum": (a + b, matrix + other),
        "product": (a @ a, matrix @ matrix),
        "hadamard": (stx.tensor_ops.multiply(a, a), matrix * matrix),
    }[operation]
    assert_close(stx.compute(stx.apply(op, x)), ref @ x, rtol=1e-12, atol=1e-12)
    solve = stx.solve(op, x)
    assert_close(stx.compute(solve), np.linalg.solve(ref, x), rtol=1e-12, atol=1e-12)
    check_expansion_limits(solve, len(x), 2)


@pytest.mark.parametrize("n", (0, 1))
@use_backend("numpy")
def test_low_rank_short_sequences(n):
    u = np.ones((n, 2))
    left = np.empty((0, 2, 1))
    t = diagonal_low_rank_transitions(np.empty((0, 2)), left, left)
    a = semiseparable(np.full(n, 2.0), u, u, stx.positive_definite, transitions=t)
    s = stx.selection(np.arange(n), n, distinct=True)
    x = np.ones(n)
    for query, expected in (
        (stx.solve(a, x), x / 2),
        (stx.logdet(a), n * np.log(2)),
        (stx.apply(s @ a @ s.H, x), 2 * x),
    ):
        assert_close(stx.compute(query), expected, rtol=1e-12, atol=1e-12)


def low_rank_losses(xp, operation, b, c, x):
    d = xp.asarray(np.arange(3.0, 8.0))

    def actual(w, left, right):
        steps = diagonal_low_rank_transitions(w, left, right)
        a = semiseparable(d, c, b, stx.positive_definite, transitions=steps)
        if operation == "logdet":
            return stx.compute(stx.logdet(a))
        if operation == "slogdet":
            return stx.compute(stx.slogdet(a))[1]
        query = stx.solve(a, x) if operation == "solve" else stx.apply(a, x)
        return xp.sum(stx.compute(query) ** 2)

    def reference(w, left, right):
        t = w[:, :, None] * xp.eye(2, dtype=w.dtype) - left @ right.swapaxes(-1, -2)
        a = dense_semiseparable(d, c, b, t, xp=xp)
        if operation in ("logdet", "slogdet"):
            return xp.linalg.slogdet(a)[1]
        y = xp.linalg.solve(a, x) if operation == "solve" else a @ x
        return xp.sum(y**2)

    return actual, reference


@pytest.mark.parametrize("operation", ("logdet", "slogdet", "solve", "apply"))
def test_low_rank_jax_derivatives(operation):
    w, left, right, b, c, x = map(jnp.asarray, example(n=5, state=2))
    data = w, left, right
    direction = tuple(0.01 * jnp.ones_like(a) for a in data)
    actual, reference = low_rank_losses(jnp, operation, b, c, x)
    assert_close(
        jax.jvp(actual, data, direction),
        jax.jvp(reference, data, direction),
        rtol=1e-11,
        atol=1e-11,
    )
    assert_close(
        jax.grad(actual, argnums=(0, 1, 2))(*data),
        jax.grad(reference, argnums=(0, 1, 2))(*data),
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.torch
@pytest.mark.parametrize("operation", ("logdet", "slogdet", "solve", "apply"))
def test_low_rank_torch_derivatives(operation):
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        w, left, right, b, c, x = map(torch.asarray, example(n=5, state=2))
        data = tuple(a.requires_grad_() for a in (w, left, right))
        actual, reference = low_rank_losses(torch, operation, b, c, x)
        assert_close(
            torch.autograd.grad(actual(*data), data),
            torch.autograd.grad(reference(*data), data),
            rtol=1e-11,
            atol=1e-11,
        )
