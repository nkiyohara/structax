"""Selected grid actions and weighted updates against dense references."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_selected_rectangular_kronecker_and_its_adjoint(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = torch.from_numpy
    else:
        array = jnp.asarray
    rng = np.random.default_rng(75)
    a = rng.normal(size=(7, 9)) + 1j * rng.normal(size=(7, 9))
    b = rng.normal(size=(11, 8))
    rows, cols = np.array([31, 31, 75, 9]), np.array([70, 2, 70, 19, 50])
    r, s = stx.selection(array(rows), 77), stx.selection(array(cols), 72)
    first, second = array(a), array(b)
    if backend == "torch":
        first.requires_grad_(True)
    op = r @ stx.kron(stx.dense(first), stx.dense(second)) @ s.H
    x, y = rng.normal(size=(5, 2)), rng.normal(size=4)
    queries = op @ array(x), op.H @ array(y), stx.diagonal(op)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
    assert "apply_selected_kronecker" in plan.explain()
    reference = np.kron(a, b)[np.ix_(rows, cols)]
    references = reference @ x, reference.conj().T @ y, np.diag(reference)
    answers = plan.results(queries)
    for answer, expected in zip(answers, references, strict=True):
        assert answer.ok
        value = answer.value.detach() if backend == "torch" else answer.value
        np.testing.assert_allclose(value, expected, atol=1e-12)
    if backend == "torch":
        dense = torch.kron(first, second)[array(rows)[:, None], array(cols)]
        result = dense @ array(x).to(first.dtype)
        observed = torch.autograd.grad(answers[0].value.real.sum(), first)[0]
        expected_grad = torch.autograd.grad(result.real.sum(), first)[0]
        torch.testing.assert_close(observed, expected_grad)


def test_selected_kronecker_diagonal_on_a_large_grid():
    indices = jnp.array([300_007, 9, 300_007, 999_899])
    r = stx.selection(indices, 1_000_000)
    a = jnp.arange(1000.0)
    b = 1 + a / 100
    query = stx.diagonal(r @ stx.kron(stx.diag(a), stx.diag(b)) @ r.H)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "diagonal_selected_kronecker" in plan.explain()
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, a[indices // 1000] * b[indices % 1000])


@pytest.mark.slow
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("inverse", [False, True])
def test_weighted_selection_shares_a_core_with_conditional_samples(complex_values, inverse):
    d, r, c = weighted_selection(complex_values)
    picks = np.array([0, 1, 1, 2, 1, 0, 2, 2, 0, 2, 1, 0])
    key = jax.random.key(47)
    diagonal = stx.diag(jnp.asarray(d, dtype=c.dtype), stx.positive_definite)
    middle = stx.dense(jnp.asarray(c), stx.hermitian)
    selection = stx.selection(jnp.asarray(picks), r.shape[1])
    matrix = stx.assume(diagonal + selection @ middle @ selection.H, stx.positive_definite)
    covariance = stx.inv(matrix) if inverse else matrix
    b = jnp.sin(jnp.arange(d.size, dtype=d.dtype))
    queries = (
        stx.solve(matrix, b),
        stx.logdet(matrix),
        stx.slogdet(matrix),
        stx.diagonal(matrix),
        stx.sample(covariance, key, num_samples=5),
    )
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=c.size))
    solution, logdet, signed, diag, draw = plan.results(queries)
    reference = np.diag(d) + r @ c @ r.T
    phase, magnitude = np.linalg.slogdet(reference)
    assert all(answer.ok for answer in (solution, logdet, signed, diag, draw))
    np.testing.assert_allclose(solution.value, np.linalg.solve(reference, b), atol=3e-13)
    np.testing.assert_allclose(logdet.value, magnitude)
    np.testing.assert_allclose(signed.value, (phase, magnitude))
    np.testing.assert_allclose(diag.value, np.diag(reference))
    np.testing.assert_allclose(
        draw.value, conditional_draw(d, r, c, key, count=5, inverse=inverse), atol=2e-13
    )
    sample_rule = "sample_inverse_whitened_update" if inverse else "sample_whitened_update"
    assert sample_rule in plan.explain()
    factorizations = [ins for ins in plan._program.body if ins.op in ("cholesky", "lu", "eigh")]
    assert [(ins.op, ins.outputs[0].shape) for ins in factorizations] == [("cholesky", c.shape)]


def weighted_selection(complex_values):
    d = np.linspace(1.3, 2.4, 12)
    r = np.eye(4)[[0, 1, 1, 2, 1, 0, 2, 2, 0, 2, 1, 0]]
    # The update is singular and indefinite. One selection column is also inactive.
    u = np.array([0.2, -0.3, 0.4, 0.16])
    v = np.array([0.07, 0.1, -0.13, 0.3])
    if complex_values:
        u = u + 1j * v[::-1]
        v = v - 0.5j * u[::-1]
    return d, r, np.outer(u, u.conj()) - np.outer(v, v.conj())


def conditional_draw(d, r, c, key, count, inverse):
    """Dense reference using an orthogonal projector in whitened coordinates."""
    base_key, core_key = jax.random.split(key)
    base_noise = np.asarray(jax.random.normal(base_key, (d.size, count), dtype=c.dtype))
    core_noise = np.asarray(jax.random.normal(core_key, (c.shape[0], count), dtype=c.dtype))
    whitened = r / np.sqrt(d[:, None])
    norms = np.linalg.norm(whitened, axis=0)
    unit = whitened / np.where(norms > 0, norms, 1)
    small = np.eye(c.shape[0]) + norms[:, None] * c * norms[None, :]
    root = np.linalg.cholesky(small)
    if inverse:
        updated = np.linalg.solve(root.conj().T, core_noise)
        scale = 1 / np.sqrt(d)
    else:
        updated = root @ core_noise
        scale = np.sqrt(d)
    complement = np.eye(d.size) - unit @ unit.T
    return scale[:, None] * (complement @ base_noise + unit @ updated)


@pytest.mark.parametrize("left_rank,right_rank", [(3, 2), (2, 3)])
def test_weighted_noncongruent_update_with_a_singular_rectangular_middle(left_rank, right_rank):
    rng = np.random.default_rng(71)
    d = 2 + rng.uniform(size=13)
    u = rng.normal(size=(13, left_rank)) + 1j * rng.normal(size=(13, left_rank))
    v = rng.normal(size=(13, right_rank))
    c = np.outer(0.01 * np.arange(1, left_rank + 1), np.arange(1, right_rank + 1))
    matrix = stx.diag(jnp.asarray(d)) + stx.dense(jnp.asarray(u)) @ stx.dense(c) @ stx.dense(v).H
    b = jnp.arange(d.size) / d.size
    queries = stx.solve(matrix, b), stx.slogdet(matrix)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=4))
    solution, determinant = plan.results(queries)
    reference = np.diag(d) + u @ c @ v.conj().T
    assert solution.ok and determinant.ok
    np.testing.assert_allclose(solution.value, np.linalg.solve(reference, b), atol=1e-13)
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(reference))
    factorizations = [ins for ins in plan._program.body if ins.op in ("cholesky", "lu", "eigh")]
    assert [(ins.op, ins.outputs[0].shape) for ins in factorizations] == [("lu", (2, 2))]


def test_selected_kronecker_action_jit_jvp_and_vjp():
    rows, cols = jnp.array([3, 15, 3, 30]), jnp.array([10, 20, 39, 20, 1])
    first = jnp.arange(20.0).reshape(4, 5) / 20 + 0.15j
    second = jnp.sin(jnp.arange(64.0).reshape(8, 8))
    x = jnp.array([0.2, 1.0, -0.7, 0.3, 0.1])
    dx = jnp.cos(first.real) + 1j * jnp.sin(first.real)
    cotangent = jnp.array([0.3j, 1.0, -0.5j, 0.7])

    def selected(a):
        r, s = stx.selection(rows, 32), stx.selection(cols, 40)
        op = r @ stx.kron(stx.dense(a), stx.dense(second)) @ s.H
        return stx.compute(op @ x, limits=stx.Limits(max_dense_entries=0))

    def dense(a):
        return jnp.kron(a, second)[rows[:, None], cols] @ x

    primal, tangent = jax.jit(lambda a, da: jax.jvp(selected, (a,), (da,)))(first, dx)
    dense_primal, dense_tangent = jax.jvp(dense, (first,), (dx,))
    np.testing.assert_allclose(primal, dense_primal, atol=1e-13)
    np.testing.assert_allclose(tangent, dense_tangent, atol=1e-13)
    np.testing.assert_allclose(
        jax.vjp(selected, first)[1](cotangent)[0],
        jax.vjp(dense, first)[1](cotangent)[0],
        atol=1e-13,
    )


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.slow
def test_weighted_solve_determinant_and_diagonal_derivatives(complex_values):
    _check_weighted_derivatives(complex_values)


@pytest.mark.parametrize("complex_values", [False, True])
def test_weighted_derivatives_smoke(complex_values):
    _check_weighted_derivatives(complex_values, small=True)


def _check_weighted_derivatives(complex_values, *, small=False):
    d, r, c = map(jnp.asarray, weighted_selection(complex_values))
    if small:
        d, r, c = d[:3], r[:3, :3], c[:3, :3]
    delta = jnp.diag(jnp.linspace(-0.04, 0.02, r.shape[1])).astype(c.dtype)
    b = jnp.cos(jnp.arange(d.size, dtype=d.dtype))

    def structured(t):
        selection = stx.selection(jnp.argmax(r, axis=1), r.shape[1])
        base = stx.diag((d + 0.1 * t).astype(c.dtype), stx.positive_definite)
        middle = stx.dense(c + t * delta, stx.hermitian)
        a = stx.assume(base + selection @ middle @ selection.H, stx.positive_definite)
        queries = stx.solve(a, b), stx.logdet(a), stx.slogdet(a), stx.diagonal(a)
        solve, log, signed, diag = stx.compute(queries, limits=stx.Limits(max_dense_entries=c.size))
        return solve, log, signed[0], signed[1], diag

    def dense(t):
        a = jnp.diag(d + 0.1 * t) + r @ (c + t * delta) @ r.T
        phase, log = jnp.linalg.slogdet(a)
        return jnp.linalg.solve(a, b), log, phase, log, jnp.diag(a)

    t, direction = jnp.asarray(0.23), jnp.asarray(0.7)
    primals, tangents = jax.jvp(structured, (t,), (direction,))
    compare_outputs(primals, jax.jvp(dense, (t,), (direction,))[0])
    compare_outputs(tangents, jax.jvp(dense, (t,), (direction,))[1])
    cotangents = tuple(jnp.full_like(x, 0.3) for x in primals)
    np.testing.assert_allclose(
        jax.vjp(structured, t)[1](cotangents)[0], jax.vjp(dense, t)[1](cotangents)[0], atol=1e-12
    )


def compare_outputs(actual, expected):
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-12)


@pytest.mark.parametrize("inverse", [False, True])
def test_conditional_sample_derivative_keeps_the_same_draws(inverse):
    d, r, c = map(jnp.asarray, weighted_selection(True))
    delta = jnp.diag(jnp.linspace(-0.03, 0.02, r.shape[1])).astype(c.dtype)
    key = jax.random.key(48)
    base_key, core_key = jax.random.split(key)
    z = jax.random.normal(base_key, (d.size,), dtype=c.dtype)
    w = jax.random.normal(core_key, (r.shape[1],), dtype=c.dtype)

    def sample(t):
        selection = stx.selection(jnp.argmax(r, axis=1), r.shape[1])
        base = stx.diag((d + t * 0.1).astype(c.dtype), stx.positive_definite)
        middle = stx.dense(c + t * delta, stx.hermitian)
        update = (selection @ middle @ selection.H) * (1 + 0.2 * t)
        matrix = stx.assume(base + update, stx.positive_definite)
        covariance = stx.inv(matrix) if inverse else matrix
        return stx.compute(stx.sample(covariance, key), limits=stx.Limits(max_dense_entries=c.size))

    def reference(t):
        scale = jnp.sqrt(d + 0.1 * t)
        whitened = r / scale[:, None]
        present = r.sum(axis=0) > 0
        square = jnp.sum(whitened**2, axis=0)
        norms = jnp.sqrt(jnp.where(present, square, 1))
        unit = whitened / norms
        g = jnp.where(present, norms, 0)
        small = jnp.eye(r.shape[1]) + (1 + 0.2 * t) * g[:, None] * (c + t * delta) * g
        root = jnp.linalg.cholesky(small)
        updated = jnp.linalg.solve(root.conj().T, w) if inverse else root @ w
        projected = (jnp.eye(d.size) - unit @ unit.T) @ z + unit @ updated
        return projected / scale if inverse else projected * scale

    t, direction = jnp.asarray(0.3), jnp.asarray(0.5)
    compare_outputs(jax.jvp(sample, (t,), (direction,)), jax.jvp(reference, (t,), (direction,)))

    def objective(f, t):
        return jnp.real(jnp.sum(f(t)))

    np.testing.assert_allclose(
        jax.grad(objective, argnums=1)(sample, t),
        jax.grad(objective, argnums=1)(reference, t),
        atol=1e-12,
    )


@pytest.mark.torch
def test_torch_weighted_update_gradients():
    torch = pytest.importorskip("torch")
    d, r, c = map(torch.from_numpy, weighted_selection(True))
    delta = torch.diag(torch.linspace(-0.03, 0.02, r.shape[1], dtype=d.dtype))
    t = torch.tensor(0.15, dtype=d.dtype, requires_grad=True)
    b = torch.arange(d.numel(), dtype=d.dtype).to(c.dtype) / d.numel()
    middle = c + t * delta
    weights = d + 0.2 * t
    selection = stx.selection(r.argmax(dim=1), r.shape[1])
    base = stx.diag(weights.to(c.dtype), stx.positive_definite)
    a = stx.assume(
        base + selection @ stx.dense(middle, stx.hermitian) @ selection.H, stx.positive_definite
    )
    key = torch.tensor(49, dtype=torch.int64)
    queries = stx.solve(a, b), stx.logdet(a), stx.diagonal(a), stx.sample(stx.inv(a), key)
    solve, logdet, diag, draw = stx.results(queries, limits=stx.Limits(max_dense_entries=c.numel()))
    assert all(answer.ok for answer in (solve, logdet, diag, draw))
    observed = torch.autograd.grad(
        solve.value.real.sum() + logdet.value + diag.value.real.sum() + draw.value.real.sum(),
        t,
        retain_graph=True,
    )[0]
    real_selection = r.to(c.dtype)
    a_dense = torch.diag(weights.to(c.dtype)) + real_selection @ middle @ real_selection.mH
    expected = torch.autograd.grad(
        torch.linalg.solve(a_dense, b).real.sum()
        + torch.linalg.slogdet(a_dense).logabsdet
        + a_dense.diagonal().real.sum()
        + torch_conditional_draw(torch, weights, r, middle, key).real.sum(),
        t,
    )[0]
    torch.testing.assert_close(observed, expected, atol=1e-12, rtol=1e-12)


def torch_conditional_draw(torch, weights, r, middle, key):
    def normal(size, key):
        generator = torch.Generator().manual_seed(int(key))
        return torch.randn(size, dtype=middle.dtype, generator=generator)

    base_key, core_key = stx.kernels.split_key(key, count=2)
    noise = normal(r.shape[0], base_key)
    core_noise = normal(r.shape[1], core_key)
    whitened = r / weights.sqrt()[:, None]
    present = r.sum(dim=0) > 0
    norms = torch.where(present, whitened.square().sum(dim=0), 1).sqrt()
    unit = (whitened / norms).to(middle.dtype)
    norms = torch.where(present, norms, 0)
    small = torch.eye(r.shape[1], dtype=middle.dtype) + norms[:, None] * middle * norms
    root = torch.linalg.cholesky(small)
    updated = torch.linalg.solve_triangular(root.mH, core_noise[:, None], upper=True)[:, 0]
    return (noise + unit @ (updated - unit.mH @ noise)) / weights.sqrt()


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("bits", [32, 64])
def test_grid_indices_keep_unsigned_precision_without_allocating_the_grid(backend, bits):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = torch.from_numpy
    else:
        array = jnp.asarray
    large = 2 ** (bits - 1) if bits == 64 else 2**32 - 2
    width = large // 2 + 3
    rows = np.array([large, large + 1, 5], dtype=f"uint{bits}")
    cols = rows[[1, 0, 2]]
    axis = np.array([[2.0, -0.5], [1.5, 3.0]], dtype=np.float32)
    x = np.array([0.4, 0.2, 0.8], dtype=np.float32)
    with jax.enable_x64(bits == 64):
        r, s = (stx.selection(array(picks), 2 * width) for picks in (rows, cols))
        grid = stx.kron(stx.identity(width), stx.dense(array(axis)))
        queries = r @ grid @ s.H @ array(x), stx.diagonal(r @ grid @ r.H)
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0, max_stored_entries=1000))
        action, diagonal = plan.results(queries)
    matching = rows[:, None] // 2 == cols // 2
    sample = np.where(matching, axis[rows[:, None] % 2, cols % 2], 0)
    assert action.ok and diagonal.ok
    np.testing.assert_allclose(action.value, sample @ x)
    np.testing.assert_array_equal(diagonal.value, np.diag(axis)[rows % 2])


def test_nested_selected_grid_is_solved_in_the_smaller_latent_space():
    weights = np.linspace(1.1, 2, 17)
    a, b = np.linspace(0.4, 1.2, 19), np.linspace(0.7, 1.3, 20)
    picks = np.array([6, 310, 310, 164])
    latent = stx.selection(jnp.asarray(picks), a.size * b.size)
    grid = stx.kron(stx.diag(a, stx.positive_definite), stx.diag(b, stx.positive_definite))
    observed = np.arange(weights.size) % picks.size
    r = stx.selection(jnp.asarray(observed), picks.size)
    matrix = stx.diag(weights, stx.positive_definite) + r @ latent @ grid @ latent.H @ r.H
    queries = stx.solve(matrix, jnp.asarray(weights)), stx.logdet(matrix), stx.diagonal(matrix)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=picks.size**2))
    x, log, diagonal = plan.results(queries)
    grid_dense = np.kron(np.diag(a), np.diag(b))
    mapped = picks[observed]
    dense = np.diag(weights) + grid_dense[np.ix_(mapped, mapped)]
    assert x.ok and log.ok and diagonal.ok
    assert "apply_selected_kronecker" in plan.explain()
    np.testing.assert_allclose(x.value, np.linalg.solve(dense, weights))
    np.testing.assert_allclose(log.value, np.linalg.slogdet(dense)[1])
    np.testing.assert_allclose(diagonal.value, np.diag(dense))


@pytest.mark.parametrize("middle", [np.diag([-2.0, -2.0]), np.array([[0.0, 0.5], [0.0, 0.0]])])
def test_invalid_positive_definite_promises_are_reported_on_the_small_core(middle):
    r = stx.selection(jnp.arange(8) % 2, 2)
    covariance = stx.assume(stx.identity(8) + r @ stx.dense(middle) @ r.H, stx.positive_definite)
    queries = stx.logdet(covariance), stx.sample(covariance, jax.random.key(7))
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=4))
    for answer in plan.results(queries):
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value).all()


def test_generic_hermitian_weighted_update_logdet():
    rng = np.random.default_rng(33)
    u = rng.normal(size=(15, 3))
    c = np.diag([-0.03, 0.02, 0])
    d = np.linspace(1.5, 3.0, u.shape[0])
    basis = stx.dense(jnp.asarray(u))
    matrix = stx.diag(d, stx.positive_definite) + basis @ stx.dense(c, stx.hermitian) @ basis.H
    query = stx.logdet(matrix)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=9))
    assert "logdet_lowrank_update" in plan.explain()
    answer = plan.results(query)
    assert answer.ok
    dense = np.diag(d) + u @ c @ u.T
    np.testing.assert_allclose(answer.value, np.linalg.slogdet(dense)[1], rtol=1e-12)


def test_a_weighted_adjoint_can_use_the_dense_sampling_fallback():
    picks = jnp.arange(6) % 2
    r = stx.selection(picks, 2)
    right = r * jnp.asarray(0.2 + 0j)
    c = jnp.array([1.0, 2.0])
    covariance = stx.assume(stx.identity(6) + r @ stx.diag(c) @ right.H, stx.positive_definite)
    key = jax.random.key(19)
    answer = stx.results(stx.sample(covariance, key), limits=stx.Limits(max_dense_entries=36))
    rows = np.eye(2)[picks]
    dense = np.eye(6) + 0.2 * (rows @ np.diag(c) @ rows.T)
    noise = jax.random.normal(key, (6,), dtype=jnp.complex128)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.cholesky(dense) @ noise)


@pytest.mark.parametrize(
    *representative_cases(("inverse", [False, True]), ("complex_values", [False, True]))
)
def test_weighted_selection_shares_a_core_with_conditional_samples_smoke(complex_values, inverse):
    test_weighted_selection_shares_a_core_with_conditional_samples(complex_values, inverse)
