"""Slice 3s-4: a sparse matrix stored by coordinates.

References are formed densely here, by adding each value at its coordinates, so that
duplicates add as they do in the operator.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(41)

m, n, nnz = 7, 5, 16

rows = jnp.asarray(rng.integers(0, m, nnz))

cols = jnp.asarray(rng.integers(0, n, nnz))

rows = rows.at[:2].set(3)

cols = cols.at[:2].set(2)  # one coordinate appears twice

values = jnp.asarray(rng.standard_normal(nnz))


def dense(values, rows, cols, shape):
    matrix = np.zeros(shape, dtype=np.asarray(values).dtype)
    np.add.at(matrix, (np.asarray(rows), np.asarray(cols)), np.asarray(values))
    return matrix


def square(size=8, entries=24, dtype=np.float64, *, array=jnp.asarray):
    """A Hermitian sparse matrix whose diagonal dominates, so it is positive definite;
    the diagonal is stored as entries like any other, and some coordinates repeat."""
    rng = np.random.default_rng(41)
    r = rng.integers(0, size, entries)
    c = rng.integers(0, size, entries)
    v = rng.standard_normal(entries).astype(dtype)
    if np.dtype(dtype).kind == "c":
        v = v + 1j * rng.standard_normal(entries)
    diagonal = np.ones(size, dtype=v.real.dtype)
    np.add.at(diagonal, r, np.abs(v))
    np.add.at(diagonal, c, np.abs(v))
    rows = np.concatenate([r, c, np.arange(size)])
    cols = np.concatenate([c, r, np.arange(size)])
    values = np.concatenate([v, v.conj(), diagonal])
    return array(values), array(rows), array(cols), (size, size)


reference = dense(values, rows, cols, (m, n))


def stored():
    return sx.sparse(values, rows, cols, (m, n))


@pytest.mark.parametrize("orientation", ["plain", "T", "H"])
@pytest.mark.parametrize("columns", [False, True])
def test_the_action_adds_duplicates(orientation, columns):
    A = stored()
    operator = {"plain": A, "T": A.T, "H": A.H}[orientation]
    matrix = {"plain": reference, "T": reference.T, "H": reference.conj().T}[orientation]
    shape = (matrix.shape[1], 3) if columns else (matrix.shape[1],)
    x = jnp.asarray(rng.standard_normal(shape))
    answer = sx.compute(operator @ x, limits=sx.Limits(form=0))
    assert answer.ok
    np.testing.assert_allclose(answer.value, matrix @ np.asarray(x), atol=1e-12)


def test_complex_values_conjugate_under_the_adjoint():
    v = values + 1j * jnp.asarray(rng.standard_normal(nnz))
    B = sx.sparse(v, rows, cols, (m, n))
    y = jnp.asarray(rng.standard_normal(m))
    answer = sx.compute(B.H @ y, limits=sx.Limits(form=0))
    np.testing.assert_allclose(answer.value, dense(v, rows, cols, (m, n)).conj().T @ y)


def test_no_entries():
    empty = jnp.zeros(0, dtype=jnp.int64)
    B = sx.sparse(jnp.zeros(0), empty, empty, (3, 4))
    answer = sx.compute(B @ jnp.ones(4), limits=sx.Limits(form=0))
    assert answer.ok
    np.testing.assert_array_equal(answer.value, np.zeros(3))


def test_diagonal_and_trace_in_one_pass_over_the_entries():
    v, r, c, shape = square()
    B = sx.sparse(v, r, c, shape)
    queries = sx.diagonal(B), sx.trace(B)
    plan = sx.plan(queries, limits=sx.Limits(form=0))
    text = plan.explain()
    assert "trace_from_diagonal" in text and "diagonal_sparse" in text
    assert sum(step.op == "scatter_add" for step in plan.program.body) == 1
    diagonal, trace = plan(queries)
    assert diagonal.ok and trace.ok
    matrix = dense(v, r, c, shape)
    np.testing.assert_allclose(diagonal.value, np.diag(matrix))
    np.testing.assert_allclose(trace.value, np.trace(matrix))


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("shape", [(3, 5), (5, 3)])
def test_rectangular_diagonal_adds_repeats_in_each_orientation(backend, shape):
    array = jnp.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    v = array(np.array([2 + 3j, -1 + 4j, np.nan, 6 - 3j]))
    r = array([1, 1, shape[0] - 1, 0])
    c = array([1, 1, shape[1] - 1, 0])
    a = sx.sparse(v, r, c, shape)
    matrices = (a, a.T, a.H, a.T.H)
    answers = sx.compute(tuple(map(sx.diagonal, matrices)), limits=sx.Limits(form=0))
    expected = np.array([6 - 3j, 1 + 7j, 0])
    for answer, target in zip(answers, (expected, expected, expected.conj(), expected.conj())):
        assert answer.ok
        np.testing.assert_array_equal(answer.value, target)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_sparse_diagonal_compares_wide_unsigned_and_signed_coordinates(backend):
    array = jnp.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    with jax.enable_x64(False):
        small = array(np.array([1, 1], dtype=np.int16))
        large = array(np.array([1, 2**31 + 1], dtype=np.uint32))
        entries = array(np.array([3, 4], dtype=np.int32))
        for rows, cols, shape in ((small, large, (2, 2**32)), (large, small, (2**32, 2))):
            operator = sx.sparse(entries, rows, cols, shape)
            answer = sx.compute(sx.diagonal(operator), limits=sx.Limits(form=0))
            assert answer.ok
            np.testing.assert_array_equal(answer.value, [0, 3])


@pytest.mark.parametrize("bad", ["row", "col", "negative"])
def test_a_coordinate_outside_the_shape_is_violated(bad):
    r, c = rows, cols
    if bad == "row":
        r = r.at[4].set(m)
    elif bad == "col":
        c = c.at[4].set(n)
    else:
        r = r.at[4].set(-1)
    B = sx.sparse(values, r, c, (m, n))
    answer = sx.compute(B @ jnp.ones(n), limits=sx.Limits(form=0))
    assert answer.status == sx.Status.VIOLATED
    assert np.isnan(answer.value).all()


def test_the_norm_bound_bounds_the_two_norm():
    bound = float(stored().norm_bound())
    assert bound >= np.linalg.norm(reference, 2) * (1 - 1e-12)
    absolute = dense(np.abs(values), rows, cols, (m, n))  # duplicates add, never cancel
    one, infinity = absolute.sum(0).max(), absolute.sum(1).max()
    assert bound <= np.sqrt(one * infinity) * (1 + 1e-12) + 1e-12


def test_a_cancelling_coordinate_keeps_both_absolute_values_in_the_bound():
    a = sx.sparse([3, -2], [0, 0], [0, 0], (1, 1))
    np.testing.assert_allclose(a.norm_bound(), 5)
    np.testing.assert_array_equal(a.matvec(np.ones(1, dtype=np.int64)), [1])


@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (0, 0)])
def test_zero_dimensions_accept_empty_coordinates(shape):
    a = sx.sparse([], [], [], shape)
    assert a.norm_bound() == 0
    for matrix in (a, a.H):
        for columns in (0, 2):
            result = sx.compute(matrix @ jnp.ones((matrix.shape[1], columns)))
            assert result.ok
            np.testing.assert_array_equal(result.value, np.zeros((matrix.shape[0], columns)))


def test_sparse_constructor_validates_each_array_and_static_dimension():
    for v, r, c in (([[1]], [0], [0]), ([1], [[0]], [0]), ([1], [0], [[0]])):
        with pytest.raises(ValueError, match="rank 1"):
            sx.sparse(v, r, c, (1, 1))
    for r, c in (([True], [0]), ([0], [False]), ([0], [0.5])):
        with pytest.raises(TypeError, match="integer array"):
            sx.sparse([1], r, c, (1, 1))
    with pytest.raises(TypeError, match="cast"):
        sx.sparse([True], [0], [0], (1, 1))
    for shape in ((True, 2), (2, 1.5), np.array([2, 2])):
        with pytest.raises(TypeError, match="static nonnegative integer"):
            sx.sparse([1], [0], [0], shape)
    with pytest.raises(ValueError, match="two dimensions"):
        sx.sparse([1], [0], [0], (1,))
    with pytest.raises(ValueError, match="nonnegative"):
        sx.sparse([], [], [], (-1, 1))
    for shape in ((0, 2), (2, 0)):
        with pytest.raises(ValueError, match="empty coordinates"):
            sx.sparse([1], [0], [0], shape)
    a = sx.sparse([1], [0], [0], [np.int64(2), np.uint32(2)], sx.hermitian)
    assert a.shape == (2, 2) and sx.hermitian in a.properties


def test_entrywise_conjugation_preserves_rectangular_coordinates():
    a = sx.sparse([2 + 1j, -1j], [1, 0], [0, 2], (2, 3))
    x = jnp.array([1 - 1j, 1j, 3j])
    result = sx.compute(a.T.H @ x, limits=sx.Limits(form=0))
    assert result.ok
    np.testing.assert_array_equal(result.value, [1j * x[2], (2 - 1j) * x[0]])


def test_jitted_sparse_plan_checks_both_coordinate_arrays_and_preserves_exact_values():
    entries = jnp.array([2**53 + 1, 2, 4], dtype=jnp.int64)
    rows = jnp.array([1, 1, 2], dtype=jnp.int16)
    cols = jnp.array([1, 1, 2], dtype=jnp.uint64)
    x = jnp.ones(3, dtype=jnp.int64)

    def query(r, c):
        return sx.sparse(entries, r, c, (3, 3)) @ x

    plan = sx.plan(query(rows, cols), limits=sx.Limits(form=0))
    apply = jax.jit(lambda r, c: plan(query(r, c)))
    answer = apply(rows, cols)
    assert answer.ok
    np.testing.assert_array_equal(answer.value, [0, 2**53 + 3, 4])
    for r, c in ((rows.at[0].set(-1), cols), (rows, cols.at[2].set(2**63))):
        failed = apply(r, c)
        assert failed.status == sx.Status.VIOLATED and failed.value.dtype == jnp.int64
        np.testing.assert_array_equal(failed.value, jnp.zeros_like(x))


def test_one_plan_serves_new_entries_and_coordinates():
    query = stored() @ jnp.ones(n)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    r2 = jnp.asarray(rng.integers(0, m, nnz))
    c2 = jnp.asarray(rng.integers(0, n, nnz))
    v2 = jnp.asarray(rng.standard_normal(nnz))
    answer = plan(sx.sparse(v2, r2, c2, (m, n)) @ jnp.ones(n))
    np.testing.assert_allclose(answer.value, dense(v2, r2, c2, (m, n)) @ np.ones(n))


@pytest.fixture(params=["jax", "torch"])
def sparse_backend(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        return torch.tensor, torch.tensor
    return jnp.asarray, jax.random.key


@pytest.mark.parametrize("method", [sx.CG(rtol=1e-10), sx.GMRES(rtol=1e-10)], ids=["CG", "GMRES"])
def test_iterative_solves_without_forming(sparse_backend, method):
    array, _ = sparse_backend
    v, r, c, shape = square(array=array)
    B = sx.sparse(v, r, c, shape, sx.positive_definite)
    y = array(np.random.default_rng(42).standard_normal(shape[0]))
    x = sx.compute(sx.solve(B, y, method=method), limits=sx.Limits(form=0))
    assert x.ok
    np.testing.assert_allclose(x.value, np.linalg.solve(dense(v, r, c, shape), y), rtol=1e-8)


def test_least_squares_with_lsmr(sparse_backend):
    array, _ = sparse_backend
    A = sx.sparse(
        array(np.asarray(values)), array(np.asarray(rows)), array(np.asarray(cols)), (m, n)
    )
    y = array(np.random.default_rng(42).standard_normal(m))
    query = sx.lstsq(A, y, method=sx.LSMR(rtol=1e-12, max_iterations=400))
    x = sx.compute(query, limits=sx.Limits(form=0))
    assert x.ok
    np.testing.assert_allclose(x.value, np.linalg.lstsq(reference, y, rcond=None)[0], atol=1e-8)


def test_estimators_without_forming(sparse_backend):
    array, make_key = sparse_backend
    v, r, c, shape = square(size=30, entries=60, array=array)
    B = sx.sparse(v, r, c, shape, sx.positive_definite)
    key = make_key(3)
    matrix = dense(v, r, c, shape)
    logdet = sx.compute(
        sx.logdet(B, method=sx.SLQ(probes=64, steps=30), key=key), limits=sx.Limits(form=0)
    )
    assert logdet.ok
    exact_logdet = np.linalg.slogdet(matrix)[1]
    assert abs(logdet.value - exact_logdet) < 4 * logdet.diagnostics.standard_error + 1e-8
    trace = sx.compute(sx.trace(B, method=sx.HutchPP(30), key=key), limits=sx.Limits(form=0))
    assert trace.ok
    assert abs(trace.value - np.trace(matrix)) < 4 * trace.diagnostics.standard_error + 1e-8


def test_lanczos_finds_the_largest_eigenvalue(sparse_backend):
    array, make_key = sparse_backend
    v, r, c, shape = square(size=30, entries=60, array=array)
    B = sx.sparse(v, r, c, shape, sx.hermitian)
    query = sx.eigvals(B, k=1, method=sx.Lanczos(rtol=1e-10), key=make_key(4))
    top = sx.compute(query, limits=sx.Limits(form=0))
    assert top.ok
    largest = np.linalg.eigvalsh(dense(v, r, c, shape))[-1:]
    np.testing.assert_allclose(top.value, largest, rtol=1e-8)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_derivatives_in_the_values_and_the_vector(mode):
    x = jnp.asarray(rng.standard_normal(n))
    dv = jnp.asarray(rng.standard_normal(nnz))
    dx = jnp.asarray(rng.standard_normal(n))

    def f(v, x):
        return sx.compute(sx.sparse(v, rows, cols, (m, n)) @ x, limits=sx.Limits(form=0)).value

    def g(v, x):
        return jnp.zeros(m).at[rows].add(v * x[cols])

    if mode == "forward":
        np.testing.assert_allclose(
            jax.jvp(f, (values, x), (dv, dx))[1], jax.jvp(g, (values, x), (dv, dx))[1]
        )
    else:
        w = jnp.asarray(rng.standard_normal(m))
        grads = jax.grad(lambda v, x: jnp.vdot(w, f(v, x)), argnums=(0, 1))(values, x)
        expected = jax.grad(lambda v, x: jnp.vdot(w, g(v, x)), argnums=(0, 1))(values, x)
        for got, want in zip(grads, expected, strict=True):
            np.testing.assert_allclose(got, want)


def test_torch_sparse_action_jvp_and_plan_pullback_in_values_and_vector():
    torch = pytest.importorskip("torch")
    r, c = (torch.tensor(np.asarray(z)) for z in (rows, cols))
    v = torch.tensor(np.asarray(values), requires_grad=True)
    x = torch.linspace(0.5, 2.5, n, dtype=v.dtype, requires_grad=True)
    dv = torch.linspace(-1, 1, nnz, dtype=v.dtype)
    dx = torch.linspace(-0.5, 0.5, n, dtype=v.dtype)
    bar = torch.linspace(3, -2, m, dtype=v.dtype)

    def action(v, x):
        return sx.sparse(v, r, c, (m, n)).matvec(x)

    matrix = torch.tensor(reference)
    varied = torch.tensor(dense(dv, r, c, (m, n)))
    _, forward = torch.func.jvp(action, (v, x), (dv, dx))
    torch.testing.assert_close(forward, varied @ x + matrix @ dx)
    output = sx.compute(sx.sparse(v, r, c, (m, n)) @ x, limits=sx.Limits(form=0))
    assert output.ok
    v_bar, x_bar = torch.autograd.grad(output.value, (v, x), grad_outputs=bar)
    torch.testing.assert_close(v_bar, bar[r] * x[c])
    torch.testing.assert_close(x_bar, matrix.T @ bar)


def test_a_direct_solve_forms_through_the_limit():
    """A direct solve of a sparse matrix forms it, which the form limit governs."""
    v, r, c, shape = square()
    B = sx.sparse(v, r, c, shape, sx.positive_definite)
    y = jnp.ones(shape[0])
    with pytest.raises(sx.PlanningError):
        sx.plan(sx.solve(B, y), limits=sx.Limits(form=0))
    x = sx.compute(sx.solve(B, y), limits=sx.Limits(form=64))
    assert x.ok
    np.testing.assert_allclose(x.value, np.linalg.solve(dense(v, r, c, shape), y))


def test_torch():
    torch = pytest.importorskip("torch")
    v = torch.tensor(np.asarray(values), requires_grad=True)
    B = sx.sparse(v, torch.tensor(np.asarray(rows)), torch.tensor(np.asarray(cols)), (m, n))
    x = torch.tensor(rng.standard_normal(n))
    answer = sx.compute(B @ x, limits=sx.Limits(form=0))
    assert answer.ok
    torch.testing.assert_close(answer.value, torch.tensor(reference) @ x)
    answer.value.sum().backward()
    expected = x.numpy()[np.asarray(cols)]
    np.testing.assert_allclose(v.grad.numpy(), expected)


def test_the_constructor_refuses_malformed_input():
    with pytest.raises(ValueError):
        sx.sparse(values[:-1], rows, cols, (m, n))
    with pytest.raises(TypeError):
        sx.sparse(values, rows.astype(jnp.float64), cols, (m, n))
    with pytest.raises(TypeError):
        sx.sparse(values, rows, cols, (jnp.asarray(m), n))


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_forming_a_failed_matrix_preserves_its_status(dtype):
    limits = sx.Limits(form=6)

    def matrix(rows):
        return sx.sparse(jnp.array([7], dtype=dtype), rows, jnp.array([1]), (2, 3))

    indices = jnp.array([2])
    with pytest.raises(RuntimeError, match="VIOLATED"):
        sx.to_dense(matrix(indices), limits=limits)
    result = jax.jit(lambda r: sx.compute(sx.matrix(matrix(r)), limits=limits))(indices)
    assert result.status == sx.Status.VIOLATED
    assert result.value.shape == (2, 3)
    assert result.value.dtype == dtype
    if dtype == np.int32:
        np.testing.assert_array_equal(result.value, 0)
    else:
        assert np.isnan(result.value).all()
    expected = np.array([[0, 7, 0], [0, 0, 0]])
    np.testing.assert_array_equal(sx.to_dense(matrix(jnp.array([0])), limits=limits), expected)
