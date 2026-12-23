"""Schur and Hessenberg kernels on NumPy, JAX CPU and eager PyTorch CPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import solve_sylvester
from support.cases import representative_cases

import structax as stx
from structax import kernels

RULES = stx.api.default_rules

BARTELS_STEWART = RULES.without("solve_sylvester_hessenberg_schur")

HESSENBERG_SCHUR = RULES.without("solve_sylvester_schur")

DTYPES = ("float32", "float64", "complex64", "complex128")


def _matrix(size, dtype, rng):
    matrix = 0.07 * rng.standard_normal((size, size)) + 4 * np.eye(size)
    matrix[:2, :2] = [[4, -1.3], [0.8, 4]]
    matrix[2:, :2] = 0
    if np.dtype(dtype).kind == "c":
        matrix = matrix + 0.15j * rng.standard_normal(matrix.shape)
    return matrix.astype(dtype)


def _tolerance(dtype):
    return 80 * np.finfo(dtype).eps


@pytest.mark.parametrize("dtype", DTYPES)
def test_decompositions(autodiff_backend, dtype):
    array = autodiff_backend.array
    compile = jax.jit if autodiff_backend.name == "jax" else lambda fn: fn
    matrix = _matrix(7, dtype, np.random.default_rng(19))
    for factor, band in ((kernels.schur, -1), (kernels.hessenberg, -1)):
        core, basis, status = compile(factor)(array(matrix))
        core, basis = map(np.asarray, (core, basis))
        assert int(status) == stx.Status.OK
        assert core.dtype == basis.dtype == np.dtype(dtype)
        tol = _tolerance(dtype)
        np.testing.assert_allclose(basis @ core @ basis.conj().T, matrix, atol=tol, rtol=tol)
        np.testing.assert_allclose(basis @ basis.conj().T, np.eye(len(matrix)), atol=tol, rtol=tol)
        if factor is kernels.schur:
            if matrix.dtype.kind == "c":
                band = 0
            else:
                assert np.count_nonzero(np.diag(core, -1)) >= 1
        np.testing.assert_array_equal(core, np.triu(core, band))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("dtype", "shape", "rules", "method"),
    (
        ("float32", (7, 5), BARTELS_STEWART, "solve_sylvester_schur"),
        ("float64", (20, 15), HESSENBERG_SCHUR, "solve_sylvester_hessenberg_schur"),
        ("complex64", (20, 15), BARTELS_STEWART, "solve_sylvester_schur"),
        ("complex128", (5, 7), HESSENBERG_SCHUR, "solve_sylvester_hessenberg_schur"),
    ),
    ids=(
        "f32-schur-7x5",
        "f64-hessenberg-20x15",
        "c64-schur-20x15",
        "c128-hessenberg-5x7",
    ),
)
def test_weighted_rectangular_sylvester(autodiff_backend, dtype, shape, rules, method):
    array = autodiff_backend.array
    compile = jax.jit if autodiff_backend.name == "jax" else lambda fn: fn
    m, n = shape
    rng = np.random.default_rng(21)
    a, b = _matrix(m, dtype, rng), _matrix(n, dtype, rng)
    c = rng.standard_normal((m, n, 2)).astype(dtype)
    w1, w2 = np.array(1.4, dtype=dtype), np.array(-0.5, dtype=dtype)
    column_major = dtype in ("float64", "complex64")
    if np.dtype(dtype).kind == "c":
        w1 += 0.25j
        c += 0.3j

    def query(a, b, c, w1, w2):
        if column_major:
            op = stx.kron(stx.identity(n), stx.dense(a)) * w1
            op += stx.kron(stx.dense(b).T, stx.identity(m)) * w2
            c = c.swapaxes(0, 1)
        else:
            op = stx.kron(stx.identity(m), stx.dense(b).T) * w2
            op += stx.kron(stx.dense(a), stx.identity(n)) * w1
        return stx.solve(op, c.reshape(m * n, 2))

    arrays = tuple(map(array, (a, b, c, w1, w2)))
    plan = stx.plan(
        query(*arrays), rules=rules, limits=stx.Limits(max_dense_entries=max(m, n) ** 2)
    )
    assert method in plan.explain()
    assert sum(i.op == "schur" for i in plan._program.body) == (
        2 if rules is BARTELS_STEWART else 1
    )
    answer = compile(lambda *args: plan.results(query(*args)))(*arrays)
    assert np.all(np.asarray(answer.status) == stx.Status.OK)
    assert np.isfinite(np.asarray(answer.diagnostics.backward_error)).all()
    assert np.asarray(answer.value).dtype == np.dtype(dtype)
    ref = np.stack([solve_sylvester(w1 * a, w2 * b, column) for column in c.transpose(2, 0, 1)])
    result = np.asarray(answer.value).T
    result = result.reshape(2, n, m).swapaxes(1, 2) if column_major else result.reshape(2, m, n)
    tol = _tolerance(dtype)
    np.testing.assert_allclose(result, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("rules", (BARTELS_STEWART, HESSENBERG_SCHUR), ids=("schur", "hessenberg"))
def test_zero_separation_and_nonfinite_factors(autodiff_backend, rules):
    array = autodiff_backend.array
    compile = jax.jit if autodiff_backend.name == "jax" else lambda fn: fn
    a = np.array([[1.0, -2.0], [2.0, 1.0]])
    b = -a
    with_nan = np.full_like(b, np.nan)

    def query(x, y, rhs):
        k = stx.kron(stx.identity(2), stx.dense(x)) + stx.kron(stx.dense(y).T, stx.identity(2))
        return stx.solve(k, rhs)

    for rhs in (np.ones(4), np.zeros(4)):
        args = tuple(map(array, (a, b, rhs)))
        plan = stx.plan(query(*args), rules=rules, limits=stx.Limits(max_dense_entries=4))
        run = compile(lambda *xs: plan.results(query(*xs)))
        for result in (run(*args), run(args[0], array(with_nan), args[2])):
            assert int(result.status) == stx.Status.UNRESOLVED
            assert np.isnan(np.asarray(result.value)).all()


def test_complex_weights_on_real_schur_blocks_and_column_status(autodiff_backend):
    array = autodiff_backend.array
    compile = jax.jit if autodiff_backend.name == "jax" else lambda fn: fn
    a = np.array([[4.0, -1.0], [2.0, 4.0]])
    b = np.array([[3.0, -2.0], [0.4, 3.0]])
    w = 1 + 0.7j
    c = np.array([[1.0, 2j], [3.0, 4.0]])
    rhs = np.stack((c.ravel(), np.full(4, np.nan)), axis=1)

    def query(a, b, rhs):
        k = stx.kron(stx.dense(a), stx.identity(2)) + w * stx.kron(stx.identity(2), stx.dense(b).T)
        return stx.solve(k, rhs)

    args = tuple(map(array, (a, b, rhs)))
    plan = stx.plan(query(*args), rules=BARTELS_STEWART, limits=stx.Limits(max_dense_entries=4))
    answer = compile(lambda *xs: plan.results(query(*xs)))(*args)
    np.testing.assert_array_equal(answer.status, [stx.Status.OK, stx.Status.UNRESOLVED])
    solution = np.asarray(answer.value)[:, 0].reshape(2, 2)
    np.testing.assert_allclose(a @ solution + solution @ (w * b), c, atol=2e-14)
    assert np.isnan(np.asarray(answer.value)[:, 1]).all()


def test_mixed_precision_rhs_uses_original_equation_for_correction(autodiff_backend):
    array = autodiff_backend.array
    compile = jax.jit if autodiff_backend.name == "jax" else lambda fn: fn
    m, n = 7, 5
    rng = np.random.default_rng(23)
    a, b = _matrix(m, "float32", rng), _matrix(n, "float32", rng)
    c = rng.standard_normal((m, n))

    def query(a, b, c):
        k = stx.kron(stx.dense(a), stx.identity(n)) + stx.kron(stx.identity(m), stx.dense(b).T)
        return stx.solve(k, c.ravel())

    args = tuple(map(array, (a, b, c)))
    plan = stx.plan(query(*args), rules=RULES, limits=stx.Limits(max_dense_entries=m**2))
    assert sum(i.op == "sylvester_triangular" for i in plan._program.body) == 2
    answer = compile(lambda *xs: plan.results(query(*xs)))(*args)
    assert int(answer.status) == stx.Status.OK
    solution = np.asarray(answer.value).reshape(m, n)
    assert solution.dtype == c.dtype
    np.testing.assert_allclose(a @ solution + solution @ b, c, atol=2e-13, rtol=2e-13)


def test_cost_and_shared_axis_factors():
    m, n = 20, 15
    rng = np.random.default_rng(22)
    a, b = (stx.dense(_matrix(k, "float32", rng)) for k in (m, n))
    coefficient = stx.kron(a, stx.identity(n)) + stx.kron(stx.identity(m), b)
    queries = tuple(stx.solve(coefficient, np.full(m * n, i, np.float32)) for i in (1, 2))
    limits = stx.Limits(max_dense_entries=m**2)
    plan = stx.plan(queries, rules=BARTELS_STEWART, limits=limits)
    assert sum(i.op == "schur" for i in plan._program.body) == 2
    assert sum(i.op == "sylvester_triangular" for i in plan._program.body) == 2
    work = stx.cost(queries, names={a: "m", b: "n"}, rules=BARTELS_STEWART, limits=limits)
    flops = sum(work.queries.values(), work.factor + work.checks).flops
    for powers, _ in flops.terms:
        assert sum(power for _, power in powers) <= 3
    assert {str(atom) for powers, _ in flops.terms for atom, _ in powers} == {"m", "n"}
    assert flops.value < (m * n) ** 3 / 10


@pytest.mark.slow
@pytest.mark.parametrize("rules", (BARTELS_STEWART, HESSENBERG_SCHUR), ids=("schur", "hessenberg"))
@pytest.mark.parametrize("dtype", ("float64", "complex128"))
def test_jax_jvp_and_grad_use_implicit_sylvester_solves(rules, dtype):
    m, n = 7, 5
    rng = np.random.default_rng(24)
    a, b = _matrix(m, dtype, rng), _matrix(n, dtype, rng)
    da, db, c, dc, bar = (
        rng.standard_normal(shape).astype(dtype)
        for shape in (a.shape, b.shape, (m, n), (m, n), (m, n))
    )
    if np.dtype(dtype).kind == "c":
        da += 0.2j
        db -= 0.25j
        dc += 0.12j
        bar += 0.5j

    def solve(a, b, c):
        k = stx.kron(stx.dense(a), stx.identity(n)) + stx.kron(stx.identity(m), stx.dense(b).T)
        return stx.compute(
            stx.solve(k, c.ravel()), rules=rules, limits=stx.Limits(max_dense_entries=m**2)
        ).reshape(m, n)

    with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        inputs = tuple(map(jnp.asarray, (a, b, c)))
        directions = tuple(map(jnp.asarray, (da, db, dc)))
        output, tangent = jax.jvp(jax.jit(solve), inputs, directions)
        grad = jax.jit(jax.grad(lambda *xs: jnp.real(jnp.vdot(bar, solve(*xs))), (0, 1, 2)))
        a_bar, b_bar, c_bar = grad(*inputs)
    expected = solve_sylvester(a, b, c)
    dx = solve_sylvester(a, b, dc - da @ expected - expected @ db)
    adjoint = solve_sylvester(a.conj().T, b.conj().T, bar)
    # JAX conjugates the complex cotangent at its API boundary.
    expected_bars = (-(adjoint @ expected.conj().T), -(expected.conj().T @ adjoint), adjoint)
    np.testing.assert_allclose(output, expected, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(tangent, dx, atol=2e-12, rtol=2e-12)
    for actual, ref in zip((a_bar, b_bar, c_bar), expected_bars, strict=True):
        np.testing.assert_allclose(actual, ref.conj(), atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("rules", (BARTELS_STEWART, HESSENBERG_SCHUR), ids=("schur", "hessenberg"))
def test_jax_vmap_sylvester_handles_mixed_real_schur_blocks(rules):
    m, n = 5, 4
    rng = np.random.default_rng(29)
    a = np.stack([_matrix(m, "float64", rng), 3.0 * np.eye(m)])
    b = np.stack([_matrix(n, "float64", rng), 2.0 * np.eye(n)])
    c = rng.standard_normal((2, m, n))

    def solve(ai, bi, ci):
        k = stx.kron(stx.dense(ai), stx.identity(n)) + stx.kron(stx.identity(m), stx.dense(bi).T)
        return stx.compute(
            stx.solve(k, ci.ravel()), rules=rules, limits=stx.Limits(max_dense_entries=m**2)
        ).reshape(m, n)

    with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        actual = jax.jit(jax.vmap(solve))(jnp.asarray(a), jnp.asarray(b), jnp.asarray(c))
    expected = np.stack([solve_sylvester(a[i], b[i], c[i]) for i in range(2)])
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("dtype", ("float64", "complex128"))
@pytest.mark.parametrize("adjoint", (False, True))
def test_stein_schur(autodiff_backend, dtype, adjoint):
    array = autodiff_backend.array
    compile = jax.jit if autodiff_backend.name == "jax" else lambda fn: fn
    f = np.array([[0.4, -0.45, 0.6], [0.3, 0.4, -0.2], [0.0, 0.0, 0.55]], dtype=dtype)
    q = (np.arange(18).reshape(9, 2) / 8).astype(dtype)
    if np.dtype(dtype).kind == "c":
        f += 0.12j * np.eye(3)
        q += 0.3j

    def query(f, q):
        axis = stx.dense(f)
        coefficient = stx.identity(9) - stx.kron(axis, axis.H.T)
        return stx.solve(coefficient.H if adjoint else coefficient, q)

    args = tuple(map(array, (f, q)))
    plan = stx.plan(query(*args), limits=stx.Limits(max_dense_entries=9))
    assert "solve_stein_schur" in plan.explain()
    assert sum(i.op == "schur" for i in plan._program.body) == 1
    answer = compile(lambda *args: plan.results(query(*args)))(*args)
    np.testing.assert_array_equal(answer.status, stx.Status.OK)
    effective = f.conj().T if adjoint else f
    x = np.asarray(answer.value).T.reshape(2, 3, 3)
    np.testing.assert_allclose(
        x - effective @ x @ effective.conj().T, q.T.reshape(2, 3, 3), atol=3e-14, rtol=3e-14
    )


def test_stein_eigenvalue_products_and_diagonal_route():
    with jax.enable_x64():

        def solve(f):
            coefficient = stx.identity(4) - stx.kron(f, f.H.T)
            q = stx.solve(coefficient, np.ones(4))
            return stx.plan(q, limits=stx.Limits(max_dense_entries=4)), q

        for eigenvalue, expected in (
            (1.25, stx.Status.OK),
            (np.nextafter(1.0, 2.0), stx.Status.UNRESOLVED),
        ):
            f = np.array([[eigenvalue, 0.7], [0.0, 0.6]])
            plan, q = solve(stx.dense(f))
            assert "solve_stein_schur" in plan.explain()
            result = plan.results(q)
            assert result.status == expected
            if expected == stx.Status.OK:
                x = np.asarray(result.value).reshape(2, 2)
                np.testing.assert_allclose(x - f @ x @ f.T, np.ones((2, 2)), atol=3e-14)
            else:
                assert np.isnan(result.value).all()

        plan, q = solve(stx.diag(np.array([0.2, 0.3])))
        assert "solve_stein_schur" not in plan.explain()
        assert plan.results(q).status == stx.Status.OK


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ("float64", "complex128"))
def test_stein_implicit_derivatives(dtype):
    with jax.enable_x64():
        f = jnp.array([[0.4, -0.45, 0.6], [0.3, 0.4, -0.2], [0, 0, 0.55]], dtype=dtype)
        df = jnp.flip(f).T * 0.2
        q = jnp.arange(9, dtype=dtype)
        dq, cotangent = jnp.flip(q) * 0.03, jnp.cos(q)
        if f.dtype.kind == "c":
            f += jnp.eye(3) * 0.1j
            df *= 0.7 - 0.2j
            dq *= 1 - 0.1j
            cotangent += 0.4j

        def action(f, q):
            axis = stx.dense(f)
            system = stx.identity(9) - stx.kron(axis, axis.H.T)
            return stx.compute(stx.solve(system, q), limits=stx.Limits(max_dense_entries=9))

        def reference(f, q):
            return jnp.linalg.solve(jnp.eye(9) - jnp.kron(f, f.conj()), q)

        args = (f, q)
        expected = jax.jvp(reference, args, (df, dq))[1]
        actual = jax.jvp(action, args, (df, dq))[1]
        np.testing.assert_allclose(actual, expected, atol=6e-14, rtol=6e-14)
        _, pullback = jax.vjp(action, *args)
        _, reference_pullback = jax.vjp(reference, *args)
        for actual, expected in zip(
            pullback(cotangent), reference_pullback(cotangent), strict=True
        ):
            np.testing.assert_allclose(actual, expected, atol=6e-14, rtol=6e-14)


@pytest.mark.parametrize(
    *representative_cases(
        ("dtype", ("float64", "complex128")), ("rules", (BARTELS_STEWART, HESSENBERG_SCHUR))
    )
)
def test_jax_jvp_and_grad_use_implicit_sylvester_solves_smoke(rules, dtype):
    test_jax_jvp_and_grad_use_implicit_sylvester_solves(rules, dtype)


@pytest.mark.parametrize(
    *representative_cases(
        (
            ("dtype", "shape", "rules", "method"),
            (
                ("float32", (7, 5), BARTELS_STEWART, "solve_sylvester_schur"),
                ("float64", (20, 15), HESSENBERG_SCHUR, "solve_sylvester_hessenberg_schur"),
                ("complex64", (20, 15), BARTELS_STEWART, "solve_sylvester_schur"),
                ("complex128", (5, 7), HESSENBERG_SCHUR, "solve_sylvester_hessenberg_schur"),
            ),
        )
    )
)
def test_weighted_rectangular_sylvester_smoke(autodiff_backend, dtype, shape, rules, method):
    test_weighted_rectangular_sylvester(autodiff_backend, dtype, shape, rules, method)


@pytest.mark.parametrize(*representative_cases(("dtype", ("float64", "complex128"))))
def test_stein_implicit_derivatives_smoke(dtype):
    test_stein_implicit_derivatives(dtype)


@pytest.mark.torch
@pytest.mark.parametrize("block", [False, True])
def test_schur_substitution_uses_only_upper_hessenberg_storage(block):
    torch = pytest.importorskip("torch")
    from structax.backends.torch import _sylvester_triangular

    left = torch.diag(torch.tensor([2.0, 3.0], dtype=torch.float64))
    right = torch.tensor(
        [[1.0, -1.0, 2.0], [float(block), 1.0, 1.0], [0.0, 0.0, 4.0]], dtype=left.dtype
    )
    expected = torch.arange(6, dtype=left.dtype).reshape(2, 3)
    rhs = left @ expected + expected @ right
    right[2, 0] = float("nan")
    solution, status = _sylvester_triangular(left, right, rhs, left_triangular=True)
    assert int(status) == 0
    torch.testing.assert_close(solution, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("row, col", [(2, 0), (1, 0), (0, 2)])
def test_sylvester_right_storage(backend, row, col):
    right = np.eye(3)
    right[row, col] = np.nan
    args = backend.array((np.eye(2), right, np.ones((2, 3))))
    solution, status = kernels.sylvester_triangular(*args)
    if (row, col) == (2, 0):
        assert int(status) == stx.Status.OK
        np.testing.assert_array_equal(solution, np.full((2, 3), 0.5))
    else:
        assert int(status) == stx.Status.UNRESOLVED
        assert np.isnan(np.asarray(solution)).all()


@pytest.mark.parametrize("triangular", [False, True])
def test_sylvester_left_storage_and_column_status(backend, triangular):
    left = np.eye(3)
    left[2, 0] = np.inf
    if triangular:
        left[1, 0] = np.nan
    rhs = np.ones((3, 2, 2))
    rhs[0, 0, 1] = np.nan

    def solve(left):
        args = backend.array((left, np.eye(2), rhs))
        return kernels.sylvester_triangular(*args, left_triangular=triangular)

    solution, status = solve(left)
    np.testing.assert_array_equal(status, [stx.Status.OK, stx.Status.UNRESOLVED])
    np.testing.assert_array_equal(np.asarray(solution)[:, :, 0], 0.5)
    assert np.isnan(np.asarray(solution)[:, :, 1]).all()

    left[0 if triangular else 1, 0] = np.nan
    solution, status = solve(left)
    np.testing.assert_array_equal(status, [stx.Status.UNRESOLVED] * 2)
    assert np.isnan(np.asarray(solution)).all()


@pytest.mark.parametrize("triangular", [False, True])
def test_sylvester_public_storage(backend, triangular):
    def axis(matrix):
        return stx.triangular(matrix, lower=False) if triangular else stx.dense(matrix)

    def query(right):
        a, b, rhs = backend.array((np.eye(2), right, np.ones(6)))
        return stx.solve(stx.kron_sum(axis(a), axis(b).T), rhs)

    rules = BARTELS_STEWART.without("solve_kron_multi", "solve_one_sided_schur")
    plan = stx.plan(query(np.eye(3)), rules=rules, limits=stx.Limits(max_dense_entries=9))
    assert "solve_sylvester_schur" in plan.explain()
    for row, col in ((2, 0), (1, 0), (0, 2)):
        right = np.eye(3)
        right[row, col] = np.nan
        result = plan.results(query(right))
        if triangular and row > col:
            assert int(result.status) == stx.Status.OK
            np.testing.assert_array_equal(result.value, np.full(6, 0.5))
        else:
            assert int(result.status) == stx.Status.UNRESOLVED
            assert np.isnan(np.asarray(result.value)).all()


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_sylvester_right_block_ignores_unused_storage(backend, dtype):
    left = np.diag([2, 3]).astype(dtype)
    right = np.array([[1, -1, 2], [2, 1, 1], [0, 0, 4]], dtype=dtype)
    expected = np.arange(6, dtype=dtype).reshape(2, 3)
    if expected.dtype.kind == "c":
        expected += 0.5j
        right *= 1 + 0.25j
    column = left @ expected + expected @ right
    rhs = np.stack((column, np.full_like(column, np.nan)), axis=-1)
    right[2, 0] = np.nan

    args = backend.array((left, right, rhs))
    solution, status = kernels.sylvester_triangular(*args, left_triangular=True)
    np.testing.assert_array_equal(status, [stx.Status.OK, stx.Status.UNRESOLVED])
    solution = np.asarray(solution)
    assert solution.dtype == expected.dtype
    np.testing.assert_allclose(solution[:, :, 0], expected, atol=1e-12, rtol=1e-12)
    assert np.isnan(solution[:, :, 1]).all()
