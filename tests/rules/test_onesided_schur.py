"""One triangular axis and recursively solved structured diagonal blocks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    name = request.param
    array = {"numpy": np.asarray, "jax": jnp.asarray}.get(name)
    if array is None:
        array = pytest.importorskip("torch").as_tensor
    with jax.enable_x64(), stx.use_backend(name):
        yield name, array


def _small(size, complex_values=False):
    if size == 2:
        r = np.sqrt(3) / 6
        a = np.array([[1 / 4, 1 / 4 - r], [1 / 4 + r, 1 / 4]])
    else:
        r = np.sqrt(6)
        a = np.array(
            [
                [(88 - 7 * r) / 360, (296 - 169 * r) / 1800, (-2 + 3 * r) / 225],
                [(296 + 169 * r) / 1800, (88 + 7 * r) / 360, (-2 - 3 * r) / 225],
                [(16 - r) / 36, (16 + r) / 36, 1 / 9],
            ]
        )
    return a + 0.08j * np.eye(size) if complex_values else a


def _large(kind, array, complex_values=False, n=64):
    dtype = np.complex128 if complex_values else np.float64
    lower = np.full(n - 1, -0.12, dtype=dtype)
    upper = np.full(n - 1, 0.07 + (0.03j if complex_values else 0), dtype=dtype)
    diagonal = np.linspace(2, 3, n).astype(dtype)
    matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
    if kind == "banded":
        op = stx.banded(tuple(map(array, (lower, diagonal, upper))), (-1, 0, 1))
    elif kind == "sparse":
        rows, cols = np.nonzero(matrix)
        op = stx.static_sparse(array(matrix[rows, cols]), rows, cols, matrix.shape)
    elif kind == "block":
        main = np.stack([matrix[i : i + 2, i : i + 2] for i in range(0, n, 2)])
        lo = np.stack([matrix[i : i + 2, i - 2 : i] for i in range(2, n, 2)])
        up = np.stack([matrix[i - 2 : i, i : i + 2] for i in range(2, n, 2)])
        op = stx.block_tridiagonal(array(main), array(lo), upper=array(up))
    else:
        column = (0.15 * 0.4 ** np.arange(n)).astype(dtype)
        row = (0.12 * 0.3 ** np.arange(n)).astype(dtype)
        column[0] = row[0] = 2.5
        if complex_values:
            row[1:] *= 1 + 0.2j
        i, j = np.indices((n, n))
        matrix = np.where(i >= j, column[np.maximum(i - j, 0)], row[np.maximum(j - i, 0)])
        op = stx.toeplitz(array(column), row=array(row))
    return op, matrix


def _coefficient(a, j, kind, reverse, weight=0.2):
    if reverse:
        a, j = j, a
    if kind == "shift":
        return stx.identity(a.shape[0] * j.shape[0]) - stx.kron(a, j) * weight
    return stx.kron(a, stx.identity(j.shape[0])) + stx.kron(stx.identity(a.shape[0]), j) * weight


def _reference(a, j, kind, reverse, weight=0.2):
    if reverse:
        a, j = j, a
    if kind == "shift":
        return np.eye(len(a) * len(j)) - weight * np.kron(a, j)
    return np.kron(a, np.eye(len(j))) + weight * np.kron(np.eye(len(a)), j)


def _assert_only_small_formed(plan, size, n):
    schur = [instruction for instruction in plan._program.body if instruction.op == "schur"]
    assert len(schur) == 1
    assert schur[0].inputs[0].shape == (size, size)
    for instruction in plan._program.body:
        for value in instruction.outputs:
            assert value.shape not in ((n, n), (size * n, size * n))


@pytest.mark.parametrize("structure", ("banded", "sparse", "block", "toeplitz"))
@pytest.mark.parametrize("kind", ("shift", "sum"))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize(
    "size,complex_values,columns",
    (
        (2, False, False),
        (3, True, True),
        *(
            pytest.param(size, complex_values, columns, marks=pytest.mark.slow)
            for size in (2, 3)
            for complex_values in (False, True)
            for columns in (False, True)
            if (size, complex_values, columns) not in ((2, False, False), (3, True, True))
        ),
    ),
)
def test_structured_solve_and_determinant(
    backend, structure, kind, reverse, size, complex_values, columns
):
    name, array = backend
    a = _small(size, complex_values)
    j, jdense = _large(structure, array, complex_values)
    coefficient = _coefficient(stx.dense(array(a)), j, kind, reverse)
    matrix = _reference(a, jdense, kind, reverse)
    rhs = np.random.default_rng(912).normal(size=(size * 64, 2) if columns else (size * 64,))
    if complex_values:
        rhs = rhs + 0.13j
    queries = (
        stx.solve(coefficient, array(rhs)),
        stx.slogdet(coefficient),
        stx.logabsdet(coefficient),
    )
    plan = stx.plan(queries, limits=stx.Limits(form=0))
    assert "solve_one_sided_schur" in plan.explain()
    assert "slogdet_one_sided_schur" in plan.explain()
    _assert_only_small_formed(plan, size, 64)

    def evaluate(operator, rhs):
        return plan(
            (stx.solve(operator, rhs), stx.slogdet(operator), stx.logabsdet(operator)),
            return_result=True,
        )

    answers = (jax.jit(evaluate) if name == "jax" else evaluate)(coefficient, array(rhs))
    for answer in answers:
        assert np.all(np.asarray(answer.status) == stx.Status.OK)
    np.testing.assert_allclose(
        answers[0].value, np.linalg.solve(matrix, rhs), rtol=2e-11, atol=2e-11
    )
    assert np.isfinite(np.asarray(answers[0].diagnostics.backward_error)).all()
    phase, magnitude = np.linalg.slogdet(matrix)
    np.testing.assert_allclose(answers[1].value[0], phase, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(answers[1].value[1], magnitude, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(answers[2].value, magnitude, rtol=2e-11, atol=2e-11)
    assert np.asarray(answers[0].value).dtype == rhs.dtype


@pytest.mark.parametrize("size,complex_values,columns", ((3, False, True), (2, True, False)))
@pytest.mark.parametrize("kind", ("shift", "sum"))
def test_other_small_spectra(backend, size, complex_values, columns, kind):
    _, array = backend
    a = _small(size, complex_values)
    j, jdense = _large("banded", array, complex_values)
    rhs = np.ones((size * 64, 2) if columns else (size * 64,), dtype=a.dtype)
    coefficient = _coefficient(stx.dense(array(a)), j, kind, True)
    result = stx.compute(
        stx.solve(coefficient, array(rhs)), limits=stx.Limits(form=0), return_result=True
    )
    assert np.all(np.asarray(result.status) == stx.Status.OK)
    np.testing.assert_allclose(
        result.value, np.linalg.solve(_reference(a, jdense, kind, True), rhs), atol=2e-11
    )


@pytest.mark.parametrize("kind", ("shift", "sum"))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("complex_values", (False, True))
def test_jax_implicit_derivatives(kind, reverse, complex_values):
    n, size = 8, 2

    def action(a, d, w, b):
        j = stx.banded((d, jnp.full(n - 1, 0.08)), (0, 1))
        coefficient = _coefficient(stx.dense(a), j, kind, reverse, w)
        return stx.compute(stx.solve(coefficient, b), limits=stx.Limits(form=0))

    def reference(a, d, w, b):
        j = jnp.diag(d) + jnp.diag(jnp.full(n - 1, 0.08), 1)
        if reverse:
            a, j = j, a
        matrix = (
            jnp.eye(n * size) - w * jnp.kron(a, j)
            if kind == "shift"
            else jnp.kron(a, jnp.eye(len(j))) + w * jnp.kron(jnp.eye(len(a)), j)
        )
        return jnp.linalg.solve(matrix, b)

    with jax.enable_x64(), stx.use_backend("jax"):
        a = jnp.asarray(_small(size, complex_values))
        d = jnp.linspace(2, 3, n).astype(a.dtype)
        b = jnp.arange(size * n, dtype=jnp.float64).astype(a.dtype) / 8
        w = jnp.asarray(0.2, dtype=a.dtype)
        args = a, d, w, b
        directions = tuple(jnp.ones_like(x) * 0.03 for x in args)
        actual = jax.jvp(jax.jit(action), args, directions)
        expected = jax.jvp(reference, args, directions)
        for x, y in zip(actual, expected, strict=True):
            np.testing.assert_allclose(x, y, rtol=3e-11, atol=3e-11)

        def loss(f):
            return lambda *xs: jnp.real(jnp.vdot(b, f(*xs)))

        actual = jax.jit(jax.grad(loss(action), argnums=(0, 1, 2, 3)))(*args)
        expected = jax.grad(loss(reference), argnums=(0, 1, 2, 3))(*args)
        for x, y in zip(actual, expected, strict=True):
            np.testing.assert_allclose(x, y, rtol=3e-11, atol=3e-11)


@pytest.mark.parametrize("kind", ("shift", "sum"))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("complex_values", (False, True))
def test_torch_implicit_autograd(kind, reverse, complex_values):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        a = torch.tensor(_small(2, complex_values), requires_grad=True)
        d = torch.linspace(2, 3, 8, dtype=torch.float64).to(a.dtype).requires_grad_()
        b = torch.arange(16, dtype=torch.float64).to(a.dtype).requires_grad_()
        w = torch.tensor(0.2, dtype=a.dtype, requires_grad=True)
        j = stx.banded((d, torch.full((7,), 0.08, dtype=a.dtype)), (0, 1))
        coefficient = _coefficient(stx.dense(a), j, kind, reverse, w)
        answer = stx.compute(stx.solve(coefficient, b), limits=stx.Limits(form=0))
        jdense = torch.diag(d) + torch.diag(torch.full((7,), 0.08, dtype=a.dtype), 1)
        left, right = (jdense, a) if reverse else (a, jdense)
        matrix = (
            torch.eye(16, dtype=a.dtype) - w * torch.kron(left, right)
            if kind == "shift"
            else torch.kron(left, torch.eye(len(right), dtype=a.dtype))
            + w * torch.kron(torch.eye(len(left), dtype=a.dtype), right)
        )
        reference = torch.linalg.solve(matrix, b)
        np.testing.assert_allclose(answer.detach(), reference.detach(), atol=3e-11)
        args = a, d, w, b
        actual = torch.autograd.grad(torch.real(torch.vdot(b.detach(), answer)), args)
        expected = torch.autograd.grad(torch.real(torch.vdot(b.detach(), reference)), args)
        for x, y in zip(actual, expected, strict=True):
            np.testing.assert_allclose(x, y, rtol=3e-11, atol=3e-11)


@pytest.mark.parametrize("kind", ("shift", "sum"))
def test_status_original_residual_and_adjoint(backend, kind):
    _, array = backend
    a = _small(3, True)
    j, jdense = _large("banded", array, True, n=8)
    coefficient = _coefficient(stx.dense(array(a)).H, j.H, kind, True)
    matrix = _reference(a.conj().T, jdense.conj().T, kind, True)
    rhs = np.ones((24, 2), dtype=complex)
    rhs[0, 1] = np.nan
    answer = stx.compute(
        stx.solve(coefficient, array(rhs)), limits=stx.Limits(form=0), return_result=True
    )
    np.testing.assert_array_equal(answer.status, [stx.Status.OK, stx.Status.UNRESOLVED])
    np.testing.assert_allclose(matrix @ np.asarray(answer.value)[:, 0], rhs[:, 0], atol=3e-12)
    assert np.isnan(np.asarray(answer.value)[:, 1]).all()


def test_nonfinite_schur_and_singular_inner_solve(backend):
    _, array = backend
    j = stx.banded((array(np.ones(8)), array(np.full(7, 0.1))), (0, 1))
    for a in (np.full((2, 2), np.nan), np.array([[1.0, 0.7], [0.0, 0.2]])):
        coefficient = stx.identity(16) - stx.kron(stx.dense(array(a)), j)
        for rhs in (np.zeros((16, 2)), np.ones((16, 2))):
            for check in (True, False):
                answer = stx.compute(
                    stx.solve(coefficient, array(rhs)),
                    limits=stx.Limits(form=0),
                    check=check,
                    return_result=True,
                )
                assert np.all(np.asarray(answer.status) == stx.Status.UNRESOLVED)
                assert np.isnan(np.asarray(answer.value)).all()


def test_small_formation_limit_and_dense_preference():
    with stx.use_backend("numpy"):
        a = stx.banded((np.array([0.2, 0.3]), np.array([-0.1]), np.array([0.2])), (0, 1, -1))
        j, _ = _large("banded", np.asarray)
        q = stx.solve(_coefficient(a, j, "shift", False), np.ones(128))
        plan = stx.plan(q, limits=stx.Limits(form=4))
        _assert_only_small_formed(plan, 2, 64)
        assert np.all(plan(q, return_result=True).status == stx.Status.OK)
        with pytest.raises(stx.PlanningError):
            stx.plan(q, limits=stx.Limits(form=0))
        a, j = stx.dense(_small(2)), stx.dense(np.array([[2.0, -0.1], [0.3, 3.0]]))
        q = stx.solve(_coefficient(a, j, "sum", False), np.ones(4))
        plan = stx.plan(q, limits=stx.Limits(form=0))
        assert "solve_one_sided_schur" not in plan.explain()
        assert "solve_sylvester_" in plan.explain()


def test_positive_definite_logdet(backend):
    _, array = backend
    a = np.array([[2.0, 0.2], [0.2, 3.0]])
    j = np.diag(np.linspace(2, 3, 8)) + np.diag(np.full(7, 0.1), 1) + np.diag(np.full(7, 0.1), -1)
    op = stx.banded(tuple(array(np.diag(j, k).copy()) for k in (-1, 0, 1)), (-1, 0, 1))
    coefficient = stx.assume(
        _coefficient(stx.dense(array(a)), op, "sum", False), stx.positive_definite
    )
    answer = stx.compute(stx.logdet(coefficient), limits=stx.Limits(form=0), return_result=True)
    assert answer.status == stx.Status.OK
    np.testing.assert_allclose(
        answer.value, np.linalg.slogdet(_reference(a, j, "sum", False))[1], atol=2e-12
    )


@pytest.mark.parametrize("kind", ("shift", "sum"))
def test_matrix_free_inner_gmres(backend, kind):
    _, array = backend
    diagonal = np.linspace(2, 3, 8)

    def action(x, d):
        return kernels.reshape(d, shape=(8, *((1,) * (x.ndim - 1)))) * x

    j = stx.linear(action, (8, 8), diagonal.dtype, inputs=(array(diagonal),))
    a = _small(2)
    coefficient = _coefficient(stx.dense(array(a)), j, kind, False)
    method = stx.GMRES(rtol=1e-12, max_iterations=16, restart=16, preconditioner=None)
    q = stx.solve(coefficient, array(np.ones(16)), method=method)
    plan = stx.plan(q, limits=stx.Limits(form=0), rules=stx.rules.default_rules)
    assert "solve_one_sided_schur" in plan.explain()
    answer = plan(q, return_result=True)
    assert answer.status == stx.Status.OK
    np.testing.assert_allclose(
        answer.value,
        np.linalg.solve(_reference(a, np.diag(diagonal), kind, False), np.ones(16)),
        atol=2e-11,
    )


@pytest.mark.parametrize("kind", ("shift", "sum"))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("structure", ("kronecker", "boundary"))
def test_composite_and_boundary_axes(backend, kind, reverse, structure):
    _, array = backend
    if structure == "kronecker":
        part, reference = _large("banded", array, n=8)
        values = np.linspace(0.5, 1, 8)
        j = stx.kron(part, stx.diag(array(values)))
        jdense = np.kron(reference, np.diag(values))
    else:
        j = stx.convolve(array(np.array([-0.1, 2.5, -0.1])), (64,), boundary="dirichlet")
        jdense = (
            np.diag(np.full(64, 2.5))
            + np.diag(np.full(63, -0.1), 1)
            + np.diag(np.full(63, -0.1), -1)
        )
    a = _small(2, True)
    coefficient = _coefficient(stx.dense(array(a)), j, kind, reverse)
    rhs = np.arange(128) / 128
    queries = stx.solve(coefficient, array(rhs)), stx.slogdet(coefficient)
    plan = stx.plan(queries, limits=stx.Limits(form=0))
    assert "solve_one_sided_schur" in plan.explain()
    _assert_only_small_formed(plan, 2, 64)
    solution, determinant = plan(queries, return_result=True)
    assert np.all(np.asarray(solution.status) == stx.Status.OK)
    assert determinant.status == stx.Status.OK
    reference = _reference(a, jdense, kind, reverse)
    np.testing.assert_allclose(
        solution.value, np.linalg.solve(reference, rhs), rtol=2e-11, atol=2e-11
    )
    np.testing.assert_allclose(
        determinant.value, np.linalg.slogdet(reference), rtol=2e-11, atol=2e-11
    )


@pytest.mark.parametrize("kind", ("shift", "sum"))
def test_lower_triangular_axis_and_negative_phase(backend, kind):
    _, array = backend
    a = np.array([[5.0 if kind == "shift" else -20.0, 0.0], [0.7, 0.3]])
    j, jdense = _large("banded", array, n=7)
    small = stx.triangular(array(a), lower=True)
    coefficient = _coefficient(small, j, kind, True)
    matrix = _reference(a, jdense, kind, True)
    answer, determinant = stx.compute(
        (stx.solve(coefficient, array(np.ones(14))), stx.slogdet(coefficient)),
        limits=stx.Limits(form=0),
        return_result=True,
    )
    assert answer.status == stx.Status.OK
    assert determinant.status == stx.Status.OK
    assert np.linalg.slogdet(matrix)[0] == -1
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, np.ones(14)), atol=2e-12)
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=2e-12)


def test_mixed_precision_correction(backend):
    _, array = backend
    a = _small(3).astype(np.float32)
    j, jdense = _large("banded", array, n=8)
    coefficient = _coefficient(stx.dense(array(a)), j, "shift", False)
    rhs = np.linspace(0, 1, 24)
    query = stx.solve(coefficient, array(rhs))
    plan = stx.plan(query, limits=stx.Limits(form=0))
    answer = plan(query, return_result=True)
    assert answer.status == stx.Status.OK
    assert np.asarray(answer.value).dtype == np.float64
    np.testing.assert_allclose(
        answer.value,
        np.linalg.solve(_reference(a.astype(float), jdense, "shift", False), rhs),
        rtol=2e-13,
        atol=2e-13,
    )


@pytest.mark.parametrize("kind", ("shift", "sum"))
def test_jax_determinant_derivatives(kind):
    def value(a, d):
        j = stx.banded((d, jnp.full(3, 0.07)), (0, 1))
        coefficient = _coefficient(stx.dense(a), j, kind, False)
        phase, magnitude = stx.compute(stx.slogdet(coefficient), limits=stx.Limits(form=0))
        return magnitude + 0.2 * jnp.real(phase)

    def reference(a, d):
        j = jnp.diag(d) + jnp.diag(jnp.full(3, 0.07), 1)
        coefficient = (
            jnp.eye(8) - 0.2 * jnp.kron(a, j)
            if kind == "shift"
            else jnp.kron(a, jnp.eye(4)) + 0.2 * jnp.kron(jnp.eye(2), j)
        )
        phase, magnitude = jnp.linalg.slogdet(coefficient)
        return magnitude + 0.2 * jnp.real(phase)

    with jax.enable_x64(), stx.use_backend("jax"):
        args = jnp.asarray(_small(2, True)), jnp.linspace(2, 3, 4).astype(jnp.complex128)
        directions = tuple(jnp.ones_like(x) * (0.03 + 0.02j) for x in args)
        np.testing.assert_allclose(
            jax.jvp(jax.jit(value), args, directions),
            jax.jvp(reference, args, directions),
            atol=2e-12,
        )
        for actual, expected in zip(
            jax.jit(jax.grad(value, argnums=(0, 1)))(*args),
            jax.grad(reference, argnums=(0, 1))(*args),
            strict=True,
        ):
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("reverse", [True, False])
def test_larger_triangular_axis_under_zero_formation(backend, reverse):
    _, array = backend
    matrix = np.triu(np.arange(16.0).reshape(4, 4) / 20) + np.eye(4)
    a = stx.triangular(array(matrix), lower=False)
    b, dense = _large("banded", array, n=3)
    q = _coefficient(a, b, "shift", reverse)
    rhs = np.arange(12.0)
    result = stx.compute(
        stx.solve(q, array(rhs)), limits=stx.Limits(form=0, column_loops=0), return_result=True
    )
    np.testing.assert_allclose(
        result.unwrap(),
        np.linalg.solve(_reference(matrix, dense, "shift", reverse), rhs),
        atol=2e-12,
    )
