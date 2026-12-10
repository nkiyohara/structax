"""Multidimensional tensor equations and global singular-value cutoffs."""

from functools import reduce
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag, expm
from support.cases import representative_cases

import structax as stx
from structax.backends import backend_of, by_name, canonical_dtype, use_backend
from structax.backends.kron_multi import register_kron_multi
from structax.operators import Inverse
from structax.queries import DenseEntries


@pytest.fixture
def registered_backend(backend):
    if backend.name == "torch":
        register_kron_multi(by_name("torch"), canonical_dtype)
    return backend


@pytest.fixture(autouse=True)
def registration():
    for name in ("numpy", "jax"):
        register_kron_multi(by_name(name), canonical_dtype)


def tensor_operator(arrays, *, product=False, shift=0.7):
    axes = tuple(stx.dense(a) for a in arrays)
    n = prod(a.shape[0] for a in arrays)
    if product:
        return shift * stx.identity(n) - 0.2 * stx.kron(*axes)
    terms = tuple(
        (j + 1)
        * 0.3
        * stx.kron(
            *(axis if j == k else stx.identity(axis.shape[0]) for k, axis in enumerate(axes))
        )
        for j in range(len(axes))
    )
    return reduce(lambda a, b: a + b, terms) + shift * stx.identity(n)


def tensor_matrix(arrays, *, product=False, shift=0.7):
    n = prod(a.shape[0] for a in arrays)
    if product:
        return shift * np.eye(n) - 0.2 * reduce(np.kron, arrays)
    result = shift * np.eye(n, dtype=np.result_type(*arrays))
    for j in range(len(arrays)):
        result += (
            (j + 1)
            * 0.3
            * reduce(np.kron, (a if j == k else np.eye(len(a)) for k, a in enumerate(arrays)))
        )
    return result


@pytest.mark.slow
@pytest.mark.parametrize("axes", (2, 3, 4))
@pytest.mark.parametrize("product", (False, True))
@pytest.mark.parametrize("complex_data", (False, True))
def test_solve_spectrum(registered_backend, axes, product, complex_data):
    arrays = [np.array([[1.1 + j / 10, 0.4], [0, 1.1 + j / 10]]) for j in range(axes)]
    if complex_data:
        arrays = [a + (0.1 + 0.04j) * np.array([[0, -1j], [1j, 0]]) for a in arrays]
    op = tensor_operator(tuple(map(registered_backend.array, arrays)), product=product)
    matrix = tensor_matrix(arrays, product=product)
    rhs = np.arange(matrix.shape[0] * 2, dtype=float).reshape(-1, 2) / 7
    queries = (stx.solve(op, registered_backend.array(rhs)), stx.slogdet(op), stx.eigvals(op))
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=4))
    answer, determinant, spectrum = plan.results(queries)
    assert np.all(np.asarray(answer.status) == stx.Status.OK)
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, rhs), atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=2e-11)
    np.testing.assert_allclose(
        np.sort_complex(np.asarray(spectrum.value)),
        np.sort_complex(np.linalg.eigvals(matrix)),
        atol=2e-6,
    )
    assert "solve_kron_multi" in plan.explain()


@pytest.mark.parametrize("product", (False, True))
def test_inverse_diagonal(registered_backend, product):
    arrays = [np.array([[0.4, -0.2], [0.3, 0.5]])] * 3
    op = tensor_operator(tuple(map(registered_backend.array, arrays)), product=product)
    result = stx.compute(stx.diagonal(stx.inv(op)), limits=stx.Limits(max_dense_entries=4))
    np.testing.assert_allclose(
        result, np.diag(np.linalg.inv(tensor_matrix(arrays, product=product))), atol=1e-12
    )


@pytest.mark.slow
@pytest.mark.parametrize("axes", (3, 4))
def test_exponential_queries(registered_backend, axes):
    arrays = [np.array([[0.1, -0.2], [0.3, 0.1]])] * axes
    op = tensor_operator(tuple(map(registered_backend.array, arrays)))
    matrix = expm(tensor_matrix(arrays))
    rhs = np.arange(len(matrix), dtype=float)
    exponential = stx.expm(op)
    for query, expected in (
        (stx.apply(exponential, registered_backend.array(rhs)), matrix @ rhs),
        (stx.solve(exponential, registered_backend.array(rhs)), np.linalg.solve(matrix, rhs)),
        (stx.diagonal(exponential), np.diag(matrix)),
        (stx.trace(exponential), np.trace(matrix)),
        (stx.dense_entries(exponential), matrix),
    ):
        limit = matrix.size if isinstance(query, DenseEntries) else 4
        inverse = isinstance(query.operator, Inverse)
        result = stx.results(
            query, limits=stx.Limits(max_dense_entries=limit), verify_residuals=not inverse
        )
        assert np.all(np.asarray(result.status) == stx.Status.OK)
        np.testing.assert_allclose(result.value, expected, atol=2e-11, rtol=2e-11)


@pytest.mark.slow
@pytest.mark.parametrize("structure", ("kron", "mapped_direct_sum", "stack"))
def test_global_cutoff(registered_backend, structure):
    arrays = [np.array([[10.0, 0], [0, 0.1], [0, 0]]), np.array([[0.05, 0], [0, 0], [0, 0]])]
    operators = tuple(stx.dense(registered_backend.array(a)) for a in arrays)
    if structure == "kron":
        op, matrix = stx.kron(*operators), reduce(np.kron, arrays)
    elif structure == "mapped_direct_sum":
        op, matrix = stx.block_diag(*operators), block_diag(*arrays)
    else:
        op, matrix = (
            stx.mapped_direct_sum(stx.dense, registered_backend.array(np.stack(arrays))),
            block_diag(*arrays),
        )
    rhs = np.arange(matrix.shape[0] * 2, dtype=float).reshape(-1, 2)
    cutoff = 0.02
    query = stx.lstsq(op, registered_backend.array(rhs), rtol=cutoff)
    result = stx.results(query, limits=stx.Limits(max_dense_entries=6))
    assert np.all(np.asarray(result.status) == stx.Status.OK)
    np.testing.assert_allclose(
        result.value, np.linalg.lstsq(matrix, rhs, rcond=cutoff)[0], atol=1e-12
    )
    pseudoinverse = stx.compute(
        stx.apply(stx.pinv(op, rtol=cutoff), registered_backend.array(np.eye(matrix.shape[0]))),
        limits=stx.Limits(max_dense_entries=6),
        errors="raise",
    )
    np.testing.assert_allclose(pseudoinverse, np.linalg.pinv(matrix, rcond=cutoff), atol=1e-12)


@pytest.mark.parametrize("product", (False, True))
def test_singular_and_nonfinite_columns(registered_backend, product):
    axes = tuple(registered_backend.array(np.array([[1.0, 0.3], [0, 1.0]])) for _ in range(3))
    shift = 0.2 if product else -1.8
    op = tensor_operator(axes, product=product, shift=shift)
    for rhs in (np.zeros(8), np.ones((8, 2))):
        result = stx.results(
            stx.solve(op, registered_backend.array(rhs)),
            limits=stx.Limits(max_dense_entries=4),
        )
        assert np.all(np.asarray(result.status) == stx.Status.UNRESOLVED)
        assert np.isnan(np.asarray(result.value)).all()
    determinant = stx.results(stx.slogdet(op), limits=stx.Limits(max_dense_entries=4))
    assert determinant.status == stx.Status.UNRESOLVED
    assert all(np.isnan(np.asarray(part)).all() for part in determinant.value)
    op = tensor_operator(axes, product=product)
    rhs = np.ones((8, 2))
    rhs[:, 1] = np.nan
    result = stx.results(
        stx.solve(op, registered_backend.array(rhs)), limits=stx.Limits(max_dense_entries=4)
    )
    np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.UNRESOLVED])
    assert np.isnan(np.asarray(result.value)[:, 1]).all()


@pytest.mark.slow
@pytest.mark.parametrize("product", (False, True))
@pytest.mark.parametrize("complex_data", (False, True))
def test_jax_implicit_derivatives(product, complex_data):
    dtype = jnp.complex128 if complex_data else jnp.float64
    a = jnp.array([[0.4, -0.2], [0.1, 0.3]], dtype=dtype)
    b = jnp.array([[0.5, 0.2], [0, 0.5]], dtype=dtype)
    c = jnp.array([[0.3, 0.1], [-0.2, 0.4]], dtype=dtype)
    rhs = jnp.arange(16, dtype=jnp.float64).reshape(8, 2).astype(dtype) / 10
    shift = jnp.array(0.7, dtype=dtype)
    if complex_data:
        a = a + 0.1j * jnp.eye(2)
    inputs = a, b, c, rhs, shift
    directions = tuple(jnp.ones_like(x) * 0.03 for x in inputs)

    def action(a, b, c, rhs, shift):
        op = tensor_operator((a, b, c), product=product, shift=shift)
        return stx.compute(stx.solve(op, rhs), limits=stx.Limits(max_dense_entries=4))

    def reference(a, b, c, rhs, shift):
        if product:
            matrix = shift * jnp.eye(8) - 0.2 * jnp.kron(jnp.kron(a, b), c)
        else:
            matrix = shift * jnp.eye(8) + 0.3 * jnp.kron(a, jnp.eye(4))
            matrix += 0.6 * jnp.kron(jnp.eye(2), jnp.kron(b, jnp.eye(2)))
            matrix += 0.9 * jnp.kron(jnp.eye(4), c)
        return jnp.linalg.solve(matrix, rhs)

    actual = jax.jit(lambda p, d: jax.jvp(action, p, d))(inputs, directions)
    expected = jax.jvp(reference, inputs, directions)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)
    bars = jax.vjp(action, *inputs)[1](jnp.ones_like(rhs))
    ref_bars = jax.vjp(reference, *inputs)[1](jnp.ones_like(rhs))
    for x, y in zip(bars, ref_bars, strict=True):
        np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)


def test_jax_exponential_derivatives():
    import jax.scipy.linalg as jl

    a = jnp.array([[0.1, -0.2], [0.3, 0.1]])
    inputs = (a, a * 0.8, a * 1.1, jnp.array(0.7), jnp.arange(8.0))
    directions = tuple(jnp.ones_like(x) * 0.03 for x in inputs)

    def action(a, b, c, shift, rhs):
        op = tensor_operator((a, b, c), shift=shift)
        return stx.compute(stx.apply(stx.expm(op), rhs), limits=stx.Limits(max_dense_entries=4))

    def reference(a, b, c, shift, rhs):
        matrix = shift * jnp.eye(8) + 0.3 * jnp.kron(a, jnp.eye(4))
        matrix += 0.6 * jnp.kron(jnp.eye(2), jnp.kron(b, jnp.eye(2)))
        matrix += 0.9 * jnp.kron(jnp.eye(4), c)
        return jl.expm(matrix) @ rhs

    actual = jax.jit(lambda p, d: jax.jvp(action, p, d))(inputs, directions)
    expected = jax.jvp(reference, inputs, directions)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)
    bars = jax.vjp(action, *inputs)[1](jnp.ones(8))
    ref_bars = jax.vjp(reference, *inputs)[1](jnp.ones(8))
    for x, y in zip(bars, ref_bars, strict=True):
        np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("product", (False, True))
def test_torch_implicit_derivative(product):
    torch = pytest.importorskip("torch")
    register_kron_multi(by_name("torch"), canonical_dtype)
    a = torch.tensor([[0.4, -0.2], [0.1, 0.3]], dtype=torch.float64, requires_grad=True)
    rhs = torch.arange(8, dtype=torch.float64)
    op = tensor_operator((a, a, a), product=product)
    result = stx.compute(stx.solve(op, rhs), limits=stx.Limits(max_dense_entries=4))
    grad = torch.autograd.grad(result.sum(), a)[0]
    eye = torch.eye(2, dtype=a.dtype)
    matrix = 0.7 * torch.eye(8, dtype=a.dtype)
    if product:
        matrix = matrix - 0.2 * torch.kron(torch.kron(a, a), a)
    else:
        matrix = matrix + 0.3 * torch.kron(torch.kron(a, eye), eye)
        matrix = matrix + 0.6 * torch.kron(torch.kron(eye, a), eye)
        matrix = matrix + 0.9 * torch.kron(torch.kron(eye, eye), a)
    expected = torch.autograd.grad(torch.linalg.solve(matrix, rhs).sum(), a)[0]
    np.testing.assert_allclose(grad, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("product", (False, True))
def test_triangular_mixed_shift_dtype(registered_backend, product):
    axis = registered_backend.array(np.eye(2, dtype=np.float32))
    rhs = registered_backend.array(np.ones(4, dtype=np.float32))
    shift = registered_backend.array(np.array(0.7, dtype=np.float64))
    result, valid = backend_of(rhs).kernels["kron_multi_triangular"](
        rhs, shift, axis, axis, product=product
    )
    assert result.dtype == rhs.dtype
    assert valid
    np.testing.assert_allclose(result, 1 / (1.7 if product else 2.7), rtol=1e-6)


@pytest.mark.parametrize("product", (False, True))
@pytest.mark.parametrize("dtype", ("float32", "float64", "complex64", "complex128"))
@pytest.mark.parametrize("matrix_rhs", (False, True))
def test_torch_triangular_vmap_derivatives(product, dtype, matrix_rhs):
    torch = pytest.importorskip("torch")
    backend = by_name("torch")
    register_kron_multi(backend, canonical_dtype)
    dtype = getattr(torch, dtype)
    axis = torch.tensor([[1.2, 0.3], [0.0, 0.8]], dtype=dtype)
    if dtype.is_complex:
        axis = axis * (1 + 0.2j)
    eye = torch.eye(2, dtype=dtype)
    matrix = (
        torch.kron(axis, axis) if product else torch.kron(axis, eye) + torch.kron(eye, axis)
    ) + 0.7 * torch.eye(4, dtype=dtype)
    shape = (3, 4, 2) if matrix_rhs else (3, 4)
    rhs = torch.arange(prod(shape), dtype=torch.float64).reshape(shape).to(dtype) / 10
    rhs.requires_grad_()

    def solve(rhs):
        return backend.kernels["kron_multi_triangular"](rhs, 0.7, axis, axis, product=product)

    actual, valid = torch.func.vmap(solve)(rhs)
    reference = torch.func.vmap(lambda b: torch.linalg.solve(matrix, b))
    expected = reference(rhs)
    assert torch.all(valid)
    torch.testing.assert_close(actual, expected)
    direction = torch.ones_like(rhs)
    tangent = torch.func.jvp(lambda b: torch.func.vmap(solve)(b)[0], (rhs,), (direction,))[1]
    expected_tangent = torch.func.jvp(reference, (rhs,), (direction,))[1]
    torch.testing.assert_close(tangent, expected_tangent)
    gradient = torch.autograd.grad(actual.abs().square().sum(), rhs)[0]
    expected_gradient = torch.autograd.grad(expected.abs().square().sum(), rhs)[0]
    torch.testing.assert_close(gradient, expected_gradient)


def test_checked_exponential_inverse_integration():
    with use_backend("numpy"):
        arrays = (np.array([[0.1, -0.2], [0.3, 0.1]]),) * 3
        op = tensor_operator(arrays)
        rhs = np.arange(8.0)
        result = stx.results(stx.solve(stx.expm(op), rhs), limits=stx.Limits(max_dense_entries=4))
        assert result.ok
        np.testing.assert_allclose(result.value, np.linalg.solve(expm(tensor_matrix(arrays)), rhs))


def test_exponential_independent_residual(registered_backend):
    from structax.rules.kronecker_exponential import exponential_kron_residual

    arrays = (np.array([[0.1, -0.2], [0.3, 0.1]]),) * 3
    converted = tuple(map(registered_backend.array, arrays))
    op = tensor_operator(converted)
    rhs = np.arange(8.0)
    result = exponential_kron_residual.body(
        stx.expm(op), tuple(stx.dense(a) for a in converted), registered_backend.array(rhs)
    )
    np.testing.assert_allclose(result, expm(tensor_matrix(arrays)) @ rhs, atol=2e-12)


def test_positive_logdet(registered_backend):
    axes = [
        stx.dense(
            registered_backend.array(np.array([[2.0, 0.1], [0.1, 1.0]])), stx.positive_definite
        )
    ] * 3
    op = stx.kron_sum(*axes) + stx.identity(8)
    result = stx.results(stx.logdet(op), limits=stx.Limits(max_dense_entries=4))
    assert result.ok
    matrix = sum(
        (
            reduce(
                np.kron,
                [np.array([[2.0, 0.1], [0.1, 1.0]]) if i == j else np.eye(2) for i in range(3)],
            )
            for j in range(3)
        ),
        np.eye(8),
    )
    np.testing.assert_allclose(result.value, np.linalg.slogdet(matrix)[1], atol=2e-12)


@pytest.mark.slow
@pytest.mark.parametrize("structure", ("kron", "mapped_direct_sum", "stack"))
@pytest.mark.parametrize("wide", (False, True))
def test_global_cutoff_rotated_complex(registered_backend, structure, wide):
    left = np.array([[1, 1j, 0], [1j, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    right = np.array([[1, -1j, 0], [-1j, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    arrays = [left @ np.diag(s) @ right for s in ((100, 10, 0), (0.1, 0.01, 0))]
    arrays = [np.pad(a, ((0, 1), (0, 0))) for a in arrays]
    if wide:
        arrays = [a.T for a in arrays]
    if structure == "kron":
        op = stx.kron(*(stx.dense(registered_backend.array(a)) for a in arrays))
        matrix = reduce(np.kron, arrays)
    elif structure == "mapped_direct_sum":
        op = stx.block_diag(*(stx.dense(registered_backend.array(a)) for a in arrays))
        matrix = block_diag(*arrays)
    else:
        op = stx.mapped_direct_sum(stx.dense, registered_backend.array(np.stack(arrays)))
        matrix = block_diag(*arrays)
    cutoff = 0.02
    rhs = np.arange(matrix.shape[0] * 2).reshape(-1, 2) * (1 + 0.3j)
    limit = max(a.size for a in arrays)
    result = stx.results(
        stx.lstsq(op, registered_backend.array(rhs), rtol=cutoff),
        limits=stx.Limits(max_dense_entries=limit),
    )
    assert np.all(np.asarray(result.status) == stx.Status.OK)
    np.testing.assert_allclose(
        result.value, np.linalg.lstsq(matrix, rhs, rcond=cutoff)[0], atol=2e-11
    )
    pseudoinverse = stx.compute(
        stx.apply(
            stx.pinv(op, rtol=cutoff),
            registered_backend.array(np.eye(matrix.shape[0], dtype=complex)),
        ),
        limits=stx.Limits(max_dense_entries=limit),
        errors="raise",
    )
    np.testing.assert_allclose(pseudoinverse, np.linalg.pinv(matrix, rcond=cutoff), atol=2e-11)


def test_mixed_precision_correction():
    axes = tuple(jnp.array([[0.4, -0.2], [0.3, 0.5]], dtype=jnp.float32) for _ in range(3))
    rhs = jnp.arange(16, dtype=jnp.float64).reshape(8, 2)
    op = tensor_operator(axes)
    plan = stx.plan(stx.solve(op, rhs), limits=stx.Limits(max_dense_entries=4))
    assert sum(i.op == "kron_multi_triangular" for i in plan._program.body) == 2
    result = plan(stx.solve(op, rhs))
    matrix = tensor_matrix([np.asarray(a, dtype=np.float64) for a in axes])
    np.testing.assert_allclose(result, np.linalg.solve(matrix, np.asarray(rhs)), atol=2e-11)


def test_jax_exponential_trace_derivative():
    import jax.scipy.linalg as jl

    a = jnp.array([[0.1, -0.2], [0.3, 0.1]])

    def action(a):
        op = tensor_operator((a, a, a))
        return stx.compute(stx.trace(stx.expm(op)), limits=stx.Limits(max_dense_entries=4))

    def reference(a):
        matrix = 0.7 * jnp.eye(8) + 0.3 * jnp.kron(a, jnp.eye(4))
        matrix += 0.6 * jnp.kron(jnp.eye(2), jnp.kron(a, jnp.eye(2)))
        matrix += 0.9 * jnp.kron(jnp.eye(4), a)
        return jnp.trace(jl.expm(matrix))

    np.testing.assert_allclose(jax.grad(action)(a), jax.grad(reference)(a), atol=2e-12)


@pytest.mark.slow
@pytest.mark.parametrize("offset", (0, 1))
def test_jax_exponential_diagonal_derivative(offset):
    import jax.scipy.linalg as jl

    a = jnp.array([[0.1, -0.2], [0.3, 0.1]])

    def action(a):
        return stx.compute(
            stx.diagonal(stx.expm(tensor_operator((a, a, a))), offset=offset),
            limits=stx.Limits(max_dense_entries=4),
        )

    def reference(a):
        matrix = 0.7 * jnp.eye(8) + 0.3 * jnp.kron(a, jnp.eye(4))
        matrix += 0.6 * jnp.kron(jnp.eye(2), jnp.kron(a, jnp.eye(2)))
        matrix += 0.9 * jnp.kron(jnp.eye(4), a)
        return jnp.diagonal(jl.expm(matrix), offset=offset)

    actual = jax.jvp(action, (a,), (a,))[1]
    expected = jax.jvp(reference, (a,), (a,))[1]
    np.testing.assert_allclose(actual, expected, atol=2e-12)
    np.testing.assert_allclose(
        jax.grad(lambda a: jnp.sum(action(a)))(a),
        jax.grad(lambda a: jnp.sum(reference(a)))(a),
        atol=2e-12,
    )


def test_zero_weight_axis(registered_backend):
    a = registered_backend.array(np.array([[0.2, -0.1], [0.3, 0.4]]))
    op = stx.kron(stx.dense(a), stx.identity(3), stx.identity(2)) + stx.identity(12)
    rhs = np.arange(12.0)
    result = stx.compute(
        stx.apply(stx.expm(op), registered_backend.array(rhs)),
        limits=stx.Limits(max_dense_entries=9),
    )
    expected = np.kron(expm(np.asarray(a)), np.eye(6)) * np.e
    np.testing.assert_allclose(result, expected @ rhs, atol=2e-12)


@pytest.mark.parametrize(
    *representative_cases(
        ("complex_data", (False, True)), ("product", (False, True)), ("axes", (2, 3, 4))
    )
)
def test_solve_spectrum_smoke(registered_backend, axes, product, complex_data):
    test_solve_spectrum(registered_backend, axes, product, complex_data)


@pytest.mark.parametrize(
    *representative_cases(("complex_data", (False, True)), ("product", (False, True)))
)
def test_jax_implicit_derivatives_smoke(product, complex_data):
    test_jax_implicit_derivatives(product, complex_data)


@pytest.mark.parametrize(*representative_cases(("axes", (3, 4))))
def test_exponential_queries_smoke(registered_backend, axes):
    test_exponential_queries(registered_backend, axes)


@pytest.mark.parametrize(
    *representative_cases(("structure", ("kron", "mapped_direct_sum", "stack")))
)
def test_global_cutoff_smoke(registered_backend, structure):
    test_global_cutoff(registered_backend, structure)


@pytest.mark.parametrize(
    *representative_cases(
        ("wide", (False, True)), ("structure", ("kron", "mapped_direct_sum", "stack"))
    )
)
def test_global_cutoff_rotated_complex_smoke(registered_backend, structure, wide):
    test_global_cutoff_rotated_complex(registered_backend, structure, wide)


@pytest.mark.parametrize(*representative_cases(("offset", (0, 1))))
def test_jax_exponential_diagonal_derivative_smoke(offset):
    test_jax_exponential_diagonal_derivative(offset)
