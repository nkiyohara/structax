"""Exact, estimated, and differentiated diagonals away from the main diagonal."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import kernels
from structax.kernels import streams
from structax.operators import Zero
from structax.queries import DiagonalEntries

NO_FORM = stx.Limits(max_dense_entries=0)


def matrix(shape, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)


def mapped_direct_sum(*blocks):
    shape = tuple(sum(b.shape[i] for b in blocks) for i in (0, 1))
    total = np.zeros(shape, dtype=np.result_type(*blocks))
    row = col = 0
    for block in blocks:
        m, n = block.shape
        total[row : row + m, col : col + n] = block
        row, col = row + m, col + n
    return total


def cases():
    square, wide, tall = matrix((5, 5)), matrix((4, 6), 1), matrix((6, 3), 2)
    yield "dense square", stx.dense(square), square
    yield "dense wide", stx.dense(wide), wide
    yield "dense tall", stx.dense(tall), tall
    yield "diagonal", stx.diag(square[0]), np.diag(square[0])
    eye = np.eye(5, dtype=np.complex64)
    yield "identity", stx.identity(5, dtype=np.complex64), eye
    zero = np.zeros_like(wide)
    yield "zero", Zero(zero.shape, zero.dtype), zero
    yield "unit lower", stx.triangular(square, unit=True), np.tril(square, -1) + eye
    yield "upper", stx.triangular(square, lower=False), np.triu(square)

    band_offsets = (-3, -1, 0, 2)
    bands = tuple(np.diagonal(square, k).copy() for k in band_offsets)
    yield (
        "banded",
        stx.banded(bands, band_offsets),
        sum(np.diag(values, k) for k, values in zip(band_offsets, bands, strict=True)),
    )

    column, row = square[:, 0], square[0, ::-1]
    toeplitz = np.diag(np.full(5, column[0]))
    for k in (1, 2):
        toeplitz += np.diag(np.full(5 - k, column[k]), -k)
    explicit = toeplitz + np.diag(np.full(4, row[1]), 1)
    implied = toeplitz + np.tril(toeplitz, -1).conj().T
    yield "toeplitz", stx.toeplitz(column[:3], row=row[:2], n=5), explicit
    yield "one-sided toeplitz", stx.toeplitz(column[:3], n=5), implied
    rows, cols = np.indices(square.shape)
    yield "circulant", stx.circulant(column), column[(rows - cols) % len(column)]

    indices = np.array([3, 1, 4, 0, 2], dtype=np.uint16)
    yield "permutation", stx.permutation(indices), eye.real[indices]
    indices = np.array([5, 1, 3, 3], dtype=np.uint16)
    select = stx.selection(indices, 6)
    picks = np.eye(6, dtype=np.float32)[indices]
    yield "selection", select, picks

    rows = np.array([0, 0, 1, 1, 2, 3, 3], np.int16)
    cols = np.array([0, 2, 0, 0, 3, 0, 5], np.uint32)
    data = square.ravel()[: len(rows)].copy()
    sparse = np.zeros_like(wide)
    np.add.at(sparse, (rows, cols), data)
    yield "sparse", stx.sparse(data, rows, cols, wide.shape), sparse

    other = matrix(wide.shape, 3)
    a, b = stx.dense(wide), stx.dense(other)
    yield "sum", a - (0.5 + 0.25j) * b, wide - (0.5 + 0.25j) * other
    yield "multiply", stx.tensor_ops.multiply(a, b), wide * other
    yield (
        "block diagonal square",
        stx.block_diag(stx.dense(square), stx.identity(2)),
        mapped_direct_sum(square, eye[:2, :2]),
    )
    yield (
        "block diagonal rectangular",
        stx.block_diag(a, stx.dense(tall), stx.dense(square)),
        (mapped_direct_sum(wide, tall, square)),
    )

    for name, mat in (("square", square), ("rectangular", wide)):
        batch = np.stack((mat, 2j * mat, -mat, mat.conj()))
        yield (
            f"stack {name}",
            stx.structures.mapped_direct_sum(stx.dense, batch),
            mapped_direct_sum(*batch),
        )

    yield "product", a @ stx.dense(tall), wide @ tall
    d = column[:4]
    yield "diagonal sandwich", a.T @ stx.diag(d) @ b, wide.T @ np.diag(d) @ other
    inner = matrix((6, 6), 4)
    yield "selected product", select @ stx.dense(inner) @ select.H, picks @ inner @ picks.T
    yield "repeated selection", select @ select.H, picks @ picks.T
    yield "kronecker square", stx.kron(stx.dense(square), stx.diag(d)), np.kron(square, np.diag(d))
    yield "kronecker rectangular", stx.kron(a, stx.dense(tall)), np.kron(wide, tall)
    grid = stx.kron(stx.dense(square[:2, :3]), stx.dense(square[:3, :2]))
    yield (
        "selected kronecker",
        select @ grid @ select.H,
        (picks @ np.kron(square[:2, :3], square[:3, :2]) @ picks.T),
    )


@pytest.mark.slow
@pytest.mark.parametrize(("operator", "dense"), [pytest.param(a, d, id=n) for n, a, d in cases()])
def test_structured_offsets(operator, dense):
    for a, expected in ((operator, dense), (operator.T, dense.T), (operator.H, dense.conj().T)):
        offsets = (-expected.shape[0], -3, -1, 0, 1, 2, expected.shape[1])
        queries = tuple(stx.diagonal(a, offset) for offset in offsets)
        with jax.enable_x64(False):
            answers = stx.results(queries, limits=NO_FORM)
        for offset, answer in zip(offsets, answers, strict=True):
            assert answer.ok, offset
            reference = np.diagonal(expected, offset)
            assert answer.value.dtype == reference.dtype
            np.testing.assert_allclose(answer.value, reference, atol=2e-5, rtol=2e-5)


def test_offset_validation_and_empty_dtype():
    matrix = np.arange(12, dtype=np.int16).reshape(3, 4)
    a = stx.dense(matrix)
    assert DiagonalEntries(operator=a, offset=np.int64(-2)).offset == -2
    assert type(stx.diagonal(a, offset=np.int16(1)).offset) is int
    with pytest.raises(TypeError, match="integer"):
        DiagonalEntries(operator=a, offset=1.0)
    with pytest.raises(TypeError, match="integer"):
        stx.diagonal(a, offset="1")
    assert repr(stx.diagonal(a, offset=0)) == repr(stx.diagonal(a))
    assert "offset=-2" in repr(stx.diagonal(a, -2))
    for offset in (-(10**100), 10**100, 2):
        answer = stx.results(stx.diagonal(a, offset))
        assert answer.ok
        reference = (
            np.empty((0,), dtype=matrix.dtype) if abs(offset) > 4 else np.diagonal(matrix, offset)
        )
        np.testing.assert_array_equal(answer.value, reference, strict=True)


def test_offset_fallback_streams_columns():
    a = matrix((5, 7))
    op = stx.linear(lambda x, data: data @ x, a.shape, a.dtype, inputs=(jnp.asarray(a),))
    query = stx.diagonal(op, 2)
    plan = stx.plan(query, limits=NO_FORM)
    assert "diagonal_by_columns" in plan.explain()
    result = plan.results(query)
    assert result.ok
    np.testing.assert_array_equal(result.value, np.diagonal(a, 2))


@pytest.mark.usefixtures("jax_x64_disabled")
def test_offset_sparse_and_selection_wide_unsigned_indices():
    # The coordinate exceeds a signed index word even though the answer has three entries.
    offset = 2**31 + 10
    rows = np.array([0, 1, 1, 2, 3], dtype=np.int32)
    cols = np.array([offset, offset + 1, offset + 1, 0, offset + 2], dtype=np.uint32)
    a = stx.sparse(np.arange(1, 6, dtype=np.float32), rows, cols, (4, offset + 3))
    s = stx.selection(cols, offset + 3)
    for operator, expected in ((a, [1, 5, 0]), (s, [1, 1, 0])):
        values = stx.results(
            (stx.diagonal(operator, offset), stx.diagonal(operator.H, -offset)),
            limits=NO_FORM,
        )
        for answer in values:
            assert answer.ok
            np.testing.assert_array_equal(answer.value, expected)


def test_offset_kronecker_on_a_large_grid():
    small = stx.dense(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    a = stx.kron(stx.identity(65536), stx.identity(65536), small)
    k = a.shape[1] - 3
    answers = stx.results((stx.diagonal(a, k), stx.diagonal(a.H, -k)), limits=NO_FORM)
    for answer in answers:
        assert answer.ok
        np.testing.assert_array_equal(answer.value, np.zeros(3, dtype=np.float32), strict=True)


def test_nonempty_offsets_check_sparse_and_selection_coordinates():
    select = stx.selection(np.array([1, 4, 0]), 4)
    data = np.array([1.0, 2.0], dtype=np.float32)
    sparse = stx.sparse(data, np.array([0, 3]), np.array([1, 2]), (3, 4))
    for a in (select, sparse):
        nonempty, empty = stx.results((stx.diagonal(a, 1), stx.diagonal(a, 4)), limits=NO_FORM)
        assert nonempty.status == stx.Status.VIOLATED
        assert np.isnan(nonempty.value).all()
        assert empty.ok and empty.value.shape == (0,)


def test_hutchinson_uses_the_paired_probe_columns():
    a = jnp.asarray(matrix((5, 7)))
    key, method = jax.random.key(14), stx.methods.Hutchinson(4096)
    op = stx.dense(a)
    z = kernels.rademacher(
        kernels.fold_in(key, tag=streams.HUTCHINSON),
        shape=(a.shape[1], method.num_probes),
        dtype=a.dtype,
    )
    images = a @ z
    offsets = (-3, 0, 2, 100)
    answers = stx.results(tuple(stx.diagonal(op, k, method=method, key=key) for k in offsets))
    for k, answer in zip(offsets, answers, strict=True):
        assert answer.ok
        expected = np.diagonal(a, k)
        row, col = max(-k, 0), max(k, 0)
        r, c = slice(row, row + expected.size), slice(col, col + expected.size)
        samples = z[c].conj() * images[r]
        np.testing.assert_allclose(
            answer.value, (samples / method.num_probes).sum(axis=1), atol=2e-6
        )
        np.testing.assert_allclose(
            answer.diagnostics.standard_error,
            samples.std(axis=1, ddof=1) / method.num_probes**0.5,
            atol=1e-7,
        )
        assert np.all(np.abs(answer.value - expected) < 5 * answer.diagnostics.standard_error)
        repeated = stx.compute(stx.diagonal(op, k, method=method, key=key))
        np.testing.assert_array_equal(answer.value, repeated)

    original = stx.results(stx.diagonal(op, method=method, key=key))
    np.testing.assert_array_equal(answers[1].value, original.value)
    np.testing.assert_array_equal(
        answers[1].diagnostics.standard_error, original.diagnostics.standard_error
    )


@pytest.mark.slow
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("estimated", [False, True])
@pytest.mark.parametrize("offset", [-2, 1, 7])
def test_jax_offset_diagonal_differentiation(complex_values, estimated, offset):
    data, change = (jnp.asarray(matrix((4, 7), seed)) for seed in (6, 7))
    if not complex_values:
        data, change = data.real, change.real
    key, method = (jax.random.key(9), stx.methods.Hutchinson(11)) if estimated else (None, None)

    def value(a):
        return stx.compute(
            stx.diagonal(stx.dense(a), offset, method=method, key=key), limits=NO_FORM
        )

    def reference(a):
        if not estimated:
            return jnp.diagonal(a, offset=offset)
        r, c = max(-offset, 0), max(offset, 0)
        n = max(0, min(a.shape[0] - r, a.shape[1] - c))
        probes = kernels.rademacher(
            kernels.fold_in(key, tag=streams.HUTCHINSON),
            shape=(a.shape[1], method.num_probes),
            dtype=a.dtype,
        )
        return (probes[c : c + n].conj() * (a @ probes)[r : r + n]).mean(axis=1)

    actual, tangent = jax.jit(lambda a, da: jax.jvp(value, (a,), (da,)))(data, change)
    cotangent = jnp.arange(actual.size, dtype=data.real.dtype) - 0.4
    if complex_values:
        cotangent = (1 + 2j) * cotangent
    assert actual.dtype == data.dtype
    np.testing.assert_allclose(actual, reference(data), atol=1e-6)
    np.testing.assert_allclose(tangent, reference(change), atol=1e-6)

    def grad(f):
        return jax.jit(jax.grad(lambda a: jnp.vdot(cotangent, f(a)).real))(data)

    gradient = grad(value)
    np.testing.assert_allclose(gradient, grad(reference), atol=1e-6)
    np.testing.assert_allclose(
        (gradient * change).sum().real, jnp.vdot(cotangent, tangent).real, atol=2e-6
    )


@pytest.mark.slow
@pytest.mark.parametrize("offset", [-2, 1])
def test_inverse_hutchinson_offset_differentiates_the_same_solves(offset):
    with jax.enable_x64():
        a = jnp.asarray(matrix((4, 4), 11), dtype=jnp.complex128)
        a = a @ a.conj().T + 2 * jnp.eye(4)
        change = jnp.asarray(matrix(a.shape, 12), dtype=a.dtype)
        key = jax.random.key(15)
        method = stx.methods.Hutchinson(
            7, inner_method=stx.methods.CG(rtol=1e-12, preconditioner=None)
        )
        probes = kernels.rademacher(
            kernels.fold_in(key, tag=streams.HUTCHINSON),
            shape=(4, method.num_probes),
            dtype=a.dtype,
        )
        row, col = max(-offset, 0), max(offset, 0)
        count = 4 - abs(offset)

        def value(matrix):
            op = stx.inv(stx.dense(matrix, stx.positive_definite))
            return stx.compute(stx.diagonal(op, offset, method=method, key=key))

        def reference(matrix):
            image = jnp.linalg.solve(matrix, probes)
            return (probes[col : col + count].conj() * image[row : row + count]).mean(axis=1)

        bar = jnp.arange(count) + 0.2j
        actual, tangent = jax.jvp(value, (a,), (change,))
        expected, expected_tangent = jax.jvp(reference, (a,), (change,))
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_allclose(tangent, expected_tangent, atol=1e-10)
        gradient = jax.grad(lambda x: jnp.vdot(bar, value(x)).real)(a)
        np.testing.assert_allclose(
            (gradient * change).sum().real, jnp.vdot(bar, tangent).real, atol=1e-10
        )


@pytest.mark.torch
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("offset", [-1, 2])
def test_torch_offset_product_and_vjp(complex_values, offset):
    torch = pytest.importorskip("torch")
    a, change = (torch.tensor(matrix((4, 5), seed)) for seed in (8, 9))
    right = torch.tensor(matrix((4, 6), 10))
    if not complex_values:
        a, change, right = a.real, change.real, right.real

    def value(a):
        operator = stx.dense(a).H @ stx.dense(right)
        return stx.compute(stx.diagonal(operator, offset), limits=NO_FORM)

    def reference(a):
        return torch.diagonal(a.mH @ right, offset=offset)

    result, tangent = value(a), value(change)
    expected, expected_tangent = torch.func.jvp(reference, (a,), (change,))
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(tangent, expected_tangent)
    cotangent = torch.arange(result.numel(), dtype=a.real.dtype).to(result.dtype) + 0.3
    if complex_values:
        cotangent = (1 + 0.5j) * cotangent
    _, pullback = torch.func.vjp(value, a)
    _, expected_pullback = torch.func.vjp(reference, a)
    (gradient,) = pullback(cotangent)
    (expected_gradient,) = expected_pullback(cotangent)
    torch.testing.assert_close(gradient, expected_gradient)
    torch.testing.assert_close(
        torch.vdot(gradient.flatten(), change.flatten()).real,
        torch.vdot(cotangent, tangent).real,
    )


@pytest.mark.parametrize(
    *representative_cases(
        ("offset", [-2, 1, 7]), ("estimated", [False, True]), ("complex_values", [False, True])
    )
)
def test_jax_offset_diagonal_differentiation_smoke(complex_values, estimated, offset):
    test_jax_offset_diagonal_differentiation(complex_values, estimated, offset)


@pytest.mark.parametrize(
    *representative_cases(
        (("operator", "dense"), [pytest.param(a, d, id=n) for n, a, d in cases()])
    )
)
def test_structured_offsets_smoke(operator, dense):
    test_structured_offsets(operator, dense)


@pytest.mark.parametrize(*representative_cases(("offset", [-2, 1])))
def test_inverse_hutchinson_offset_differentiates_the_same_solves_smoke(offset):
    test_inverse_hutchinson_offset_differentiates_the_same_solves(offset)
