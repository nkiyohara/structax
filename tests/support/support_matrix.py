"""CPU support matrix with independent double-precision dense references."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx

DTYPES = ("float32", "float64", "complex64", "complex128")

TRANSFORM_CASES = ("dense_lu", "banded_lu", "sparse_gmres")


@pytest.fixture(params=("jax", "torch"))
def cpu_backend(request):
    return request.getfixturevalue(request.param + "_cpu")


@pytest.fixture
def jax_cpu():
    device = jax.devices("cpu")[0]
    with jax.default_device(device):
        yield SimpleNamespace(
            name="jax",
            device=device,
            array=jnp.asarray,
            host=np.asarray,
            key=jax.random.key,
            normal=lambda key, shape, dtype: jax.random.normal(key, shape, dtype),
        )


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    device = torch.device("cpu")

    def array(value, dtype):
        return torch.tensor(value, dtype=getattr(torch, dtype), device=device)

    def normal(key, shape, dtype):
        generator = torch.Generator(device=device).manual_seed(key.item())
        return torch.randn(shape, dtype=getattr(torch, dtype), generator=generator, device=device)

    yield SimpleNamespace(
        name="torch",
        device=device,
        array=array,
        host=to_host_array,
        key=lambda seed: array(seed, "int64"),
        normal=normal,
        torch=torch,
    )


# The backend matrix separately checks every precision and structure. Retain
# real/complex double precision here; the full transform matrix runs nightly.
@pytest.fixture(
    params=[
        pytest.param(dtype, marks=pytest.mark.slow) if dtype in ("float32", "complex64") else dtype
        for dtype in DTYPES
    ]
)
def dtype(request):
    return request.param


@pytest.fixture
def torch_compile(torch_cpu):
    # Each test captures a different program or dtype on the same Python code object.
    torch = torch_cpu.torch
    torch._dynamo.reset()
    yield torch.compile
    torch._dynamo.reset()


def _entries(dtype, real, imag=0):
    data = np.asarray(real)
    if np.dtype(dtype).kind == "c":
        data = data + 1j * np.asarray(imag)
    return data.astype(dtype)


def _wide(data):
    return data.astype(np.complex128 if np.iscomplexobj(data) else np.float64)


def _rhs(dtype, n):
    return _entries(dtype, np.linspace(-1, 2, n), np.linspace(0.5, -1, n))


def _band_data(dtype):
    diagonal = _entries(dtype, [4, 5, 6, 7])
    lower = _entries(dtype, [0.5, -0.25, 0.75], [0.25, 0.5, -0.125])
    upper = _entries(dtype, [-0.25, 0.75, 0.125], [0.5, -0.25, 0.25])
    return diagonal, lower, upper


def _band_matrix(diagonal, lower, upper):
    return np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)


def _block_matrix(a, b):
    matrix = np.zeros((len(a) + len(b), len(a) + len(b)), dtype=a.dtype)
    matrix[: len(a), : len(a)] = a
    matrix[len(a) :, len(a) :] = b
    return matrix


def _problem(backend, dtype, case, *, scale=None, rhs=None):
    d, lower, upper = _band_data(dtype)
    spd = stx.positive_definite

    def array(value):
        value = backend.array(value, dtype)
        return value if scale is None else scale * value

    matrix = _band_matrix(d, lower, upper)
    hermitian = _band_matrix(d, lower, lower.conj())
    method = None
    if case == "dense_cholesky":
        # Include a second off-diagonal so this is a stored dense problem.
        hermitian[2, 0] = _entries(dtype, 0.25, 0.125)
        hermitian[0, 2] = hermitian[2, 0].conj()
        operator, reference = stx.dense(array(hermitian), spd), hermitian
    elif case == "dense_lu":
        operator, reference = stx.dense(array(matrix)), matrix
    elif case == "diagonal":
        operator, reference = stx.diag(array(d)), np.diag(d)
    elif case == "triangular":
        operator, reference = stx.triangular(array(matrix)), np.tril(matrix)
    elif case == "banded_cholesky":
        operator, reference = (
            stx.banded((array(lower), array(d), array(lower.conj())), (-1, 0, 1), spd),
            hermitian,
        )
    elif case == "banded_lu":
        operator, reference = stx.banded((array(lower), array(d), array(upper)), (-1, 0, 1)), matrix
    elif case == "toeplitz":
        column = _entries(dtype, [4, 0.25, -0.5, 0.125], [0, 0.5, 0.125, -0.25])
        offsets = np.arange(len(column))[:, None] - np.arange(len(column))
        reference = np.where(offsets < 0, column[-offsets].conj(), column[offsets])
        operator = stx.toeplitz(array(column), spd)
    elif case in ("circulant", "kronecker_sum"):
        column = _entries(dtype, [3, -0.25, -0.25], [0, -0.5, 0.5])
        offsets = (np.arange(len(column))[:, None] - np.arange(len(column))) % len(column)
        operator, reference = stx.circulant(array(column), spd), column[offsets]
        if case == "kronecker_sum":
            operator = stx.kron(
                stx.dense(array(hermitian), spd), stx.identity(len(column))
            ) + stx.kron(stx.identity(len(d)), operator)
            reference = np.kron(hermitian, np.eye(len(column))) + np.kron(np.eye(len(d)), reference)
    elif case == "woodbury":
        u = _entries(dtype, [[0.5], [1], [-0.5], [0.25]], [[1], [0], [0.25], [-0.5]])
        operator = stx.diag(array(d), spd) + stx.low_rank(array(u))
        reference = np.diag(_wide(d)) + _wide(u) @ _wide(u).conj().T
    elif case == "block_diagonal":
        operator = stx.block_diag(stx.diag(array(d)), stx.triangular(array(matrix)))
        reference = _block_matrix(np.diag(d), np.tril(matrix))
    elif case == "stack":
        blocks = np.stack((matrix, matrix.T * 2))
        operator = stx.structures.mapped_direct_sum(stx.dense, array(blocks))
        reference = _block_matrix(*blocks)
    else:
        is_cg = case == "sparse_cg"
        reference = hermitian if is_cg else matrix
        rows, cols = np.nonzero(reference)
        props = (spd,) if is_cg else ()
        operator = stx.sparse(
            array(reference[rows, cols]),
            backend.array(rows, "int32"),
            backend.array(cols, "int32"),
            reference.shape,
            *props,
        )
        options = dict(rtol=16 * float(np.finfo(dtype).eps), max_iterations=12, preconditioner=None)
        method = (
            stx.methods.CG(**options) if is_cg else stx.methods.GMRES(restart=len(d), **options)
        )
    vector = _rhs(dtype, len(reference))
    rhs = backend.array(vector, dtype) if rhs is None else rhs
    return stx.solve(operator, rhs, method=method), _wide(reference), _wide(vector)


def assert_within_roundoff(actual, expected, dtype, *, eps_multiple=64):
    tolerance = eps_multiple * np.finfo(dtype).eps
    assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def _value(result, backend, dtype):
    assert bool(result.ok), result
    assert result.value.device == backend.device
    data = backend.host(result.value)
    assert data.dtype == np.dtype(dtype)
    assert np.isfinite(data).all()
    return data


def _transform_problem(backend, dtype, case):
    query, matrix, rhs = _problem(backend, dtype, case)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))

    def request(scale, vector):
        queries, _, _ = _problem(backend, dtype, case, scale=scale, rhs=vector)
        return queries

    scale = backend.array(1, dtype)
    weight = _wide(_rhs(dtype, len(rhs))[::-1])
    solution = np.linalg.solve(matrix, rhs)
    rhs_bar = np.linalg.solve(matrix.conj().T, weight)
    scale_bar = -np.vdot(solution, weight)
    return request, plan, (scale, query.vector), weight, (scale_bar, rhs_bar)


def _exported_solve(dtype):
    from jax import export

    def query(d, b):
        return stx.solve(stx.diag(d), b)

    d = jnp.array([2, 4], dtype=dtype)
    b = jnp.asarray(_rhs(dtype, 2))
    inputs = d, b
    plan = stx.plan(query(*inputs))

    def run(d, b):
        return plan.results(query(d, b))

    def arrays(d, b):
        result = run(d, b)
        return result.value, result.status, result.diagnostics.backward_error

    return export, inputs, run, arrays
