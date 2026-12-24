"""CPU matrix for NumPy and newer operators.

JAX CPU, PyTorch CPU and NumPy CPU run the same rules in this matrix.
CUDA verification is performed separately; this module does not exercise
CUDA or TPU execution.
"""

import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import convolve
from scipy.sparse import coo_array
from support.cases import all_axis_cases as representative_cases
from support.support_matrix import DTYPES, _problem, assert_within_roundoff
from support.support_matrix import jax_cpu as jax_cpu
from support.support_matrix import torch_cpu as torch_cpu

import structax as stx
from structax import kernels
from structax.backends import backend_of, by_name, providing, use_backend
from structax.planner.structure import separate_inputs


@pytest.fixture
def numpy_cpu():
    with use_backend("numpy"):
        yield SimpleNamespace(
            name="numpy",
            array=lambda value, dtype: np.asarray(value, dtype=dtype),
            host=np.asarray,
            key=lambda seed: np.asarray(seed, dtype=np.int64),
        )


@pytest.fixture(params=("jax", "torch", "numpy"))
def cpu(request):
    return request.getfixturevalue(request.param + "_cpu")


@pytest.mark.usefixtures("jax_x64_disabled")
def test_numpy_dispatch_is_explicit():
    values = np.array([2, 4], np.float64)
    assert backend_of().name == backend_of(values).name == "jax"
    with use_backend("numpy") as backend:
        assert backend is by_name("numpy") is backend_of(values) is backend_of()
        assert backend in providing("matmul")
        operator = stx.diag(values)
        plan = stx.plan(stx.solve(operator, values))
        assert plan.backend is backend
        result = plan.results(stx.solve(operator, values))
        assert result.ok
        assert isinstance(result.value, np.ndarray) and result.value.dtype == values.dtype
    assert backend_of(values).name == "jax"
    assert by_name("numpy") not in providing("matmul")
    assert isinstance(stx.compute(stx.apply(stx.diag(values), values)), jax.Array)


def test_numpy_runs_with_no_jax_or_torch_imports():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

class WithoutJaxOrTorch:
    def find_spec(self, name, path=None, target=None):
        if name in ("jax", "jaxlib", "torch"):
            raise ModuleNotFoundError(name=name)

sys.meta_path.insert(0, WithoutJaxOrTorch())
import numpy as np
import structax as stx
a = stx.dense(np.array([[3., 1.], [1., 2.]]), stx.positive_definite)
result = stx.results(stx.solve(a, np.array([1., 2.])))
assert result.ok and isinstance(result.value, np.ndarray)
np.testing.assert_allclose(result.value, [0, 1], atol=1e-15)
""",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_numpy_explicit_ad_refusals(numpy_cpu):
    backend = backend_of()
    vector = numpy_cpu.array([1.0, 2.0], "float64")
    for operation in (backend.jvp, backend.vjp, backend.grad, backend.kernels["directional"]):
        with pytest.raises(stx.Unsupported, match="eager-only.*no automatic differentiation"):
            operation(lambda x: x, vector, vector)
    with pytest.raises(stx.Unsupported, match="eager-only"):
        jax.jit(lambda x: stx.compute(stx.apply(stx.diag(x), x)))(jnp.asarray(vector))
    a = stx.linear(lambda x: x, (2, 2), vector.dtype)
    with pytest.raises(stx.Unsupported, match="explicit adjoint"):
        stx.compute(stx.apply(a.H, vector))


_CORE = (
    ("dense_cholesky", 0),
    ("dense_lu", 0),
    ("diagonal", 0),
    ("triangular", 0),
    ("banded_cholesky", 0),
    ("banded_lu", 0),
    ("toeplitz", 0),
    ("circulant", 0),
    ("kronecker_sum", 16),
    ("woodbury", 1),
    ("block_diagonal", 0),
    ("stack", 0),
    ("sparse_cg", 0),
    ("sparse_gmres", 0),
)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("case", "form"), _CORE, ids=[case for case, _ in _CORE])
def test_numpy_core_solves(numpy_cpu, dtype, case, form):
    query, matrix, rhs = _problem(numpy_cpu, dtype, case)
    result = stx.results(query, limits=stx.Limits(max_dense_entries=form))
    assert result.ok
    assert result.value.dtype == np.dtype(dtype)
    assert_within_roundoff(result.value, np.linalg.solve(matrix, rhs), dtype)
    _check_solve(query, result, matrix, rhs, dtype)


def _check_solve(query, result, matrix, rhs, dtype, *, host=np.asarray):
    solution = host(result.value)
    residual = np.linalg.norm(rhs - matrix @ solution)
    if query.method is None:
        bound = 8 * len(rhs) * np.finfo(dtype).eps
        denominator = np.linalg.norm(matrix, 2) * np.linalg.norm(solution) + np.linalg.norm(rhs)
        assert residual <= bound * denominator
        assert 0 <= result.diagnostics.backward_error <= bound
    elif isinstance(query.method, stx.methods.ADI):
        assert residual <= 1.05 * (32 * np.finfo(dtype).eps) * np.linalg.norm(rhs)
    else:
        assert residual <= 1.05 * query.method.rtol * np.linalg.norm(rhs)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("entries", "properties", "status"),
    [
        ([[1, 2], [2, 1]], (stx.positive_definite,), stx.Status.VIOLATED),
        ([[1, 2], [2, 4]], (), stx.Status.UNRESOLVED),
    ],
)
def test_failed_solves_agree(cpu, dtype, entries, properties, status):
    matrix = stx.dense(cpu.array(entries, dtype), *properties)
    rhs = cpu.array([[1, 2], [3, -1]], dtype)
    result = stx.results(stx.solve(matrix, rhs))
    assert np.all(cpu.host(result.status) == status)
    assert np.isnan(cpu.host(result.value)).all()
    assert cpu.host(result.value).dtype == np.dtype(dtype)


def test_iteration_budget_status_agrees(cpu):
    a = stx.diag(cpu.array([2, 4], "float64"), stx.positive_definite)
    rhs = cpu.array([1, 2], "float64")
    method = stx.methods.CG(max_iterations=0, preconditioner=None)
    result = stx.results(stx.solve(a, rhs, method=method))
    assert result.status == stx.Status.NOT_CONVERGED
    assert np.isnan(cpu.host(result.value)).all()


def test_scipy_coo_converts_to_a_numpy_plan(numpy_cpu):
    from structax.interop.scipy import from_scipy_sparse

    coo = coo_array(([1.0, 2.0, 4.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
    operator = from_scipy_sparse(coo, stx.positive_definite, backend="numpy", static_pattern=True)
    result = stx.results(
        stx.solve(operator, np.array([6.0, 8.0])), limits=stx.Limits(max_dense_entries=0)
    )
    assert result.ok and isinstance(result.value, np.ndarray)
    np.testing.assert_allclose(result.value, [2, 2])


def test_numpy_eigh_reads_only_the_lower_triangle(numpy_cpu):
    matrix = np.array([[3.0, np.nan], [1.0, 2.0]])
    values, vectors = kernels.eigh(matrix)
    np.testing.assert_allclose((vectors * values) @ vectors.T, [[3, 1], [1, 2]])


@dataclass(frozen=True)
class Case:
    operator: object
    matrix: np.ndarray
    kind: str = "apply"
    method: object = None
    form: int = 0


def _pseudoinverse(array, data):
    matrix = data([[3, 2, 1], [-1, 4, 2]], [[1, 0, 0], [0, -1, 0]])
    return Case(stx.pinv(stx.dense(array(matrix))), np.linalg.pinv(matrix), form=6)


def _null_space(array, data):
    matrix = data([[3, 2, 1], [-1, 4, 2]], [[1, 0, 0], [0, -1, 0]])
    return Case(
        stx.linalg.null_space(stx.dense(array(matrix))),
        np.eye(3) - np.linalg.pinv(matrix) @ matrix,
        form=6,
    )


def _tensor_train(array, data):
    a = data([[2, 0.25], [0.5, 3]], [[0, 0.125], [-0.25, 0]])
    b = data([[4, -0.25], [0.125, 5]])
    cores = (array(a[None, ..., None]), array(b[None, ..., None]))
    return Case(stx.structures.tensor_train(cores).H, np.kron(a, b).conj().T)


def _semiseparable(array, data):
    d = data([3, 4, 5, 6])
    u = data([[0.5], [-0.25], [0.125], [0.25]], [[0.125], [0], [0.25], [0]])
    v = data([[0.25], [0.125], [0.375], [-0.125]])
    lower = np.tril(u @ v.T, -1)
    operator = stx.structures.semiseparable(
        array(d),
        array(u),
        array(v),
        stx.positive_definite,
        transitions=None,
        chunk_size=2,
    )
    return Case(operator, np.diag(d) + lower + lower.conj().T, "solve")


def _block_banded(array, data):
    a = data([[3, 0.25], [0.5, 4]], [[0, 0.125], [-0.125, 0]])
    b = data([[4, -0.25], [0.125, 5]])
    c = data([[0.125, 0.25], [0.125, -0.25]])
    diagonal, lower, upper = np.stack((a, b)), c[None], (-c.T)[None]
    operator = stx.structures.block_tridiagonal(array(diagonal), array(lower), upper=array(upper))
    return Case(operator, np.block([[a, upper[0]], [lower[0], b]]), "solve")


def _static_sparse(array, data):
    matrix = data([[4, 1, 0], [1, 5, 2], [0, 2, 6]], [[0, -0.5, 0], [0.5, 0, 0], [0, 0, 0]])
    i, j = np.nonzero(matrix)
    operator = stx.sparsity.static_sparse(
        array(matrix[i, j]),
        i,
        j,
        matrix.shape,
        stx.positive_definite,
    )
    return Case(operator, matrix, "solve")


def _tiled_kernel(array, data):
    x = data([0.5, 0.25, -1, 2], [0, 0.25, 0.125, 1])
    y = data([0.25, 1, -0.5], [0.25, 0, -0.5])

    def entries(left, right):
        return left[:, None] * right[None, :] + 1

    return Case(
        stx.structures.tiled_kernel(entries, array(x), right=array(y), tile_size=2), entries(x, y)
    )


def _convolution(array, data):
    taps = data([0.5, -1, 0.25], [0, 0.125, 0])
    matrix = np.stack([convolve(col, taps, mode="same") for col in np.eye(4)], axis=1)
    return Case(stx.structures.convolution(array(taps), (4,), boundary="same"), matrix)


def _sylvester(array, data):
    a = data([[3, -1], [1, 3]], [[0.2, 0], [0, -0.1]])
    b = data([[4, -0.6, 0.2], [0.5, 4, 0.25], [0, 0.1, 5]])
    operator = stx.kron(stx.dense(array(a)), stx.identity(3))
    operator += stx.kron(stx.identity(2), stx.dense(array(b)).T)
    return Case(operator, np.kron(a, np.eye(3)) + np.kron(np.eye(2), b.T), "solve", form=9)


def _adi(array, data, dtype):
    a, b = data([2, 2]), data([1, 1.5, 2])
    operator = stx.kron(stx.diag(array(a)), stx.identity(3))
    operator += stx.kron(stx.identity(2), stx.diag(array(b)))
    method = stx.methods.ADI(bounds=((2, 2), (1, 2)))
    return Case(operator, np.diag((a[:, None] + b).ravel()), "solve", method)


def _graph_probing(array, data):
    matrix = data([[3, 1, 0], [0.5, 4, 0.125], [0, -0.25, 5]])
    rows, cols = np.nonzero(matrix)
    return Case(stx.dense(array(matrix)), matrix, "diagonal", stx.methods.GraphProbing(rows, cols))


def _matrix_function(array, data):
    a = data([[3, 1], [1, 2]], [[0, -0.25], [0.25, 0]])
    values, vectors = np.linalg.eigh(a)
    return Case(
        stx.linalg.sqrtm(stx.dense(array(a), stx.positive_definite)),
        (vectors * np.sqrt(values)) @ vectors.conj().T,
    )


_STRUCTURED = (
    _pseudoinverse,
    _null_space,
    _tensor_train,
    _semiseparable,
    _block_banded,
    _static_sparse,
    _tiled_kernel,
    _convolution,
    _sylvester,
    _adi,
    _graph_probing,
    _matrix_function,
)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("build", _STRUCTURED, ids=[build.__name__[1:] for build in _STRUCTURED])
def test_structured_operators_across_backends_and_dtypes(cpu, dtype, build):
    def array(values):
        return cpu.array(values, dtype)

    def data(real, imag=0):
        value = np.array(real, dtype=dtype)
        return (
            value + np.array(1j * np.asarray(imag), dtype=dtype)
            if value.dtype.kind == "c"
            else value
        )

    case = build(array, data, dtype) if build is _adi else build(array, data)
    rhs = data(np.linspace(0.5, 2, case.matrix.shape[1]), 0.125)
    b = array(rhs)
    if case.kind == "diagonal":
        query = stx.diagonal(case.operator, method=case.method)
        expected = np.diag(case.matrix)
    elif case.kind == "solve":
        query = stx.solve(case.operator, b, method=case.method)
        expected = np.linalg.solve(case.matrix, rhs)
    else:
        query = stx.apply(case.operator, b)
        expected = case.matrix @ rhs
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=case.form))
    if build is _sylvester:
        assert "schur" in {ins.op for ins in plan._program.body}
    result = plan.results(query)
    assert result.ok, result
    value = cpu.host(result.value)
    expected_dtype = (
        np.result_type(dtype, np.complex64) if build is _convolution else np.dtype(dtype)
    )
    assert value.dtype == expected_dtype
    assert_within_roundoff(value, expected, dtype, eps_multiple=256)
    if case.kind == "solve":
        _check_solve(query, result, case.matrix, rhs, dtype, host=cpu.host)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", ("exact", "lanczos", "lobpcg"))
def test_eigenpair_residuals(cpu, dtype, method):
    values = np.arange(1, 6, dtype=np.empty((), dtype=dtype).real.dtype)
    a = stx.diag(cpu.array(values, dtype), stx.positive_definite)
    tolerance = 128 * np.finfo(dtype).eps
    options = (
        {}
        if method == "exact"
        else {
            "method": {"lanczos": stx.methods.Lanczos, "lobpcg": stx.methods.LOBPCG}[method](
                rtol=tolerance
            ),
            "k": 2,
            "which": "largest",
            "key": cpu.key(7),
        }
    )
    result = stx.results(stx.eigenpairs(a, **options), limits=stx.Limits(max_dense_entries=0))
    assert result.ok, result
    observed, vectors = map(cpu.host, result.value)
    expected = values if method == "exact" else values[::-1][:2]
    assert_within_roundoff(observed, expected, dtype)
    assert_within_roundoff(values[:, None] * vectors, vectors * observed, dtype, eps_multiple=256)
    assert_within_roundoff(
        vectors.conj().T @ vectors, np.eye(len(observed)), dtype, eps_multiple=256
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_singular_triplets_reconstruct(cpu, dtype):
    matrix = np.array([[2, 1, 3], [0.5, 4, -1]], dtype=dtype)
    if np.iscomplexobj(matrix):
        matrix[0, 2] += 0.5j
    a = stx.dense(cpu.array(matrix, dtype))
    result = stx.results(stx.singular_triplets(a))
    assert result.ok
    u, s, v = map(cpu.host, result.value)
    assert_within_roundoff(s, np.linalg.svd(matrix, compute_uv=False), dtype)
    assert_within_roundoff((u * s) @ v.conj().T, matrix, dtype)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("preconditioner", (stx.methods.Nystrom, stx.methods.PivotedCholesky))
def test_keyed_preconditioners(cpu, dtype, preconditioner):
    matrix = np.diag(np.array([9, 7, 5, 3, 2], dtype=dtype))
    matrix[0, 1] = 0.125j if np.iscomplexobj(matrix) else 0.125
    matrix[1, 0] = matrix[0, 1].conj()
    vector = np.linspace(1, 2, len(matrix), dtype=np.empty((), dtype=dtype).real.dtype)
    rhs, a = cpu.array(vector, dtype), stx.dense(cpu.array(matrix, dtype), stx.positive_definite)
    options = {"key": cpu.key(9)} if preconditioner is stx.methods.Nystrom else {}
    method = stx.methods.CG(
        rtol=32 * np.finfo(dtype).eps,
        max_iterations=24,
        preconditioner=preconditioner(2, **options),
    )
    query = stx.solve(a, rhs, method=method)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    answer = plan.results(query)
    assert answer.ok
    assert_within_roundoff(cpu.host(answer.value), np.linalg.solve(matrix, vector), dtype)
    _check_solve(query, answer, matrix, vector, dtype, host=cpu.host)
    np.testing.assert_array_equal(cpu.host(answer.value), cpu.host(plan(query)))


@pytest.mark.parametrize("dtype", DTYPES)
def test_numpy_keyed_krylov_quadrature_and_lsmr(numpy_cpu, dtype):
    matrix = np.array([[3, 0], [0, 5], [0, 0]], dtype=dtype)
    b = np.array([1, -2, 3], dtype=dtype)
    answer = stx.results(stx.lstsq(stx.dense(matrix), b, method=stx.methods.LSMR()))
    assert answer.ok
    assert_within_roundoff(answer.value, np.linalg.lstsq(matrix, b, rcond=None)[0], dtype)

    d = np.arange(2, 6, dtype=np.empty((), dtype=dtype).real.dtype)
    a = stx.diag(d.astype(dtype), stx.positive_definite)
    key = numpy_cpu.key(11)
    for solve in (None, stx.methods.CG(preconditioner=None)):
        answer = stx.results(
            stx.logdet(a, method=stx.methods.SLQ(3, num_steps=len(d), inner_method=solve), key=key)
        )
        assert answer.ok
        assert_within_roundoff(answer.value, np.log(d).sum(), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_numpy_random_keys_are_pure(numpy_cpu, dtype):
    key = numpy_cpu.key(42)
    left, right = kernels.split_key(key, count=2)
    for operation in (kernels.normal, kernels.rademacher):
        draw = operation(left, shape=(64,), dtype=dtype)
        assert draw.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(draw, operation(left, shape=(64,), dtype=dtype))
        assert not np.array_equal(draw, operation(right, shape=(64,), dtype=dtype))


def test_numpy_reduced_precision(numpy_cpu):
    d = numpy_cpu.array([3, 5], "float16")
    rhs = numpy_cpu.array([1, -2], "float16")
    result = stx.results(stx.solve(stx.diag(d), rhs))
    assert result.ok and result.value.dtype == np.float16
    assert_within_roundoff(
        result.value, rhs.astype(float) / d.astype(float), "float16", eps_multiple=1
    )
    a = numpy_cpu.array([[4, 1], [1, 3]], "float16")
    with pytest.raises(stx.PlanningError, match="float32 or higher"):
        stx.compute(stx.solve(stx.dense(a), rhs))
    bfloat16 = pytest.importorskip("ml_dtypes").bfloat16
    with pytest.raises(TypeError, match="bfloat16 arithmetic.*Cast to float32"):
        stx.diag(d.astype(bfloat16))


@pytest.mark.torch
@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_and_torch_transform_matrix(dtype, request):
    jax_cpu = request.getfixturevalue("jax_cpu")
    torch_cpu = request.getfixturevalue("torch_cpu")
    d, b = [2, 3], [4, -3]
    jd, jb = jax_cpu.array(d, dtype), jax_cpu.array(b, dtype)

    def solve(d, b):
        return stx.compute(stx.solve(stx.diag(d), b))

    jitted = jax.jit(solve)
    assert_within_roundoff(jitted(jd, jb), np.divide(b, d), dtype)
    assert_within_roundoff(
        jax.vmap(jitted)(jnp.stack((jd, jd)), jnp.stack((jb, -jb))), [[2, -1], [-2, 1]], dtype
    )
    assert_within_roundoff(jax.jvp(jitted, (jd, jb), (jd, jb))[1], [0, 0], dtype)
    assert_within_roundoff(
        jax.grad(lambda b: jitted(jd, b).real.sum())(jb), np.reciprocal(np.array(d, float)), dtype
    )

    torch = torch_cpu.torch
    td, tb = torch_cpu.array(d, dtype), torch_cpu.array(b, dtype)
    query = stx.solve(stx.diag(td), tb)
    plan = stx.plan(query)
    _, inputs = separate_inputs(query)
    torch._dynamo.reset()
    compiled = torch.compile(plan._call, backend="eager", fullgraph=True)
    ((value, status, _),), _ = compiled(*inputs)
    assert status == stx.Status.OK
    assert_within_roundoff(torch_cpu.host(value), np.divide(b, d), dtype)
    assert_within_roundoff(
        torch_cpu.host(torch.func.jvp(solve, (td, tb), (td, tb))[1]), [0, 0], dtype
    )
    (bar,) = torch.autograd.grad(solve(td, tb.requires_grad_()).real.sum(), (tb,))
    assert_within_roundoff(torch_cpu.host(bar), np.reciprocal(np.array(d, float)), dtype)
    batched = torch.func.vmap(solve)(torch.stack((td, td)), torch.stack((tb, -tb)))
    torch.testing.assert_close(batched, torch.stack((tb / td, -tb / td)))


@pytest.mark.parametrize(*representative_cases(("build", _STRUCTURED), ("dtype", DTYPES)))
def test_structured_operators_across_backends_and_dtypes_smoke(cpu, dtype, build):
    test_structured_operators_across_backends_and_dtypes(cpu, dtype, build)


@pytest.mark.parametrize(
    *representative_cases(("method", ("exact", "lanczos", "lobpcg")), ("dtype", DTYPES))
)
def test_eigenpair_residuals_smoke(cpu, dtype, method):
    test_eigenpair_residuals(cpu, dtype, method)


@pytest.mark.parametrize(
    *representative_cases(
        ("preconditioner", (stx.methods.Nystrom, stx.methods.PivotedCholesky)),
        ("dtype", DTYPES),
    )
)
def test_keyed_preconditioners_smoke(cpu, dtype, preconditioner):
    test_keyed_preconditioners(cpu, dtype, preconditioner)
