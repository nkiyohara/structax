from contextlib import nullcontext
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.fft
import scipy.linalg as la

import structax as stx
from structax import Status, ir
from structax import kernels as k
from structax.backends import backend_of, canonical_dtype
from structax.checks import backward_error, resolved, tolerance, within_tolerance
from structax.errors import Unsupported
from structax.ir.trace import variation


def test_canonical_polynomial_and_work():
    m, n = k.Poly.symbol("m", 3), k.Poly.symbol("n", 5)
    expr = (5 * m**3 + 10 * n**3) + 5 * m * m * m + n * m
    assert str(expr) == "10 m^3 + 10 n^3 + m n"
    assert expr.value == 10 * 3**3 + 10 * 5**3 + 3 * 5
    assert str((m * n + n * m) / 3) == "2/3 m n"
    assert str(k.Poly.symbol("log₂ n", 3) * n) == "log₂ n n"
    assert str((2 * m * n) / n) == "2 m"
    substituted = (m**2 + n * m).substitute({"m": "p", "n": m + 2})
    assert str(substituted) == "m p + p^2 + 2 p" and substituted.value == 24
    assert str((m * n + n**2).substitute({"m": 5, "n": "m"})) == "m^2 + 5 m"
    assert str(m - m) == "0"
    assert int(n) == 5 and m < n
    assert k.Poly.constant(Fraction(1, 3)).terms == (((), Fraction(1, 3)),)
    work = k.Work(m**3 / 3, m * m) + k.Work(2 * m**3 / 3, 0)
    assert str(work.flops) == "m^3"
    report = k.Cost(work, {"solve": k.Work(m * m, m)}, k.Work(), {"m": 3})
    assert "solve | m^2 | m" in " ".join(str(report).split()) and "m = 3" in str(report)


def test_constant_polynomial_arithmetic_preserves_measured_sizes():
    n = k.Poly.symbol("n", 2)
    zero = k.Poly.symbol("m", 5) - k.Poly.symbol("m", 2)
    one = zero + 1
    polynomial = n**2 + n / 2
    for result in (polynomial + zero, zero + polynomial):
        assert result.terms == polynomial.terms and result.value == 8
    for result in (polynomial * zero, zero * polynomial):
        assert result.terms == () and result.value == 15
    for result in (polynomial * one, one * polynomial):
        assert result.terms == polynomial.terms and result.value == 20
    scaled = (one / 3) * polynomial
    assert str(scaled) == "1/3 n^2 + 1/6 n" and scaled.value == pytest.approx(20 / 3)


def test_unnamed_cost_rounds_only_constant_totals_without_losing_exact_work():
    work = k.Work(k.Poly.constant(32) / 3, k.Poly.constant(13) / 3)
    iteration = k.Work(k.Poly.symbol("iters", 5) / 3, 0)
    cost = k.Cost(work, {"iteration": iteration}, k.Work(), {})
    assert "factor | 11 | 4" in " ".join(str(cost).split())
    assert "iteration | 1/3 iters | 0" in " ".join(str(cost).split())
    assert "checks | 0 | 0" in " ".join(str(cost).split())
    assert "factor | 32/3 | 13/3" in " ".join(str(k.Cost(work, {}, k.Work(), {"n": 4})).split())
    assert str(cost.factor.flops) == "32/3"


def test_logarithmic_work_renames_sizes_inside_the_atom():
    m, n = k.Poly.symbol("$0", 5), k.Poly.symbol("$1", 5)
    work = m * k.Poly.log2(m) + n * k.Poly.log2(n)
    named = work.substitute({"$0": "m", "$1": "n"})
    assert str(named) == "m log₂(m) + n log₂(n)"
    assert named.value == pytest.approx(10 * np.log2(5))
    assert str(k.Poly.log2(m + 1).substitute({"$0": "m"})) == "log₂(m + 1)"
    assert str(k.Poly.log2(8)) == "3"
    a = ir.Value((m, n), np.dtype("float32"))
    _, dst = k.describe("dst", a, axis=1)
    assert dst.flops.value == pytest.approx(5 * 12 * np.log2(12))
    assert "log₂(2 n + 2)" in str(dst.flops.substitute({"$0": "m", "$1": "n"}))
    assert dst.stored_entries.value == 5 * (12 + 5)
    cost = k.Cost(k.Work(work.substitute({"$0": 5, "$1": 5})), {}, k.Work(), {})
    assert "factor | 23 | 0" in " ".join(str(cost).split())


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("complex_input", [False, True])
def test_unitary_fft_and_dst_match_scipy(backend, axis, complex_input):
    rng = np.random.default_rng(68)
    a = rng.normal(size=(5, 6))
    if complex_input:
        a = a + 1j * rng.normal(size=a.shape)

    def transform(x):
        return k.fft(x, axis=axis), k.dst(x, axis=axis)

    spectrum, sine = (jax.jit(transform) if backend == "jax" else transform)(_array_on(backend, a))
    np.testing.assert_allclose(
        _reference_array(spectrum), np.fft.fft(a, axis=axis, norm="ortho"), atol=1e-12
    )
    np.testing.assert_allclose(
        _reference_array(k.fft(spectrum, axis=axis, inverse=True)), a, atol=1e-12
    )
    np.testing.assert_allclose(
        _reference_array(sine), scipy.fft.dst(a, type=1, axis=axis, norm="ortho"), atol=1e-12
    )
    assert _reference_array(sine).dtype == a.dtype


def _array_on(backend, value):
    if backend == "jax":
        return jnp.asarray(value)
    return pytest.importorskip("torch").as_tensor(value)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize(
    "dtype,shape", [(np.int16, (5,)), (np.float32, (5, 2)), (np.complex128, (5, 3))]
)
def test_scatter_add_accumulates_repeated_rows(backend, dtype, shape):
    indices = np.array([3, 0, 3, 1, 3], dtype=np.uint16)
    data = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        data += 1j * data[::-1].copy()
    expected = np.zeros((6, *shape[1:]), dtype=dtype)
    np.add.at(expected, indices, data)

    x, i = _array_on(backend, data), _array_on(backend, indices)
    operation = (
        jax.jit(k.scatter_add, static_argnames=("n",)) if backend == "jax" else k.scatter_add
    )
    actual = operation(x, i, n=6)
    assert canonical_dtype(actual) == dtype
    np.testing.assert_array_equal(_reference_array(actual), expected)
    spec, work = k.describe("scatter_add", x, i, n=6)
    assert spec == ((expected.shape, dtype),)
    assert work.flops == data.size and work.stored_entries == expected.size


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_scatter_add_rejects_malformed_rows_and_indices(backend):
    x = _array_on(backend, np.array([2.0]))
    for indices, exception in [([0, 1], ValueError), ([1.5], TypeError), ([True], TypeError)]:
        i = _array_on(backend, np.asarray(indices))
        with pytest.raises(exception, match="scatter_add"):
            k.scatter_add(x, i, n=2)
        with pytest.raises(exception, match="scatter_add"):
            k.describe("scatter_add", x, i, n=2)
    i = _array_on(backend, np.array([0]))
    for n, exception in [(-1, ValueError), (True, TypeError), (2.5, TypeError), (i[0], TypeError)]:
        with pytest.raises(exception, match="scatter_add"):
            k.scatter_add(x, i, n=n)
    with pytest.raises(ValueError, match="leading axis"):
        k.scatter_add(x[0], i, n=2)


@pytest.mark.torch
@pytest.mark.parametrize("name", ["ones", "zeros"])
def test_filled_arrays_follow_the_source_device_and_requested_dtype(name):
    torch = pytest.importorskip("torch")
    create = getattr(k, name)
    source = torch.empty((4,), dtype=torch.int16, device="cpu")
    with torch.device("meta"):
        array = create((3, 2), dtype=np.complex64, like=source)
    assert array.device == source.device and array.dtype == torch.complex64
    torch.testing.assert_close(array, torch.full((3, 2), int(name == "ones"), dtype=array.dtype))
    make = jax.jit(lambda a: create((3, 2), dtype=np.complex64, like=a))
    np.testing.assert_array_equal(make(jnp.zeros(4, dtype=jnp.int16)), array.numpy())
    _, work = k.describe(name, source, shape=(3, 2), dtype=np.complex64)
    assert work.flops == 0 and work.stored_entries == 6


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("source", [np.int16, np.int64, np.bool_])
def test_integral_factorizations_and_transforms_match_their_schemas(backend, source):
    def array(value):
        return _array_on(backend, np.asarray(value, dtype=source))

    matrix, vector = array([[4, 0], [0, 4]]), array([1, 1])
    bands = array([[4, 4]])
    pivots = _array_on(backend, np.array([0, 1], dtype=np.int32))
    expected = np.dtype(np.float64) if source == np.int64 else backend_of(matrix).default_dtype
    routines = (
        (k.cholesky, (matrix,), {}),
        (k.lu, (matrix,), {}),
        (k.qr, (matrix,), {}),
        (k.svd, (matrix,), {}),
        (k.eigh, (matrix,), {}),
        (k.solve_triangular, (matrix, vector), {"lower": True}),
        (k.banded_cholesky, (bands,), {"width": 0}),
        (k.banded_lu, (bands,), {"lower": 0, "upper": 0}),
        (k.banded_lu_solve, (bands, pivots, vector), {"lower": 0, "upper": 0}),
        (k.banded_substitution, (bands, vector), {"width": 0}),
        (k.banded_inverse_diagonal, (bands,), {"width": 0}),
        (k.levinson, (array([4, 0]),), {}),
        (k.fft, (vector,), {}),
        (k.dst, (vector,), {}),
        (k.sqrt, (vector,), {}),
        (k.log, (vector,), {}),
        (k.abs, (vector,), {}),
        (k.div, (vector, vector), {}),
    )
    for fn, args, options in routines:
        results = fn(*args, **options)
        parts = results if isinstance(results, tuple) else (results,)
        specs, _ = k.describe(fn.__name__, *args, **options)
        for i, (part, (_, dtype)) in enumerate(zip(parts, specs, strict=True)):
            wanted = expected
            if fn in (k.lu, k.banded_lu) and i == 1:
                wanted = np.int32
            elif fn is k.fft:
                wanted = np.promote_types(expected, np.complex64)
            assert canonical_dtype(part) == dtype == wanted, fn.__name__
            assert np.isfinite(_reference_array(part)).all(), fn.__name__
    np.testing.assert_allclose(
        _reference_array(k.cholesky(matrix)), np.linalg.cholesky(np.asarray(matrix, dtype=expected))
    )
    assert float(backward_error(vector, vector, vector, None)) == 0


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_integral_arrays_do_not_widen_floating_arithmetic(backend, dtype):
    matrix = _array_on(backend, np.diag(np.array([2, 4], dtype=np.int64)))
    vector = _array_on(backend, np.ones(2, dtype=dtype))
    for fn, options, target in (
        (k.matmul, {}, [2, 4]),
        (k.solve_triangular, {"lower": True}, [0.5, 0.25]),
    ):
        value = fn(matrix, vector, **options)
        ((_, declared),), _ = k.describe(fn.__name__, matrix, vector, **options)
        assert canonical_dtype(value) == declared == dtype
        np.testing.assert_allclose(_reference_array(value), target)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("exponent", [-1, 0.5, 0, 2.0])
def test_integral_power_uses_working_precision_before_exponentiation(backend, exponent):
    x = _array_on(backend, np.array([100], dtype=np.int8))
    value = k.power(x, exponent=exponent)
    ((_, declared),), _ = k.describe("power", x, exponent=exponent)
    dtype = backend_of(x).default_dtype
    assert canonical_dtype(value) == declared == dtype
    np.testing.assert_allclose(_reference_array(value), [100**exponent])


def _reference_array(value):
    return value.detach().resolve_conj().cpu().numpy() if hasattr(value, "detach") else value


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("n", [1, 7])
def test_levinson_inverse_column_and_innovation_variances(backend, n):
    column = (0.43 + 0.18j) ** np.arange(n)
    column[0] += 0.4
    toeplitz = la.toeplitz(column)
    compute = jax.jit(k.levinson) if backend == "jax" else k.levinson
    for scale in (1e-180, 1.0, 1e180):
        last, variances = compute(_array_on(backend, scale * column))
        expected = np.linalg.inv(toeplitz)[:, -1]
        np.testing.assert_allclose(_reference_array(last), expected / expected[-1], atol=1e-13)
        pivots = np.diag(np.linalg.cholesky(toeplitz)).real ** 2
        np.testing.assert_allclose(_reference_array(variances) / scale, pivots, atol=1e-13)
    _, variances = compute(_array_on(backend, np.array([1.0, 2.0])))
    assert _reference_array(variances)[1] < 0


@pytest.mark.parametrize("complex_input", [False, True])
def test_dense_hermitian_kernels_read_lower_triangle(complex_input):
    rng = np.random.default_rng(351)
    a = rng.normal(size=(5, 5))
    if complex_input:
        a = a + 1j * rng.normal(size=a.shape)
    h = a @ a.conj().T + np.eye(5)
    stored = h.copy()
    stored[np.triu_indices(5, 1)] = np.nan
    chol = k.cholesky(stored)
    np.testing.assert_allclose(chol @ chol.conj().T, h, atol=1e-12)
    ev, q = k.eigh(stored)
    np.testing.assert_allclose(k.matmul(h, q), q * ev, atol=1e-12)
    assert np.isnan(k.cholesky(np.diag([1.0, -1.0]))).any()


@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_triangular_orientations(lower, orientation):
    a = np.array([[3 + 1j, 0.1 - 1j, 0.4j], [-2j, 4 - 1j, 0.75], [0.2j, 0.8 + 1j, 2j]])
    b = np.array([[1 + 1j, 2j], [3, 4], [1j, 5]])
    for unit in (False, True):
        matrix = (np.tril if lower else np.triu)(a)
        if unit:
            np.fill_diagonal(matrix, 1)
        expected = {
            "plain": matrix,
            "transpose": matrix.T,
            "conjugate": matrix.conj(),
            "adjoint": matrix.conj().T,
        }[orientation]
        for rhs in (b, b[:, 0]):
            out = k.solve_triangular(a, rhs, lower=lower, unit=unit, orientation=orientation)
            np.testing.assert_allclose(out, np.linalg.solve(expected, rhs), atol=1e-12)


def test_lu_stepwise_pivots_and_cycle_sign():
    a = np.array([[0.1, 1.0, 3.0], [4.0, 6.0, 1.0], [0.0, 1.0, 3.0]])
    packed, steps = k.lu(a)
    _, reference = la.lu_factor(a)
    np.testing.assert_array_equal(steps, reference)
    p = k.pivots_to_permutation(steps)
    lower = k.tril(packed, k=-1) + np.eye(3)
    np.testing.assert_allclose(lower @ k.triu(packed), k.gather(a, p))
    np.testing.assert_array_equal(k.gather(p, k.inverse_permutation(p)), np.arange(3))
    for indices in ((0, 1, 2), (2, 1, 0), (2, 0, 1)):
        p = jnp.asarray(indices)
        assert k.permutation_sign(p) == round(np.linalg.det(np.eye(3)[p]))


def test_builder_shares_factor_and_runs_on_actual_arrays():
    n = k.Poly.symbol("n", 3)
    a = ir.Value((n, n), np.dtype("float64"))
    b = ir.Value((n,), np.dtype("float64"))
    with ir.Builder((a, b)) as builder:
        root = k.cholesky(a)
        assert k.cholesky(a) is root
        lower = k.solve_triangular(root, b, lower=True)
        x = k.solve_triangular(root, lower, lower=True, orientation="adjoint")
        determinant = 2 * k.sum(k.log(k.diagonal(root)))
        program = builder.finish((x, determinant))
    assert [op.op for op in program.body].count("cholesky") == 1
    first = program.body[0]
    assert str(first.work.flops) == "1/3 n^3"
    assert str(first.work.stored_entries) == "n^2"
    h = np.array([[3.0, 0.4, 0], [0.4, 2.0, 0.2], [0, 0.2, 4.0]])
    rhs = np.array([1.0, 2.0, 3.0])
    answer, logdet = ir.run(program, (h, rhs), backend_of(h))
    np.testing.assert_allclose(answer.value, np.linalg.solve(h, rhs))
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(h)[1])


@pytest.mark.parametrize("dtype", [np.int32, np.float64])
def test_zero_input_constants_and_static_operations(dtype):
    n = k.Poly.symbol("n", 4)
    a = ir.Value((n, n), np.dtype(dtype))
    with ir.Builder((a,)) as builder:
        unit = k.eye(n=n, dtype=a.dtype)
        rhs = k.ones((n,), dtype=a.dtype)
        zero = k.zeros((n,), dtype=a.dtype)
        y = k.where(k.gt(rhs, zero), k.matmul(unit, rhs), zero)
        out = y + k.transpose(a)[1, ::-1]
        result = builder.finish(out)
    assert [op.op for op in builder.body][:3] == ["eye", "ones", "zeros"]
    # Integer identity products fold. Floating-point matmul retains IEEE arithmetic.
    assert any(op.op == "eye" for op in result.body) == (dtype == np.float64)
    h = np.arange(16, dtype=dtype).reshape(4, 4)
    (actual,) = ir.run(result, (h,), backend_of(h))
    np.testing.assert_array_equal(actual.value, 1 + h.T[1, ::-1])
    np.testing.assert_array_equal(k.zeros((2,), dtype=np.float64), [0, 0])
    with pytest.raises(Unsupported, match="Builder"):
        k.abs(a)


def test_composite_instruction_executes_on_the_program_backend():
    from structax.backends.numpy import NumPy
    from structax.kernels.factor_updates import cholesky_update

    lower = np.eye(2)
    update = np.ones((2, 1))
    weights = np.array([0.5])
    arrays = (lower, update, weights)
    inputs = tuple(ir.Value(a.shape, a.dtype) for a in arrays)
    with ir.Builder(inputs) as builder:
        factor, status = cholesky_update(*inputs)
        program = builder.finish((factor, status))

    instruction = next(ins for ins in program.body if ins.op == "cholesky_update")
    assert instruction.work == k.describe("cholesky_update", *inputs)[1]
    with stx.use_backend("jax"):
        factor, status = ir.run(program, arrays, NumPy())
    assert isinstance(factor.value, np.ndarray)
    assert factor.value.dtype == lower.dtype and status.value == 0
    np.testing.assert_allclose(factor.value, np.linalg.cholesky(lower + 0.5 * update @ update.T))


def test_schema_preserves_dimensions_and_promotes_types():
    m, n = k.Poly.symbol("m", 6), k.Poly.symbol("n", 4)
    a = ir.Value((m, n), np.dtype("complex128"))
    b = ir.Value((1, n), np.dtype("float64"))
    result, work = k.describe("add", a, b)
    assert str(work.flops) == "m n"
    ((shape, dtype),) = result
    assert tuple(map(str, shape)) == ("m", "n") and dtype == a.dtype
    for name, actual_dtype in (("abs", "float64"), ("isfinite", "bool"), ("conj", "complex128")):
        assert k.describe(name, a)[0][0][1] == np.dtype(actual_dtype)
    assert k.describe("sum", a, axis=1)[0] == (((m,), a.dtype),)
    assert k.resolve_dtype(None, (), np.float32) == np.float32
    assert (
        k.resolve_dtype(None, (np.float32, np.dtype("float32"), lambda x: x), np.float64)
        == np.float32
    )
    assert k.resolve_dtype("real", (a,), np.float32) == np.float64
    assert k.resolve_dtype(np.dtype("complex128"), (), np.float32) == np.complex128
    with pytest.raises(ValueError, match="broadcast"):
        k.describe("mul", a, ir.Value((3,), a.dtype))
    with pytest.raises(Unsupported):
        k.describe("unknown", a)


def test_kernel_kinds_identify_factorizations_and_iterations():
    from structax.api import default_rules
    from structax.families.semiseparable.mimo import semisep_banded_qr

    marked = {
        name: spec.declaration.kind
        for name, spec in default_rules.kernels.specs.items()
        if spec.declaration.kind is not None
    }
    assert marked == {
        "cholesky": "factorization",
        "lu": "factorization",
        "qr": "factorization",
        "leave_one_out": "factorization",
        "svd": "factorization",
        "eigh": "factorization",
        "schur": "factorization",
        "hessenberg": "factorization",
        "gauss_quadrature": "factorization",
        "banded_cholesky": "factorization",
        "banded_lu": "factorization",
        "block_circulant_cholesky": "factorization",
        "block_cyclic_solve": "factorization",
        "block_cyclic_slogdet": "factorization",
        "block_cyclic_selected": "factorization",
        "levinson": "factorization",
        "pivoted_cholesky": "factorization",
        "_semiseparable_factor_scan": "factorization",
        semisep_banded_qr.__name__: "factorization",
        "_generalized_schur": "factorization",
        "_gko_elimination": "factorization",
        "_sparse_eliminate": "factorization",
        "_sparse_qr_factor": "factorization",
        "_sparse_update": "factorization",
        "cholesky_update": "factorization",
        "cholesky_append": "factorization",
        "cholesky_delete": "factorization",
        "hermitian_banded_eigh": "factorization",
        "qr_update": "factorization",
        "qz": "factorization",
        "pencil_vectors": "factorization",
        "secular_eigh": "factorization",
        "conjugate_gradient": "iteration",
        "batched_conjugate_gradient": "iteration",
        "cg_lanczos": "iteration",
        "gmres": "iteration",
        "iterative_solve": "iteration",
        "minres": "iteration",
        "lsmr": "iteration",
        "warm_lsmr": "iteration",
        "lanczos": "iteration",
        "lanczos_tridiagonal": "iteration",
        "log_quadrature_factors": "iteration",
        "lobpcg": "iteration",
        "generalized_lobpcg": "iteration",
        "arnoldi_projection": "iteration",
        "restarted_arnoldi": "iteration",
        "shifted_gmres": "iteration",
        "shifted_lanczos": "iteration",
        "taylor_exp_action": "iteration",
        "_adi_scan": "iteration",
    }
    with pytest.raises(Unsupported, match="No kernel"):
        k.kernel_kind("undeclared")


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("dtype", [np.int32, np.complex64])
def test_broadcast_to_preserves_entries_and_dtype_and_costs_the_output(backend, dtype):
    source = np.arange(4, dtype=dtype).reshape(4, 1)
    value = _array_on(backend, source)
    m = k.Poly.symbol("m", 3)
    shape = (m, 4, 2)
    types, work = k.describe("broadcast_to", value, shape=shape)
    assert types == ((shape, np.dtype(dtype)),)
    assert work.flops == 0 and str(work.stored_entries) == "8 m"

    def expand(x):
        return k.broadcast_to(x, shape=shape)

    result = jax.jit(expand)(value) if backend == "jax" else expand(value)
    assert result.dtype == value.dtype
    np.testing.assert_array_equal(_reference_array(result), np.broadcast_to(source, (3, 4, 2)))
    if backend == "torch":
        assert result.data_ptr() == value.data_ptr()
    assert k.broadcast_to(value, shape=(0, 4, 1)).shape == (0, 4, 1)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_broadcast_to_rejects_incompatible_shapes_at_declaration_and_execution(backend):
    value = _array_on(backend, np.ones((2, 1)))
    for shape in ((2,), (3, 3), (2, -1)):
        with pytest.raises(ValueError, match="broadcast"):
            k.describe("broadcast_to", value, shape=shape)
        with pytest.raises(ValueError, match="broadcast"):
            k.broadcast_to(value, shape=shape)


@pytest.mark.usefixtures("jax_x64_disabled")
def test_broadcast_to_uses_the_physical_dtype_of_numpy_operands_on_jax():
    for value in (np.int64(7), 7):
        types, _ = k.describe("broadcast_to", value, shape=3)
        result = k.broadcast_to(value, shape=3)
        assert types == (((3,), result.dtype),) and result.dtype == np.int32
        np.testing.assert_array_equal(result, [7, 7, 7])


@pytest.mark.parametrize("x64", [False, True])
def test_real_and_complex_precision_tokens_and_explicit_casts(x64):
    with jax.enable_x64(x64):
        real = np.dtype("float64" if x64 else "float32")
        complex_dtype = np.dtype("complex128" if x64 else "complex64")
        assert backend_of().default_dtype == real
        for token, dtype in (("real", real), ("complex", complex_dtype)):
            assert k.describe("constant", value=1, dtype=token)[0] == (((), dtype),)
            assert k.ones((2,), dtype=token).dtype == dtype
            i = jnp.int32(1)
            assert k.describe("one_hot", i, n=3, dtype=token)[0] == (((3,), dtype),)
            assert k.one_hot(i, n=3, dtype=token).dtype == dtype

        x = ir.Value((3,), np.dtype("float32"))
        assert k.describe("astype", x, dtype="complex")[0] == (((3,), np.dtype("complex64")),)
        with ir.Builder((x,)) as builder:
            converted = k.astype(x, dtype=np.complex64)
            assert k.astype(x, dtype="complex") is converted
            program = builder.finish(converted)
        data = np.array([1, -0.25, 2], dtype=np.float32)
        (result,) = ir.run(program, (data,), backend_of(data))
        assert result.value.dtype == converted.dtype == np.complex64
        np.testing.assert_array_equal(result.value, data)


def test_backward_error_and_resolution_are_scale_invariant_and_trace():
    ax = np.array([[1.0, 0.0, 1.0], [2.0, 0.0, 3.0]])
    b = ax.copy()
    b[0, 0] += 0.5
    want = np.array([0.5 / (np.linalg.norm(ax[:, 0]) + np.linalg.norm(b[:, 0])), 0, 0])
    for scale in (1.0, 1e-250, 1e250):
        np.testing.assert_allclose(backward_error(scale * ax, b, scale * b, None), want, atol=1e-15)
        for x_scale in (1.0, scale):
            # Keep norm * ||x|| and the rhs on the same scale.
            eta = backward_error(scale * ax, x_scale * b, scale * b, 2 * scale / x_scale)
            expected = [0.5 / (3 * np.linalg.norm(b[:, 0])), 0, 0]
            np.testing.assert_allclose(eta, expected, atol=1e-15)
        assert not resolved(jnp.array([scale, scale * 1e-16]), scale)
        assert resolved(jnp.array([scale, scale * 0.5]), scale)
    assert tolerance(4, np.complex128) == 32 * np.finfo(float).eps
    x, r = (ir.Value((2, 3), np.dtype("float64")) for _ in range(2))
    with ir.Builder((x, r)) as builder:
        err = backward_error(x, r, r, None)
        prog = builder.finish(err)
    (actual,) = ir.run(prog, (ax, b), backend_of(b))
    np.testing.assert_allclose(actual.value, want, atol=1e-15)


def test_stored_ill_conditioned_solve_passes_the_normwise_backward_error():
    q = np.array([[0.6, -0.8], [0.8, 0.6]])
    matrix = jnp.asarray((q * [1.0, 1e-8]) @ q.T)
    operator = stx.dense(matrix, stx.positive_definite)
    rhs = jnp.asarray(1e-8 * q[:, 1])
    answer = stx.results(stx.solve(operator, rhs))
    assert answer.status == Status.OK
    np.testing.assert_allclose(answer.value, q[:, 1], rtol=3e-8)
    cutoff = tolerance(2, np.float64)
    ax = matrix @ answer.value
    assert answer.diagnostics.backward_error < cutoff < backward_error(ax, answer.value, rhs, None)
    eta = backward_error(ax, answer.value, rhs, operator.norm_bound())
    np.testing.assert_allclose(answer.diagnostics.backward_error, eta, atol=2 * np.finfo(float).eps)


def test_original_residual_checks_relative_and_absolute_tolerances_per_column():
    b = np.array([[4.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 2.0]])
    ax = np.array([[3.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 2.5]])
    for scale in (1e-250, 1.0, 1e250):
        # Column 0 is exactly at the relative tolerance and column 1 is identically zero.
        relative = within_tolerance(scale * ax, scale * b, 0.25, 0)
        absolute = within_tolerance(scale * ax, scale * b, 0, scale * 0.6)
        np.testing.assert_array_equal(relative, [True, True, False, True])
        np.testing.assert_array_equal(absolute, [False, True, False, True])
    x, rhs = (ir.Value(b.shape, b.dtype) for _ in range(2))
    with ir.Builder((x, rhs)) as builder:
        eta = backward_error(x, rhs, rhs, None)
        within = within_tolerance(x, rhs, 0.25, 0)
        program = builder.finish((eta, within))
    assert sum(ins.op == "sub" and ins.outputs[0].shape == b.shape for ins in program.body) == 1
    _, checked = ir.run(program, (ax, b), backend_of(b))
    np.testing.assert_array_equal(checked.value, [True, True, False, True])


def test_residual_keeps_a_one_ulp_difference_and_handles_opposite_extremes():
    value, large = 0.9347604153666426, np.finfo(float).max
    b = np.array([[3, 1, large], [np.nextafter(value, np.inf), 0, large]])
    ax = np.array([[3, 1, large], [value, 1e-200, -large]])

    @jax.jit
    def check(ax, b):
        return backward_error(ax, b, b, None), within_tolerance(ax, b, 0, 0)

    eta, holds = check(ax, b)
    np.testing.assert_array_equal(holds, [False, False, False])
    expected = [np.spacing(value) / (2 * np.hypot(3, value)), 5e-201, 1 / np.sqrt(2)]
    np.testing.assert_allclose(eta, expected, rtol=1e-15, atol=0)


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
def test_binary_scaling_records_an_integer_exponent_and_broadcasts(backend):
    x = ir.Value((2, 3), np.dtype("float64"))
    with ir.Builder((x,)) as builder:
        mantissa, exponent = k.frexp(x)
        assert exponent.dtype == np.int32
        values = k.ldexp(mantissa, exponent), k.ldexp(x, 2)
        program = builder.finish(values)
    data = np.array([[0, -0.75, 1], [0.5, 4, -8]])
    array = data if backend == "numpy" else _array_on(backend, data)
    with stx.use_backend(backend):
        same, scaled = ir.run(program, (array,), backend_of(array))
        columns = np.array([0, 2, -1], dtype=np.int32)
        powers = columns if backend == "numpy" else _array_on(backend, columns)
        result = k.ldexp(array, powers)
    np.testing.assert_array_equal(_reference_array(same.value), data)
    np.testing.assert_array_equal(_reference_array(scaled.value), 4 * data)
    np.testing.assert_array_equal(_reference_array(result), np.ldexp(data, columns))


@pytest.mark.parametrize(
    "backend", ["jax", "numpy", pytest.param("torch", marks=pytest.mark.torch)]
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_binary_scaling_beyond_the_largest_exponent(backend, dtype):
    # These powers of two leave the range of the dtype, but the results do not.
    largest = np.finfo(dtype).maxexp
    start = np.array([0, 3 - largest, 3 - largest, largest - 1, largest - 1], dtype=np.int32)
    end = np.array([0, largest // 3, largest - 1, -largest // 3, 3 - largest], dtype=np.int32)
    powers = end - start
    ones = np.ldexp(np.ones(5, np.finfo(dtype).dtype), start)
    data = (ones * (1 - 0.5j) if np.issubdtype(dtype, np.complexfloating) else ones).astype(dtype)
    arrays = [x if backend == "numpy" else _array_on(backend, x) for x in (data, powers)]
    with stx.use_backend(backend):
        result = _reference_array(k.ldexp(*arrays))
    for part in (np.real, np.imag):
        np.testing.assert_array_equal(part(result), np.ldexp(part(data), powers))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_binary_scaling_differentiates_at_zero(dtype):
    # JAX 0.10 passes a zero through jnp.ldexp unscaled, also in its derivative.
    largest = np.finfo(dtype).maxexp
    powers = jnp.asarray([3, -3, 0, largest - 1, 3 - largest], dtype=jnp.int32)
    data = jnp.asarray([0, 0, 0, 0, 1], dtype=dtype)
    scale = np.ldexp(np.ones(5), np.asarray(powers))
    with jax.enable_x64(), stx.use_backend("jax"):
        directions = jnp.ones(5, dtype)
        _, change = jax.jvp(lambda x: k.ldexp(x, powers), (data,), (directions,))
        (gradient,) = jax.vjp(lambda x: k.ldexp(x, powers), data)[1](directions)
    for derivative in (change, gradient):
        np.testing.assert_array_equal(np.asarray(derivative).real, scale)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("compiled", [False, True])
def test_binary_scaling_beyond_the_range_keeps_zero_derivatives(dtype, compiled):
    # A power of two of 4096 overflows every dtype, but a zero derivative stays zero.
    data = jnp.asarray([0, 1], dtype=dtype)

    def scaled(power):
        def entries(x):
            return k.ldexp(x, jnp.asarray([power, 0], dtype=jnp.int32))

        return jax.jit(entries) if compiled else entries

    def entry(power, i):
        return lambda x: jnp.real(scaled(power)(x)[i])

    def gradient(f):
        # A complex input pairs its cotangent with the conjugate of the change.
        return jax.vjp(f, data)[1](jnp.ones((), np.finfo(dtype).dtype))[0]

    with jax.enable_x64(), stx.use_backend("jax"):
        for power in (4096, -4096):
            _, change = jax.jvp(scaled(power), (data,), (jnp.zeros_like(data),))
            np.testing.assert_array_equal(np.asarray(change), [0, 0])
            np.testing.assert_array_equal(np.asarray(gradient(entry(power, 1))), [0, 1])
        np.testing.assert_array_equal(np.asarray(gradient(entry(-4096, 0))), [0, 0])


def _exponent_cases(exponent_dtype):
    """Small, extreme and huge exponents that the integer dtype can hold."""
    info = np.iinfo(exponent_dtype)
    cases = [1, 0, -1, 4096, -4096, 2**31, 2**63, int(info.max), int(info.min)]
    return np.array(sorted({p for p in cases if info.min <= p <= info.max}), exponent_dtype)


_INTEGERS = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]


@pytest.mark.parametrize("exponent_dtype", _INTEGERS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("compiled", [False, True])
def test_binary_scaling_differentiates_with_any_integer_exponent(dtype, exponent_dtype, compiled):
    # A narrow or unsigned exponent must neither wrap nor overflow where the derivative
    # splits it into powers of two. The derivative in x of ldexp(x, n) is 2ⁿ.
    exponents = _exponent_cases(exponent_dtype)
    real = np.finfo(dtype).dtype
    with np.errstate(over="ignore", under="ignore"):
        wide = np.ldexp(1.0, np.clip(exponents.astype(np.float64), -1100, 1100).astype(int))
        expected = wide.astype(real)
    # XLA may flush a subnormal power, so those are left out.
    normal = ~((wide > 0) & (wide < np.finfo(real).tiny))
    with jax.enable_x64(), stx.use_backend("jax"):
        powers = jnp.asarray(exponents)
        data = jnp.ones(powers.shape, dtype)

        def scaled(x):
            return k.ldexp(x, powers)

        run = jax.jit(scaled) if compiled else scaled
        value, change = jax.jvp(run, (data,), (jnp.ones_like(data),))
        (gradient,) = jax.vjp(run, data)[1](jnp.ones_like(data))
    for result in (value, change, gradient):
        np.testing.assert_array_equal(np.asarray(result).real[normal], expected[normal])
        np.testing.assert_array_equal(np.asarray(result).imag, 0)


@pytest.mark.parametrize("exponent_dtype", [np.int16, np.int32, np.int64, np.uint16, np.uint32])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("compiled", [False, True])
def test_binary_scaling_beyond_the_range_with_any_integer_exponent(dtype, exponent_dtype, compiled):
    # 0 · 2⁴⁰⁹⁶ has a zero derivative, and 1 · 2⁰ a unit one.
    powers = np.array([4096, 0], exponent_dtype)

    def scaled(x):
        return k.ldexp(x, jnp.asarray(powers))

    with jax.enable_x64(), stx.use_backend("jax"):
        run = jax.jit(scaled) if compiled else scaled
        data = jnp.asarray([0, 1], dtype)
        _, change = jax.jvp(run, (data,), (jnp.asarray([0, 1], dtype),))
        (gradient,) = jax.vjp(run, data)[1](jnp.asarray([0, 1], dtype))
    for derivative in (change, gradient):
        np.testing.assert_array_equal(np.asarray(derivative), [0, 1])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_binary_scaling_of_a_transposed_constant_keeps_its_entries_in_place(dtype):
    data = np.arange(6).reshape(3, 2) + 1j * np.arange(6, 12).reshape(3, 2)
    constant, powers = jnp.asarray(data, dtype=dtype), np.array([-1, 0, 2])
    with stx.use_backend("jax"):
        # The compiler folds these operands, so the scaling runs on a constant.
        by_column = jax.jit(lambda: k.ldexp(constant.T, jnp.asarray(powers)))()
        by_one = jax.jit(lambda: k.ldexp(constant.T, 1))()
    np.testing.assert_array_equal(by_column, data.T * 2.0**powers)
    np.testing.assert_array_equal(by_one, 2 * data.T)


@pytest.mark.parametrize("part", [k.component_abs, k.real, k.imag])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_exponents_of_a_transposed_constant_stay_in_place(dtype, part):
    data = 2.0 ** np.arange(6).reshape(3, 2) + 1j * 2.0 ** np.arange(6, 12).reshape(3, 2)
    constant = jnp.asarray(data, dtype=dtype)
    with stx.use_backend("jax"):
        mantissa, exponent = jax.jit(lambda: k.frexp(part(constant.T)))()
        scaled = jax.jit(lambda: k.ldexp(part(constant.T), -1))()
        values = np.asarray(part(constant)).T
    np.testing.assert_array_equal(mantissa, np.full((2, 3), 0.5))
    np.testing.assert_array_equal(exponent, np.frexp(values)[1])
    np.testing.assert_array_equal(scaled, values / 2)


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_complex_pairs_parts_without_arithmetic(backend, dtype):
    """An infinite part stays beside a finite one. With `real + 1j * imag` it gives NaN."""
    parts = np.array([[-np.inf, 2, -0.0]], dtype), np.array([[3], [-np.inf]], dtype)
    shape = ir.Value((1, 3), np.dtype(dtype)), ir.Value((2, 1), np.dtype(dtype))
    with ir.Builder(shape) as builder:
        pairs = k.complex(*shape), k.complex(0, shape[1])
        assert pairs[0].shape == (2, 3)
        program = builder.finish(pairs)
    arrays = parts if backend == "numpy" else [_array_on(backend, part) for part in parts]
    with stx.use_backend(backend):
        paired, imaginary = ir.run(program, tuple(arrays), backend_of(arrays[0]))
        results = paired.value, k.complex(*arrays)
    for result in map(_reference_array, results):
        assert result.dtype == np.result_type(dtype, 1j)
        np.testing.assert_array_equal(result.real, np.broadcast_to(parts[0], (2, 3)))
        np.testing.assert_array_equal(result.imag, np.broadcast_to(parts[1], (2, 3)))
        assert np.signbit(result.real[:, 2]).all()
    np.testing.assert_array_equal(_reference_array(imaginary.value).imag, parts[1])
    np.testing.assert_array_equal(_reference_array(imaginary.value).real, 0)
    with pytest.raises(TypeError, match="real parts"), ir.Builder((pairs[0],)):
        k.complex(pairs[0], shape[1])


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_rejects_complex_parts(backend, dtype):
    """Eager calls reject what a plan rejects. Neither drops the imaginary part of an input."""
    parts = np.array([1 + 2j], dtype), np.array([3], np.zeros(1, dtype).real.dtype)
    if backend != "numpy":
        parts = tuple(_array_on(backend, part) for part in parts)
    with stx.use_backend(backend):
        for real, imag in (parts, parts[::-1], (1 + 2j, parts[1]), (parts[1], 1 + 2j)):
            with pytest.raises(TypeError, match="complex needs real parts"):
                k.complex(real, imag)


def test_real_factors_keep_the_parts_of_a_complex_cotangent_apart():
    """A product with a real factor can be a complex one in JAX, also in its transpose."""
    from structax.calculus.differentials import times_real

    x = jnp.asarray([1 + 2j, 3j], jnp.complex64)
    infinite = jnp.asarray([complex(-np.inf, 2), complex(1, np.inf)], jnp.complex64)
    for run in (lambda f: f, jax.jit):
        (found,) = run(lambda w: jax.vjp(lambda x: times_real(x, 4.0, 0.5), x)[1](w))(infinite)
        np.testing.assert_array_equal(found, [complex(-np.inf, 4), complex(2, np.inf)])
        np.testing.assert_array_equal(run(times_real)(infinite, 2.0), found)


@pytest.mark.torch
@pytest.mark.parametrize("in_dims", [(None, 0), (0, None), (0, 0)])
def test_torch_complex_compiles_batches_and_differentiates(in_dims):
    torch = pytest.importorskip("torch")
    values = torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.float64)
    parts = tuple(values if dim == 0 else values[0] for dim in in_dims)
    with stx.use_backend("torch"):
        mapped = torch.func.vmap(backend_of(values).kernels["complex"], in_dims=in_dims)
        expected = torch.complex(*torch.broadcast_tensors(*parts))
        assert torch.equal(mapped(*parts), expected)
        # All compiled vmaps on a worker share one Python code object and its cache limit.
        torch._dynamo.reset()
        try:
            compiled = torch.compile(mapped, backend="eager", fullgraph=True)
            assert torch.equal(compiled(*parts), expected)
        finally:
            torch._dynamo.reset()
        loss = torch.func.grad(lambda re, im: (mapped(re, im) * (2 - 3j)).real.sum(), (0, 1))
        for gradient, dim, weight in zip(loss(*parts), in_dims, (2.0, 3.0)):
            count = 1 if dim == 0 else 2
            assert torch.equal(gradient, torch.full_like(gradient, weight * count))


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_is_zero_tells_a_stored_subnormal_number_from_zero(backend, dtype):
    """XLA reads both as zero in a comparison. A negative zero is zero."""
    smallest = np.nextafter(dtype(0), dtype(1))
    data = np.array([0, -0.0, smallest, -smallest, 1, np.inf, np.nan], dtype)
    x = ir.Value(data.shape, np.dtype(dtype))
    with ir.Builder((x,)) as builder:
        result = k.is_zero(x)
        assert result.dtype == bool
        program = builder.finish(result)
    array = data if backend == "numpy" else _array_on(backend, data)
    expected = [True, True, False, False, False, False, False]
    with stx.use_backend(backend):
        (found,) = ir.run(program, (array,), backend_of(array))
        for answer in (found.value, k.is_zero(array)):
            np.testing.assert_array_equal(_reference_array(answer), expected)
    if backend == "jax":
        np.testing.assert_array_equal(jax.jit(k.is_zero)(array), expected)
        np.testing.assert_array_equal(jax.vmap(k.is_zero)(array), expected)


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_any_subnormal_finds_only_stored_subnormal_numbers(backend, dtype):
    """Neither zeros, the smallest normal number nor special values count."""
    tiny = np.finfo(dtype).tiny
    smallest, largest = np.nextafter(dtype(0), dtype(1)), np.nextafter(tiny, dtype(0))
    ordinary = np.array([0, -0.0, tiny, -tiny, 1, np.inf, -np.inf, np.nan], dtype)
    cases = [(ordinary, False), (np.zeros(0, dtype), False)]
    cases += [(np.append(ordinary, x), True) for x in (smallest, -smallest, largest, -largest)]
    for data, expected in cases:
        x = ir.Value(data.shape, np.dtype(dtype))
        with ir.Builder((x,)) as builder:
            result = k.any_subnormal(x)
            assert result.dtype == bool and result.shape == ()
            program = builder.finish(result)
        array = data if backend == "numpy" else _array_on(backend, data)
        with stx.use_backend(backend):
            (found,) = ir.run(program, (array,), backend_of(array))
            assert bool(found.value) == bool(k.any_subnormal(array)) == expected
        if backend == "jax":
            assert bool(jax.jit(k.any_subnormal)(array)) == expected
            mapped = jax.vmap(k.any_subnormal)(jnp.stack([array, jnp.zeros_like(array)]))
            np.testing.assert_array_equal(mapped, [expected, False])


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_any_subnormal_reduces_along_an_axis(backend, dtype):
    data = np.array([[0, 1, np.finfo(dtype).tiny / 2], [0, 1, np.finfo(dtype).tiny]], dtype)
    x = ir.Value(data.shape, np.dtype(dtype))
    for axis, expected in ((1, [True, False]), (0, [False, False, True]), ((0, 1), True)):
        with ir.Builder((x,)) as builder:
            result = k.any_subnormal(x, axis=axis)
            assert result.dtype == bool and result.shape == np.shape(expected)
            program = builder.finish(result)
        array = data if backend == "numpy" else _array_on(backend, data)
        with stx.use_backend(backend):
            (found,) = ir.run(program, (array,), backend_of(array))
            np.testing.assert_array_equal(_reference_array(found.value), expected)
        if backend == "jax":
            mapped = jax.vmap(lambda a, axis=axis: k.any_subnormal(a, axis=axis))(
                jnp.stack([array, array])
            )
            np.testing.assert_array_equal(mapped, [expected, expected])


@pytest.mark.parametrize("dtype", [int, complex])
@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
def test_any_subnormal_needs_real_floating_entries(backend, dtype):
    array = np.zeros(2, dtype)
    array = array if backend == "numpy" else _array_on(backend, array)
    with stx.use_backend(backend), pytest.raises(TypeError, match="real floating entries"):
        k.any_subnormal(array)


def test_is_zero_takes_integers_and_refuses_complex_entries():
    np.testing.assert_array_equal(k.is_zero(np.array([0, 2, -1])), [True, False, False])
    with pytest.raises(TypeError, match="real entries"):
        with ir.Builder((x := ir.Value((2,), np.dtype(complex)),)):
            k.is_zero(x)


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
def test_is_zero_refuses_complex_arrays(backend):
    """A call on arrays agrees with one in a program."""
    array = np.zeros(2, complex)
    array = array if backend == "numpy" else _array_on(backend, array)
    with stx.use_backend(backend), pytest.raises(TypeError, match="real entries"):
        k.is_zero(array)


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("size", [2, 4, 8])
def test_is_zero_reads_both_byte_orders(order, size):
    # The bits of 0, −0, the two smallest numbers, and one.
    sign, one = 1 << 8 * size - 1, int(np.ones((), f"f{size}").view(f"u{size}"))
    data = np.array([0, sign, 1, sign + 1, one], f"{order}u{size}").view(f"{order}f{size}")
    with stx.use_backend("numpy"):
        np.testing.assert_array_equal(k.is_zero(data), [True, True, False, False, False])


@pytest.mark.torch
def test_is_zero_reads_the_imaginary_part_of_a_conjugate():
    """PyTorch keeps the sign of that view pending."""
    torch = pytest.importorskip("torch")
    smallest = torch.ones(2, dtype=torch.int32).view(torch.float32)
    for imaginary, expected in ((torch.zeros(2), True), (smallest, False)):
        part = torch.complex(torch.ones(2), imaginary).conj().imag
        assert part.is_neg()
        np.testing.assert_array_equal(k.is_zero(part), [expected, expected])


@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_backward_error_at_the_largest_finite_column_scales(backend, dtype):
    # The columns have identical relative errors at different scales.
    scales = np.array([1, 8 * np.finfo(dtype).tiny, np.finfo(dtype).max], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        scales.imag = scales.real
    rhs = np.array([[1], [0.5]], dtype=dtype) * scales
    action = np.array([[0.5], [1]], dtype=dtype) * scales

    def check(ax, b):
        return (
            backward_error(ax, ax, b, None),
            backward_error(ax, ax, b, np.float32(1)),
            within_tolerance(ax, b, 0.5, 0),
        )

    if backend != "numpy":
        action, rhs = _array_on(backend, action), _array_on(backend, rhs)
    with stx.use_backend(backend):
        results = (jax.jit(check) if backend == "jax" else check)(action, rhs)
    measured, bounded, accepted = map(_reference_array, results)
    np.testing.assert_allclose((measured, bounded), 1 / np.sqrt(10), rtol=4 * np.finfo(dtype).eps)
    np.testing.assert_array_equal(accepted, [False, False, False])


def test_complex_rectangular_kronecker_actions_keep_named_axes():
    m, n, kdim = k.Poly.symbol("m", 3), k.Poly.symbol("n", 4), k.Poly.symbol("p", 2)
    a = ir.Value((m, kdim), np.dtype("complex128"))
    b = ir.Value((kdim, n), a.dtype)
    rhs = ir.Value((kdim * n, 2), a.dtype)
    with ir.Builder((a, b, rhs)) as builder:
        grid = k.reshape(rhs, shape=(kdim, n, 2))
        cols = k.moveaxis(grid, source=1, destination=0)
        applied_b = b @ k.reshape(cols, shape=(n, -1))
        block = k.moveaxis(k.reshape(applied_b, shape=(kdim, kdim, 2)), source=0, destination=1)
        applied_a = a @ k.reshape(block, shape=(kdim, -1))
        out = k.reshape(applied_a, shape=(m * kdim, 2))
        program = builder.finish(out)
    rng = np.random.default_rng(90)
    av, bv, r = (rng.normal(size=s) + 1j * rng.normal(size=s) for s in ((3, 2), (2, 4), (8, 2)))
    (actual,) = ir.run(program, (av, bv, r), backend_of(r))
    np.testing.assert_allclose(actual.value, np.kron(av, bv) @ r, atol=1e-12)
    assert str(out.shape[0]) == "m p"


def test_block_slices_and_dynamic_column_indices():
    x = ir.Value((6, 2), np.dtype("complex128"))
    index = ir.Value((), np.dtype("int32"))
    with ir.Builder((x, index)) as builder:
        top, middle, bottom = k.split(x, sizes=(2, 1, 3))
        assembled = k.concatenate((bottom, middle, top), axis=0)
        row = k.gather(assembled, index)
        basis = k.one_hot(index, n=6, dtype=x.dtype)
        result = builder.finish((row, basis, k.arange(n=6), k.kron(row, basis)))
    a = np.arange(12).reshape(6, 2) + 0.2j
    j = jnp.array(3, dtype=jnp.int32)
    row, e, indices, flat = ir.run(result, (a, j), backend_of(a))
    np.testing.assert_array_equal(row.value, a[2])
    np.testing.assert_array_equal(e.value, np.eye(6)[3])
    np.testing.assert_array_equal(indices.value, np.arange(6))
    np.testing.assert_array_equal(flat.value, np.kron(a[2], np.eye(6)[3]))


def test_opaque_complex_action_and_both_adjoints():
    a = np.array([[1 + 2j, -1j, 2.0], [2j, 1 + 1j, -0.5]])
    x = np.array([1j, 1 + 2j, 3.0])
    y = np.array([2 - 1j, 1j])

    def action(v, matrix):
        return jnp.einsum("ij,j->i", matrix, v)

    def adjoint(v, matrix):
        return jnp.einsum("ij,i->j", matrix.conj(), v)

    av, xv, yv = (ir.Value(t.shape, t.dtype) for t in (a, x, y))
    with ir.Builder((av, xv, yv)) as builder:
        result = k.call(action, xv, av, shape=y.shape, dtype=y.dtype)
        auto = k.call_adjoint(action, yv, av, like=(x.shape, x.dtype))
        given = k.call_adjoint(action, yv, av, like=(x.shape, x.dtype), adjoint=adjoint)
        program = builder.finish((result, auto, given))
    assert str(program.work.flops) == "3 fn"
    assert program.work.flops.value == 3 * a.size

    def evaluate(matrix, v, w):
        return tuple(r.value for r in ir.run(program, (matrix, v, w), backend_of(v)))

    actual = jax.jit(evaluate)(a, x, y)
    for value, want in zip(actual, (a @ x, a.conj().T @ y, a.conj().T @ y), strict=True):
        np.testing.assert_allclose(value, want, atol=1e-12)
    mixed = k.call_adjoint(action, y.real, a, like=(x.shape, x.dtype))
    np.testing.assert_allclose(mixed, a.conj().T @ y.real, atol=1e-12)
    with pytest.raises(ValueError, match="Linear action returned"):
        k.call(action, x, a, shape=(4,), dtype=y.dtype)


def test_conditional_callback_jit_jvp_and_vjp_use_only_the_selected_branch():
    values = (np.bool_(False), np.float64(-4), np.float64(3))
    predicate, point, scale = (ir.Value(v.shape, v.dtype) for v in values)
    with ir.Builder((predicate, point, scale)) as builder:
        value = k.call_if(
            predicate, lambda x, w: jnp.sqrt(x) * w, point, scale, shape=(), dtype=scale.dtype
        )
        program = builder.finish((value,))
    assert program.work.flops.value == 1
    backend = backend_of(jnp.asarray(0.0))

    def evaluate(active, x, w):
        return ir.run(program, (active, x, w), backend)[0].value

    @jax.jit
    def derivatives(active, x, w):
        def f(x, w):
            return evaluate(active, x, w)

        value, tangent = jax.jvp(f, (x, w), (jnp.ones_like(x), jnp.ones_like(w)))
        return value, tangent, *jax.grad(f, argnums=(0, 1))(x, w)

    np.testing.assert_array_equal(derivatives(*values), (0, 0, 0, 0))
    np.testing.assert_allclose(derivatives(True, 4.0, 3.0), (6, 2.75, 0.75, 2))
    with pytest.raises(TypeError, match="scalar boolean"):
        k.call_if(jnp.array([False]), jnp.sqrt, 4.0, shape=(), dtype=np.float64)
    with pytest.raises(TypeError, match="scalar boolean"):
        k.call_if(jnp.array(1), jnp.sqrt, 4.0, shape=(), dtype=np.float64)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_inactive_callback_is_never_invoked_in_eager_execution(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        x, w = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (-4.0, np.nan))
    else:
        x, w = np.array(-4.0), np.array(np.nan)

    def invalid(*_):
        raise AssertionError("evaluated inactive callback")

    with stx.use_backend(backend):
        value = k.call_if(False, invalid, x, w, shape=(2,), dtype=np.float64)
    if backend == "torch":
        gradients = torch.autograd.grad(value.sum(), (x, w))
        assert all(torch.equal(g, torch.zeros_like(g)) for g in gradients)
        value = value.detach().numpy()
    np.testing.assert_array_equal(value, [0.0, 0.0])


@pytest.mark.torch
@pytest.mark.parametrize("literal_first", [False, True])
def test_inactive_torch_callback_accepts_a_literal_beside_its_differentiable_input(literal_first):
    torch = pytest.importorskip("torch")
    point = torch.tensor(float("nan"), dtype=torch.float64, requires_grad=True)
    inputs = (2.0, point) if literal_first else (point, 2.0)
    zero = k.call_if(False, lambda a, b: a * b, *inputs, shape=(), dtype=np.float64)
    (gradient,) = torch.autograd.grad(zero, point)
    assert zero.device == point.device and zero.item() == gradient.item() == 0


@pytest.mark.parametrize("complex_input", [False, True])
def test_cg_matches_dense_per_column_with_preconditioning(complex_input):
    rng = np.random.default_rng(54)
    x = rng.normal(size=(7, 7))
    y = rng.normal(size=(7, 3))
    if complex_input:
        x = x + 1j * rng.normal(size=x.shape)
        y = y + 1j * rng.normal(size=y.shape)
    a = jnp.asarray(x.conj().T @ x + 3 * np.eye(len(x)))
    y[:, 0] = 0
    y *= np.array([1.0, 1e-150, 1e150])
    rhs = jnp.asarray(y)

    def solve(b):
        return k.conjugate_gradient(
            lambda v: a @ v,
            b,
            precondition=lambda v: v / a.diagonal(),
            rtol=2e-12,
            atol=0,
            max_iterations=24,
        )

    result = jax.jit(solve)(rhs)
    assert result.converged.tolist() == [True, True, True]
    assert result.iterations[0] == 0
    assert np.all(np.asarray(result.iterations[1:]) > 0)
    for i in (1, 2):
        scale = np.max(np.abs(y[:, i]))
        np.testing.assert_allclose(
            result.value[:, i] / scale, np.linalg.solve(a, y[:, i] / scale), atol=4e-12
        )

    limited = k.conjugate_gradient(
        lambda v: a @ v, rhs, precondition=None, rtol=2e-12, atol=0, max_iterations=0
    )
    assert limited.converged.tolist() == [True, False, False]
    assert limited.iterations.tolist() == [0, 0, 0]


def test_guarded_cg_keeps_intermediate_status():
    backend = backend_of()

    def apply(v):
        return 3 * v, jnp.where(v[0] > 0.8, jnp.int32(3), jnp.int32(0))

    y = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    x, ok, steps, status = backend.kernels["conjugate_gradient"](
        apply, y, rtol=1e-12, atol=0, max_iterations=4
    )
    np.testing.assert_array_equal(status, [3, 0])
    np.testing.assert_array_equal(ok, [False, True])
    np.testing.assert_array_equal(steps, [1, 1])
    np.testing.assert_allclose(x[:, 1], y[:, 1] / 3)


def test_cg_recomputes_the_residual_after_recurrence_drift_in_float32():
    a = jnp.array([[3, 0.7, 0.1], [0.7, 1.6, -0.3], [0.1, -0.3, 2.7]], dtype=jnp.float32)
    b = jnp.array([0.8, -1.5, 2.1], dtype=jnp.float32)
    result = k.conjugate_gradient(
        lambda v: a @ v, b, precondition=None, rtol=1e-12, atol=0, max_iterations=35
    )
    assert result.iterations < 35
    assert jnp.linalg.norm(a @ result.value - b) > 1e-12 * jnp.linalg.norm(b)
    assert not result.converged


def test_cg_checks_preconditioning_only_for_directions_it_uses():
    cg = backend_of().kernels["conjugate_gradient"]
    a = jnp.diag(jnp.array([1.0, 4.0]))
    rhs = jnp.ones(2)

    def precondition(v):
        return v, jnp.where(v[1] < 0, jnp.int32(3), jnp.int32(0))

    def action(v):
        return a @ v, jnp.int32(0)

    _, converged, steps, status = cg(
        action, rhs, precondition, rtol=1e-12, atol=0, max_iterations=1
    )
    # After one step r[1] is negative. There is no second direction to precondition.
    assert not converged and steps == 1 and status == 0
    _, converged, steps, status = cg(
        action,
        jnp.stack((rhs, 0 * rhs), axis=1),
        lambda v: (v, jnp.int32(3)),
        rtol=1e-12,
        atol=0,
        max_iterations=0,
    )
    np.testing.assert_array_equal(converged, [False, True])
    np.testing.assert_array_equal(steps, [0, 0])
    np.testing.assert_array_equal(status, [0, 0])


def test_eager_optional_region_can_be_omitted_or_none():
    routine = k.declaration("conjugate_gradient")
    b = jnp.array([1.0, 2.0])
    options = dict(rtol=1e-12, atol=0, max_iterations=1)
    for args in ((), (None,)):
        x, converged, iterations = routine(lambda v: 2 * v, b, *args, **options)
        np.testing.assert_allclose(x, b / 2)
        assert converged and iterations == 1
    with pytest.raises(TypeError, match="action"):
        routine(None, b, **options)
    with pytest.raises(TypeError, match="precondition"):
        routine(lambda v: v, b, 3, **options)
    with pytest.raises(TypeError, match="cannot be None"):
        k.transpose(None)


def test_jax_map_over_multiple_inputs_and_outputs():
    a = jnp.arange(12.0).reshape(4, 3)
    b = jnp.array([2.0, 0.0, -1.0, 3.0])

    def mapper(x, row_weight):
        return x * row_weight, jnp.sum(x)

    multiplied, sums = jax.jit(lambda v, w: k.map(mapper, (v, w), count=4))(a, b)
    np.testing.assert_allclose(multiplied, a * b[:, None])
    np.testing.assert_allclose(sums, a.sum(axis=1))
    assert k.map(lambda row: (row,), a, count=4).shape == a.shape
    x = ir.Value(a.shape, a.dtype)
    with ir.Builder((x,)):
        assert k.map(lambda row: (row,), x, count=4).shape == x.shape
    native = backend_of(a).kernels["map"]
    _, statuses = native(lambda x, w: (mapper(x, w), jnp.int32(w < 0)), a, b, count=4)
    np.testing.assert_array_equal(statuses, [0, 0, 1, 0])


def test_declared_region_works_under_an_independent_kernel_name(monkeypatch):
    @k.kernel(
        result=lambda x, action: ((x.shape, None), (x.shape[:1], "index")),
        flops=lambda x, action: x.shape[0] * sum(ins.work.flops for ins in action.body),
        regions=lambda x, action: (k.RegionArgument(1, "action", ((x, x.shape[1:]),), x.shape[0]),),
    )
    def transform_rows(x, action): ...

    data = jnp.asarray([[1.0, 0.0], [-1.0, 2.0]], dtype=jnp.float32)
    backend = backend_of(data)
    monkeypatch.setattr(
        backend, "kernels", {**backend.kernels, "transform_rows": lambda x, f: jax.lax.map(f, x)}
    )
    np.testing.assert_array_equal(transform_rows(data, lambda v: v + v), 2 * data)
    x = ir.Value(data.shape, data.dtype)
    with ir.Builder((x,)) as builder:
        result = transform_rows(x, lambda v: ir.guard(v + v, ir.require(v[0] >= 0)))
        assert result.dtype == data.dtype
        program = builder.finish(result)
    (instruction,) = [ins for ins in program.body if ins.op == "transform_rows"]
    assert isinstance(instruction.inputs[1], ir.Region)
    (actual,) = ir.run(program, (data,), backend)
    np.testing.assert_array_equal(actual.value, 2 * data)
    assert actual.status == Status.UNRESOLVED


@pytest.mark.parametrize(
    "callback",
    (lambda varied, fixed: fixed, lambda varied, fixed: (2 * varied, fixed)),
    ids=("unused-input", "independent-second-result"),
)
def test_region_variation_conservatively_reaches_an_independent_factor(callback):
    varied, fixed = (ir.Value((2, 2), np.dtype("float64")) for _ in range(2))
    with ir.Builder((varied, fixed)) as builder:
        mapped = k.map(callback, (varied, fixed), count=2)
        values = mapped if isinstance(mapped, tuple) else (mapped,)
        factor = k.cholesky(values[-1])
        program = builder.finish((*values[:-1], factor))
    # A region kernel conservatively marks every output when any input varies,
    # even this output that uses only the fixed matrix.
    moving, forbidden = variation(program.body, {varied})
    assert factor in moving and forbidden == {"cholesky"}


def test_compiled_regions_preserve_mapped_and_per_rhs_statuses():
    a = ir.Value((2, 2), np.dtype("float64"))
    b = ir.Value((2, 2), a.dtype)

    def checked(v):
        return ir.guard(k.matmul(a, v), ir.require(k.lt(v[0], 0.9)))

    with ir.Builder((a, b)) as builder:
        guarded, plain = k.map(lambda v: (checked(v), k.matmul(a, v)), k.transpose(b), count=2)
        cg = k.conjugate_gradient(
            checked, b, precondition=None, atol=0, rtol=1e-12, max_iterations=4
        )
        program = builder.finish(
            (guarded, plain, builder.result(cg.value, columns=(2,)), cg.converged)
        )

    def evaluate(matrix, rhs):
        return tuple((r.value, r.status) for r in ir.run(program, (matrix, rhs), backend_of(rhs)))

    matrix = np.diag([2.0, 3.0])
    rhs = np.eye(2)
    mapped, unguarded, solution, converged = jax.jit(evaluate)(matrix, rhs)
    np.testing.assert_allclose(mapped[0], (matrix @ rhs).T)
    np.testing.assert_array_equal(mapped[1], Status.UNRESOLVED)
    np.testing.assert_array_equal(unguarded[1], mapped[1])
    np.testing.assert_array_equal(solution[1], [Status.UNRESOLVED, Status.OK])
    np.testing.assert_array_equal(converged[0], [False, True])
    np.testing.assert_allclose(solution[0][:, 1], np.linalg.solve(matrix, rhs[:, 1]))


def test_region_costs_use_named_iteration_limit_and_shared_workspace():
    n = k.Poly.symbol("n", 7)
    count = k.Poly.symbol("m", 3)
    matrix = ir.Value((n, n), np.dtype("complex128"))
    v = ir.Value((n,), matrix.dtype)
    with ir.Builder((matrix, v)) as builder:
        image = k.matmul(matrix, v)
    status = ir.Value((), np.dtype("int32"))
    action = ir.Region((v,), (matrix, status), tuple(builder.body), (image,), status)
    b = ir.Value((n, count), v.dtype)
    declared = k.declaration("conjugate_gradient")
    apply, precondition = declared.regions(action, b, max_iterations=40)
    assert declared.per_column_status
    assert (apply.position, precondition.position) == (0, 2)
    assert apply.parameters == precondition.parameters == ((b, (n,)),)
    assert str(apply.times) == "iters m + m" and int(apply.times) == 123
    assert str(precondition.times) == "iters m" and int(precondition.times) == 120
    types, work = k.describe(
        "conjugate_gradient", action, b, rtol=1e-8, atol=0.0, max_iterations=40
    )
    assert (
        len(types) == 4 and types[0] == (b.shape, b.dtype) and types[-1] == ((count,), status.dtype)
    )
    _, fixed = k.describe("conjugate_gradient", action, b, rtol=1e-8, atol=0, max_iterations=0)
    assert fixed.flops.value == 3 * (49 + 6 * 7)
    assert work.flops.value == 40 * 3 * (49 + 5 * 7) + fixed.flops.value
    _, with_precondition = k.describe("conjugate_gradient", action, b, action, max_iterations=40)
    assert with_precondition.flops - work.flops == precondition.times * n**2
    assert "iters" in str(work.flops) and "iters" not in str(work.stored_entries)
    _, ten = k.describe("conjugate_gradient", action, b, rtol=1e-8, atol=0, max_iterations=10)
    assert work.flops - fixed.flops == 4 * (ten.flops - fixed.flops)
    assert work.stored_entries == ten.stored_entries
    batch = ir.Value((count, n), v.dtype)
    (mapped_region,) = k.declaration("map").regions(action, batch, count=count)
    assert mapped_region.parameters == ((batch, (n,)),) and mapped_region.times is count
    outputs, mapped = k.describe("map", action, batch, count=count)
    assert outputs == (((count, n), v.dtype), ((count,), status.dtype))
    assert str(mapped.flops) == "m n^2"
    assert str(mapped.stored_entries) == "m n + m + n"


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("width", [0, 2])
def test_banded_cholesky_substitution_and_selected_diagonal(backend, width):
    n = 7
    rng = np.random.default_rng(98)
    matrix = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    lower = np.tril(np.triu(matrix, -width))
    np.fill_diagonal(lower, 2.0 + np.abs(np.diag(lower)))
    matrix = lower @ lower.conj().T
    # The true diagonal is real. Ignore the imaginary roundoff in this dense reference product.
    np.fill_diagonal(matrix, matrix.diagonal().real)
    ab = np.zeros((width + 1, n), dtype=matrix.dtype)
    for d in range(width + 1):
        ab[d, : n - d] = np.diag(matrix, -d)
    expected = la.cholesky_banded(ab, lower=True)
    ab = _array_on(backend, ab)
    chol = k.banded_cholesky(ab, width=width)
    np.testing.assert_allclose(_reference_array(chol), expected, atol=1e-13)
    inverse_diag = k.banded_inverse_diagonal(chol, width=width)
    np.testing.assert_allclose(
        _reference_array(inverse_diag), np.linalg.inv(matrix).diagonal(), atol=1e-13
    )
    rhs = rng.normal(size=(n, 2))
    for b in (rhs, rhs[:, 0].copy()):
        for orientation, op in (
            ("plain", lower),
            ("transpose", lower.T),
            ("adjoint", lower.conj().T),
            ("conjugate", lower.conj()),
        ):
            result = k.banded_substitution(
                chol, _array_on(backend, b), width=width, orientation=orientation
            )
            np.testing.assert_allclose(_reference_array(result), np.linalg.solve(op, b), atol=1e-13)
    broken = k.banded_cholesky(_array_on(backend, np.array([[1.0, 0.0, -2.0]])), width=0)
    np.testing.assert_array_equal(np.isnan(_reference_array(broken)), [[False, True, True]])


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("lower,upper", [(0, 2), (2, 1)])
def test_pivoted_band_lu_matches_lapack_in_all_orientations(backend, lower, upper):
    n = 8
    rng = np.random.default_rng(31)
    matrix = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    matrix = np.triu(np.tril(matrix, upper), -lower)
    if lower:
        matrix[0, 0], matrix[2, 0] = 0.02, 4.0j
    matrix[-1, -1] += 1.5
    ab = np.zeros((lower + upper + 1, n), dtype=matrix.dtype)
    for d in range(-lower, upper + 1):
        ab[upper - d, max(0, d) : min(n, n + d)] = np.diag(matrix, d)
    gbtrf = la.get_lapack_funcs("gbtrf", (ab,))
    packed, steps, info = gbtrf(np.pad(ab, ((lower, 0), (0, 0))), lower, upper)
    assert info == 0
    if lower:
        assert steps[0] == 2

    def factor(a):
        return k.banded_lu(a, lower=lower, upper=upper)

    factors, pivots = (jax.jit(factor) if backend == "jax" else factor)(_array_on(backend, ab))
    np.testing.assert_allclose(_reference_array(factors), packed, atol=1e-13)
    np.testing.assert_array_equal(_reference_array(pivots), steps)
    rhs = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    for orientation, op in (
        ("plain", matrix),
        ("transpose", matrix.T),
        ("adjoint", matrix.conj().T),
        ("conjugate", matrix.conj()),
    ):
        for b in (rhs, rhs[:, 0].copy()):
            result = k.banded_lu_solve(
                factors,
                pivots,
                _array_on(backend, b),
                lower=lower,
                upper=upper,
                orientation=orientation,
            )
            np.testing.assert_allclose(_reference_array(result), np.linalg.solve(op, b), atol=1e-12)
    f = ir.Value(factors.shape, np.dtype("complex64"))
    i = ir.Value((n,), np.dtype("int32"))
    b = ir.Value((n,), np.dtype("float32"))
    types, _ = k.describe("banded_lu_solve", f, i, b, lower=lower, upper=upper)
    assert types[0][1] == np.dtype("complex64")


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_band_lu_indices_do_not_promote_the_solution(backend, dtype):
    ab = _array_on(backend, np.array([[2.0, 4.0]], dtype=dtype))
    rhs = _array_on(backend, np.array([1, -2], dtype=np.float32))
    f, p = k.banded_lu(ab, lower=0, upper=0)
    result = k.banded_lu_solve(f, p, rhs, lower=0, upper=0)
    assert _reference_array(result).dtype == dtype
    np.testing.assert_allclose(_reference_array(result), [0.5, -0.5])
    types, _ = k.describe("banded_lu_solve", f, p, rhs, lower=0, upper=0)
    assert types[0][1] == dtype


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("shape", [(9, 4), (3, 7)])
def test_thin_qr_and_svd_match_dense(backend, shape):
    rng = np.random.default_rng(14)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    a = _array_on(backend, matrix)
    q, r = map(_reference_array, k.qr(a))
    u, singular, vh = map(_reference_array, k.svd(a))
    p = min(shape)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(p), atol=2e-14)
    np.testing.assert_allclose(np.tril(r, -1), 0, atol=0)
    np.testing.assert_allclose(q @ r, matrix, atol=2e-14)
    np.testing.assert_allclose((u * singular) @ vh, matrix, atol=2e-14)
    np.testing.assert_allclose(singular, np.linalg.svd(matrix, compute_uv=False))
    for kernel, arrays in (("qr", (q, r)), ("svd", (u, singular, vh))):
        specs, _ = k.describe(kernel, a)
        assert specs == tuple((x.shape, x.dtype) for x in arrays)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_least_squares_error_scales_before_products(backend):
    from structax.checks import least_squares_error

    def array(x):
        return _array_on(backend, np.array(x, dtype=np.float64))

    # Each product ||A||² ||x|| would overflow or underflow if formed separately.
    for a, x, b, g in ((1e200, 1e-200, 2, 1e200), (1e-200, 1e200, 2, 1e-200)):
        args = (array([[1, 0]]), array([[g, 0]]), array([[x, 0]]), array([[b, 0]]))
        for bound in (None, array(a)):
            eta = least_squares_error(*args, bound)
            np.testing.assert_allclose(_reference_array(eta), [1 / 3, 0], rtol=2e-13)
    np.testing.assert_array_equal(
        _reference_array(least_squares_error(array([0]), array([1]), array([0]), array([1]), None)),
        np.inf,
    )


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_gmres_restarts_complex_system_and_checks_each_original_rhs(backend):
    rng = np.random.default_rng(16)
    matrix = 5 * np.eye(7) + rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))
    rhs = rng.normal(size=(7, 2)) + 1j * rng.normal(size=(7, 2))
    rhs[:, 1] = 0
    a, b, d = (_array_on(backend, x) for x in (matrix, rhs, matrix.diagonal().copy()))

    def solve(v):
        return k.gmres(
            lambda x: a @ x,
            v,
            precondition=lambda x: x / d,
            rtol=1e-12,
            atol=0,
            max_iterations=100,
            restart=3,
        )

    result = (jax.jit(solve) if backend == "jax" else solve)(b)
    np.testing.assert_array_equal(_reference_array(result.converged), [True, True])
    count = _reference_array(result.iterations)
    assert count[0] > 3 and count[1] == 0
    np.testing.assert_allclose(
        _reference_array(result.value), np.linalg.solve(matrix, rhs), atol=2e-12
    )
    stopped = k.gmres(lambda x: a @ x, b, rtol=1e-14, atol=0, max_iterations=0, restart=3)
    np.testing.assert_array_equal(_reference_array(stopped.converged), [False, True])


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_projected_error_at_extreme_scales(backend):
    from structax.checks import projected_error

    def array(x):
        return _array_on(backend, np.array(x, dtype=np.float64))

    for scale in (1e-295, 1e295):
        result = projected_error(
            array([[scale, 0]]), array([[0.5, 0]]), array([[scale, 0]]), array(2 * scale)
        )
        np.testing.assert_allclose(_reference_array(result), [0.5, 0], rtol=2e-13)
    result = projected_error(array([1e300]), array([1e200]), array([1]), array(1e200))
    np.testing.assert_allclose(_reference_array(result), 1e-100, rtol=2e-13, atol=0)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("shape", [(10, 6), (5, 8)])
def test_lsmr_minimum_norm_true_errors_and_iteration_limit(backend, shape):
    rng = np.random.default_rng(75)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    rhs = rng.normal(size=(shape[0], 3)) + 1j * rng.normal(size=(shape[0], 3))
    rhs[:, -1] = 0
    a, b = (_array_on(backend, x) for x in (matrix, rhs))

    def solve(b, limit):
        return k.lsmr(
            lambda x: a @ x,
            lambda y: a.conj().T @ y,
            b,
            columns=shape[1],
            rtol=1e-12,
            atol=0,
            max_iterations=limit,
        )

    result = (jax.jit(solve, static_argnums=1) if backend == "jax" else solve)(b, 40)
    x = np.asarray(_reference_array(result.value))
    np.testing.assert_allclose(x, np.linalg.lstsq(matrix, rhs, rcond=None)[0], atol=5e-12)
    np.testing.assert_array_equal(_reference_array(result.converged), [True, True, True])
    assert int(result.iterations[-1]) == 0
    at_limit = solve(b, 1)
    np.testing.assert_array_equal(_reference_array(at_limit.converged), [False, False, True])
    r = rhs - matrix @ x
    a_norm = np.linalg.norm(matrix, ord=2)
    assert np.all(
        (
            np.linalg.norm(r, axis=0)
            <= 1e-12 * (np.linalg.norm(rhs, axis=0) + a_norm * np.linalg.norm(x, axis=0))
        )
        | (
            np.linalg.norm(matrix.conj().T @ r, axis=0)
            <= 1e-12 * a_norm * np.linalg.norm(r, axis=0)
        )
    )


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("method", ["lanczos", "lobpcg"])
@pytest.mark.parametrize("largest", [False, True])
def test_extreme_complex_ritz_pairs_report_true_action_residuals(backend, method, largest):
    rng = np.random.default_rng(52)
    matrix = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
    matrix = matrix + matrix.conj().T
    block = rng.normal(size=(9, 3)) + 1j * rng.normal(size=(9, 3))
    a = _array_on(backend, matrix)
    start = _array_on(backend, block[:, 0].copy() if method == "lanczos" else block)
    options = {"k": 3} if method == "lanczos" else {"precondition": lambda p: p}

    def solve(v):
        return getattr(k, method)(
            lambda x: a @ x, v, **options, largest=largest, rtol=1e-10, max_iterations=36
        )

    result = (jax.jit(solve) if backend == "jax" else solve)(start)
    values, vectors, converged = map(_reference_array, result[:3])
    expected = np.linalg.eigvalsh(matrix)
    np.testing.assert_allclose(values, (expected[::-1] if largest else expected)[:3], rtol=1e-10)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(3), atol=2e-12)
    errors = np.linalg.norm(matrix @ vectors - vectors * values, axis=0)
    np.testing.assert_array_equal(converged, errors <= 1e-10 * np.max(np.abs(values)))
    assert np.all(converged)
    if method == "lobpcg":
        short = k.lobpcg(lambda x: a @ x, start, largest=largest, rtol=1e-12, max_iterations=0)
        assert int(short.iterations) == 0 and not np.any(_reference_array(short.converged))
    else:
        short = k.lanczos(
            lambda x: a @ x, start, k=3, largest=largest, rtol=1e-12, max_iterations=1
        )
        assert not np.any(_reference_array(short.converged)) and int(short.iterations) == 1


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_spectral_subspace_breakdown_preserves_multiplicities(backend):
    diag = _array_on(backend, np.array([-2.0, -2.0, 3.0, 3.0]))
    start = _array_on(backend, np.array([0.0, 0.0, 1.0, 0.0]))
    result = k.lanczos(lambda x: diag * x, start, k=4, max_iterations=4, largest=True, rtol=1e-12)
    np.testing.assert_allclose(_reference_array(result.values), [3, 3, -2, -2], atol=1e-12)
    assert np.all(_reference_array(result.converged))
    dependent = _array_on(backend, np.ones((4, 3)))
    result = k.lobpcg(lambda x: diag * x, dependent, largest=True, rtol=1e-12, max_iterations=8)
    assert not np.any(_reference_array(result.converged))


@pytest.mark.parametrize("family", ["jax", "torch"])
def test_iteration_routines_keep_region_failures_through_final_residual(family):
    x = _array_on(family, np.array([1.0, 2.0, 3.0]))
    routine = backend_of(x).kernels
    error, ok = (_array_on(family, np.int32(v)) for v in (4, 0))

    def good(v):
        return v, ok

    def bad(v):
        return v, error

    for name, args, kwargs in (
        ("gmres", (good, x, bad), dict(atol=0, restart=2)),
        ("lsmr", (good, bad, x), dict(atol=0, columns=3)),
        ("lanczos", (bad, x), dict(k=1, largest=True)),
        ("lobpcg", (bad, x[:, None]), dict(largest=False)),
    ):
        _, *info, status = routine[name](*args, **kwargs, rtol=1e-6, max_iterations=3)
        assert int(status) == 4
        assert not np.any(_reference_array(info[-2]))


@pytest.mark.parametrize("family", ["jax", "torch"])
def test_empty_rhs_batches_and_unusable_singular_values(family):
    rhs = _array_on(family, np.empty((2, 0)))
    matrix = _array_on(family, np.ones((2, 3)))
    for kernel, args, options, domain in (
        (k.gmres, (lambda x: x, rhs), {"restart": 2}, 2),
        (k.lsmr, (lambda x: matrix @ x, lambda x: matrix.T @ x, rhs), {"columns": 3}, 3),
    ):
        result = kernel(*args, rtol=1e-8, atol=0, max_iterations=3, **options)
        assert result.value.shape == (domain, 0)
        assert result.converged.shape == result.iterations.shape == (0,)
    _, singular, _ = k.svd(_array_on(family, np.array([[1.0, 0.0], [np.nan, 2.0]])))
    assert np.all(np.isnan(_reference_array(singular)))


def test_krylov_schemas_charge_true_residual_actions_and_block_widths():
    rhs = ir.Value((7, 3), np.dtype("complex128"))
    vector = ir.Value((7,), rhs.dtype)
    w = ir.Value((4, 7), rhs.dtype)
    block = ir.Value((7, 2), rhs.dtype)
    with ir.Builder((rhs, vector, w, block)) as builder:
        gmres = k.gmres(
            lambda x: x, rhs, precondition=lambda x: x, rtol=0, atol=0, restart=3, max_iterations=4
        )
        lsmr = k.lsmr(
            lambda x: k.matmul(k.transpose(w), x),
            lambda y: k.matmul(w, y),
            rhs,
            columns=4,
            rtol=0,
            atol=0,
            max_iterations=4,
        )
        lanczos = k.lanczos(lambda x: x, vector, k=2, largest=True, rtol=0, max_iterations=4)
        lobpcg = k.lobpcg(
            lambda x: x, block, precondition=lambda x: x, largest=True, rtol=0, max_iterations=4
        )
    assert gmres.value.shape == rhs.shape and lsmr.value.shape == (4, 3)
    assert gmres.converged.shape == lsmr.iterations.shape == (3,)
    for pairs in (lanczos, lobpcg):
        assert pairs.values.shape == pairs.converged.shape == (2,)
        assert pairs.values.dtype == np.float64 and pairs.vectors.shape == (7, 2)
    budgets = {"gmres": (15, 12), "lsmr": (15, 18), "lanczos": (6,), "lobpcg": (20, 8)}
    for instruction in builder.body:
        if instruction.op in budgets:
            declared = k.declaration(instruction.op)
            args = declared.regions(*instruction.inputs, **dict(instruction.static))
            assert tuple(int(arg.times) for arg in args) == budgets.pop(instruction.op)
            assert instruction.work.flops > 0 and instruction.work.stored_entries > 0
    assert not budgets


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("steps", [1, 5])
def test_gauss_quadrature_matches_independent_tridiagonal_eigensolves(backend, steps):
    rng = np.random.default_rng(81)
    diagonal = rng.normal(size=(steps, 4))
    off = rng.uniform(0.1, 0.8, size=(steps - 1, 4))
    nodes, weights = k.gauss_quadrature(_array_on(backend, diagonal), _array_on(backend, off))
    for col in range(4):
        values, vectors = la.eigh_tridiagonal(diagonal[:, col], off[:, col])
        np.testing.assert_allclose(_reference_array(nodes)[:, col], values, atol=1e-13)
        np.testing.assert_allclose(_reference_array(weights)[:, col], vectors[0] ** 2, atol=1e-13)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_lanczos_quadrature_preserves_the_mass_of_each_start_at_breakdown(backend):
    rng = np.random.default_rng(82)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    matrix = la.block_diag(2.0, 3.0, (rotation * [4.0, 5.0, 8.0]) @ rotation.conj().T)
    starts = np.zeros((5, 4), np.complex128)
    starts[0, 0] = 3j
    starts[:2, 1] = [1, 2j]
    starts[:, 2] = rng.normal(size=5) + 1j * rng.normal(size=5)
    a, z = _array_on(backend, matrix), _array_on(backend, starts)

    def measure(matrix, probes):
        t = k.lanczos_tridiagonal(lambda v: matrix @ v, probes, steps=5)
        return *t, *k.gauss_quadrature(*t)

    run = jax.jit(measure) if backend == "jax" else measure
    diagonal, off, nodes, weights = map(np.asarray, run(a, z))
    assert diagonal.dtype == off.dtype == nodes.dtype == weights.dtype == np.float64
    np.testing.assert_array_equal(diagonal[:, 0], 2)
    np.testing.assert_array_equal(off[:, 0], 0)
    np.testing.assert_array_equal(off[1:, 1], 0)
    np.testing.assert_array_equal(diagonal[2:, 1], diagonal[0, 1])
    np.testing.assert_array_equal(diagonal[:, 3], 1)
    np.testing.assert_array_equal(off[:, 3], 0)
    assert np.all(nodes > 0)
    values, basis = np.linalg.eigh(matrix)
    expected = np.log(values) @ np.abs(basis.conj().T @ starts) ** 2
    computed = (weights * np.log(nodes)).sum(axis=0) * (np.abs(starts) ** 2).sum(axis=0)
    np.testing.assert_allclose(computed, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_partial_lanczos_quadrature_matches_moments_at_extreme_start_scales(backend):
    spectrum = np.linspace(-1, 1, 7)
    diagonal = _array_on(backend, spectrum)
    starts = _array_on(backend, np.full((7, 2), [1e-280, 1e308]))
    steps = 3
    t = k.lanczos_tridiagonal(lambda v: diagonal * v, starts, steps=steps)
    nodes, weights = map(np.asarray, k.gauss_quadrature(*t))
    for degree in range(2 * steps):
        computed = (weights * nodes**degree).sum(axis=0)
        np.testing.assert_allclose(computed, (spectrum**degree).mean(), atol=2e-14)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_lanczos_keeps_invalid_columns_local_and_only_carries_action_status(backend):
    starts = _array_on(backend, np.array([[0.0, np.nan, 1.0], [0.0, 1.0, 0.0]]))
    bad = _array_on(backend, np.int32(Status.VIOLATED))
    seen = []

    def action(v):
        seen.append(None)
        return 3 * v, bad

    routine = backend_of(starts).kernels["lanczos_tridiagonal"]
    d, e, status = routine(action, starts, steps=2)
    assert int(status) == Status.VIOLATED
    if backend == "torch":
        assert len(seen) == 1
    nodes, weights = map(np.asarray, k.gauss_quadrature(d, e))
    np.testing.assert_array_equal(nodes[:, [0, 2]], [[1, 3], [1, 3]])
    assert np.isnan(nodes[:, 1]).all() and np.isnan(weights[:, 1]).all()
    for probes in (starts[:, :2], starts[:, :0]):
        diag, off, status = routine(action, probes, steps=2)
        assert int(status) == Status.OK
        nodes, weights = k.gauss_quadrature(diag, off)
        assert nodes.shape == weights.shape == diag.shape == (2, probes.shape[1])
    if backend == "torch":
        assert len(seen) == 1


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_log_quadrature_factors_on_exhausted_and_empty_probes(backend):
    d = np.array([2.0, 2.0, 3.0, 4.0, 5.0])
    z = np.zeros((5, 3), np.complex128)
    z[0, 0] = 1j
    z[:3, 1] = [1, -1j, 2]
    diagonal, starts = map(lambda a: _array_on(backend, a), (d, z))
    rng = np.random.default_rng(14)
    direction = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    direction = (direction + direction.conj().T) / 2
    gap = d[:, None] - d
    slope = (np.log(d[:, None]) - np.log(d)) / np.where(gap == 0, 1, gap)
    exact = np.sum(z.conj() * ((np.where(gap == 0, 1 / d, slope) * direction) @ z), axis=0)
    for steps in (3, 5):
        left, right = k.log_quadrature_factors(lambda v: diagonal * v, starts, steps=steps)
        products = (np.asarray(left).conj() * (direction @ np.asarray(right))).real.sum(axis=0)
        np.testing.assert_allclose(products.reshape(3, steps).sum(axis=1), exact, atol=2e-14)
    magnitudes = np.array([1e-200, 1e200])
    scaled = _array_on(backend, z[:, :1] * magnitudes)
    left, right = k.log_quadrature_factors(lambda v: diagonal * v, scaled, steps=1)
    normalized = (np.asarray(left) / magnitudes).conj() * (
        direction @ (np.asarray(right) / magnitudes)
    )
    np.testing.assert_allclose(normalized.sum(axis=0).real, exact[0].real, atol=2e-14)
    empty = k.log_quadrature_factors(lambda v: diagonal * v, starts[:, :0], steps=3)
    assert all(x.shape == (5, 0) for x in empty)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_log_quadrature_factors_propagate_projection_and_action_failures(backend):
    diagonal = _array_on(backend, np.arange(2.0, 10.0))
    starts = _array_on(backend, np.ones((8, 1)))
    routine = backend_of(starts).kernels["log_quadrature_factors"]
    ok = _array_on(backend, np.int32(Status.OK))
    violated = _array_on(backend, np.int32(Status.VIOLATED))
    bad, _, status = routine(lambda x: (-diagonal * x, ok), starts, steps=4)
    assert int(status) == Status.UNRESOLVED and np.isnan(np.asarray(bad)).all()

    def guarded(vector):
        # The primal actions see unit basis vectors. The polynomial correction
        # also applies the operator to a residual weighted by the projected derivative.
        return diagonal * vector, k.where(k.sum(vector * vector) < 0.9, violated, ok)

    _, _, status = routine(guarded, starts, steps=4)
    assert int(status) == Status.VIOLATED


@pytest.mark.torch
def test_torch_compiles_the_log_quadrature_correction_as_one_graph():
    torch = pytest.importorskip("torch")
    diagonal = torch.arange(1, 7, dtype=torch.float64)
    starts = torch.ones(6, 2, dtype=diagonal.dtype)
    routine = backend_of(starts).kernels["log_quadrature_factors"]

    def factors(d, z):
        ok = d.new_zeros((), dtype=torch.int32)
        return routine(lambda v: (d * v, ok), z, steps=4)

    expected = factors(diagonal, starts)
    actual = torch.compile(factors, backend="eager", fullgraph=True)(diagonal, starts)
    torch.testing.assert_close(actual, expected)


def test_log_quadrature_factors_preserve_orthogonality_in_long_recurrences():
    rng = np.random.default_rng(5)
    n, steps = 110, 60
    diagonal = np.geomspace(1.0, 1e5, n)
    z = rng.choice([-1.0, 1.0], size=(n, 1))
    variation = rng.normal(size=n)

    def estimate(d):
        t = k.lanczos_tridiagonal(lambda x: d * x, z, steps=steps)
        nodes, weights = k.gauss_quadrature(*t)
        return n * np.sum(weights * np.log(nodes))

    with stx.use_backend("numpy"):
        left, right = k.log_quadrature_factors(lambda x: diagonal * x, z, steps=steps)
        h = 1e-4
        difference = (estimate(diagonal + h * variation) - estimate(diagonal - h * variation)) / (
            2 * h
        )
    np.testing.assert_allclose(np.vdot(left, variation[:, None] * right), difference, atol=3e-6)


def test_lanczos_quadrature_declaration_checks_steps_and_costs_each_column():
    n, count, steps = 7, 3, 4
    matrix = ir.Value((n, n), np.dtype("complex128"))
    start = ir.Value((n, count), matrix.dtype)
    with ir.Builder((matrix, start)) as builder:
        for invalid in (0, n + 1, 1.5, True):
            with pytest.raises(ValueError, match="steps"):
                k.lanczos_tridiagonal(lambda v: v, start, steps=invalid)
        with pytest.raises(ValueError, match="preserve"):
            k.lanczos_tridiagonal(lambda v: v[0], start, steps=1)
        tridiagonal = k.lanczos_tridiagonal(lambda v: matrix @ v, start, steps=steps)
        nodes, weights = k.gauss_quadrature(*tridiagonal)
        left, right = k.log_quadrature_factors(lambda v: matrix @ v, start, steps=steps)
        assert left.shape == right.shape == (n, count * steps)
        with pytest.raises(ValueError, match="off_diagonal"):
            k.gauss_quadrature(tridiagonal.diagonal, tridiagonal.diagonal)
    assert nodes.shape == weights.shape == (steps, count)
    instructions = {ins.op: ins for ins in builder.body}
    recurrence = instructions["lanczos_tridiagonal"]
    assert recurrence.outputs[-1].shape == () and recurrence.outputs[-1].dtype == np.int32
    assert recurrence.work.flops == steps * count * n**2 + 4 * n * steps**2 * count
    assert recurrence.work.stored_entries >= steps * n + (2 * steps - 1) * count
    factor = instructions["log_quadrature_factors"]
    (action,) = k.declaration(factor.op).regions(*factor.inputs, **dict(factor.static))
    assert action.times == (2 * steps - 2) * count
    assert factor.work.flops >= action.times * n**2
    assert factor.work.stored_entries >= 2 * n * count * steps
    gauss = instructions["gauss_quadrature"].work
    assert gauss.flops == 9 * steps**3 * count
    assert gauss.stored_entries >= 2 * steps * count + steps**2
    sizes = [ir.Value((s, 1), np.float64) for s in (steps, steps - 1)]
    _, single = k.describe("gauss_quadrature", *sizes)
    assert gauss.stored_entries - single.stored_entries == 2 * steps * (count - 1)


def test_linear_primitive_instantiates_zero_directions_and_preserves_unused_cotangents():
    from jax.core import ShapedArray
    from jax.interpreters import ad

    from structax.backends.jax_linear import linear

    x = jnp.array([2.0, -1.0])
    matrix = jnp.array([[3.0, 0.5], [1.5, -2.0]])
    aval = ShapedArray(x.shape, x.dtype)

    def transpose(residuals, seeds):
        first, second = seeds
        assert first is not None and second is None
        return residuals[0].T @ first, None

    def apply(first, second):
        return linear(
            (matrix,),
            (first, second),
            tangent=lambda r, t: (r[0] @ t[0], t[0] + t[1]),
            transpose=transpose,
            results=(aval, aval),
        )

    first, second = apply(ad.Zero(aval), x)
    np.testing.assert_array_equal(first, 0)
    np.testing.assert_array_equal(second, x)
    # Only one result is seeded and the second input is a constant.
    (bar,) = jax.linear_transpose(lambda u: apply(u, x)[0], x)(x)
    np.testing.assert_allclose(bar, matrix.T @ x)

    columns = jnp.stack((x, 2 * x))
    batched = jax.vmap(lambda u, v: apply(u, v)[0], in_axes=(0, None))
    bars = jax.linear_transpose(batched, columns, x)(columns)
    np.testing.assert_allclose(bars[0], columns @ matrix)
    np.testing.assert_array_equal(bars[1], jnp.zeros_like(x))


def test_directional_traces_numeric_tangents_and_preserves_the_primal_status():
    vector = ir.Value((2,), np.dtype("float64"))
    direction = ir.Value((2,), vector.dtype)
    with ir.Builder((vector, direction)) as builder:

        def checked(v):
            return ir.guard(v * v, ir.require(k.sum(v) > 0, Status.VIOLATED)), k.sum(v)

        square, total = k.directional(checked, (vector,), (direction,))
        program = builder.finish((square, total))
        with pytest.raises(ValueError, match="one tangent"):
            k.directional(checked, (vector,), ())
    backend = backend_of()

    def run(v, dv):
        return tuple((r.value, r.status) for r in ir.run(program, (v, dv), backend))

    dv = jnp.array([2.0, 3.0])
    for v, expected_status in ((jnp.array([1.0, 2.0]), Status.OK), (-dv, Status.VIOLATED)):
        squared, summed = jax.jit(run)(v, dv)
        np.testing.assert_allclose(squared[0], 2 * v * dv)
        np.testing.assert_allclose(summed[0], dv.sum())
        assert squared[1] == summed[1] == expected_status
    eager = k.directional(lambda a, b: a * b, (v, dv), (dv, v))
    np.testing.assert_allclose(eager, v**2 + dv**2)


def test_directional_guards_each_column_from_its_own_primal_region():
    matrix = ir.Value((2, 3), np.dtype("float64"))
    direction = ir.Value(matrix.shape, matrix.dtype)

    def guarded(x):
        return ir.guard(x * x, ir.require(k.all(x >= 0, axis=0), Status.VIOLATED, per_column=True))

    with ir.Builder((matrix, direction)) as builder:
        tangent = k.directional(guarded, (matrix,), (direction,))
        program = builder.finish((builder.result(tangent, columns=(3,)),))
    (instruction,) = (ins for ins in program.body if ins.op == "directional")
    assert instruction.outputs[-1].shape == (3,) and instruction.outputs[-1].per_column
    x = jnp.array([[1.0, -2.0, 3.0], [4.0, 5.0, 6.0]])
    dx = -jnp.ones_like(x)
    (record,) = ir.run(program, (x, dx), backend_of(x))
    np.testing.assert_array_equal(record.status, [Status.OK, Status.VIOLATED, Status.OK])
    np.testing.assert_allclose(record.value, 2 * x * dx)


@pytest.mark.parametrize("symbolic", [True, False])
def test_directional_names_discrete_and_mismatched_operands_and_results(symbolic):
    if symbolic:
        x = ir.Value((2,), np.dtype("float64"))
        integer = ir.Value(x.shape, np.dtype("int32"))
        key = ir.Value((), "key")
        single, short = ir.Value(x.shape, np.dtype("float32")), ir.Value((1,), x.dtype)
    else:
        x = jnp.ones(2, dtype=jnp.float64)
        integer, key = jnp.arange(2), jax.random.key(13)
        single, short = x.astype(jnp.float32), x[:1]
    with ir.Builder((x, integer, key, single, short)) if symbolic else nullcontext():
        for invalid in (integer, key):
            with pytest.raises(ValueError, match="point 1.*floating or complex"):
                k.directional(lambda a, b: a, (x, invalid), (x, invalid))
        with pytest.raises(ValueError, match="tangent 0.*floating or complex"):
            k.directional(lambda a: a, (x,), (integer,))
        for invalid in (single, short):
            with pytest.raises(ValueError, match="tangent 0.*shape and dtype"):
                k.directional(lambda a: a, (x,), (invalid,))
        with pytest.raises(ValueError, match="result 1.*floating or complex"):
            k.directional(lambda a: (a * a, a > 0), (x,), (x,))


@pytest.mark.torch
def test_arange_uses_source_device_and_records_the_same_integer_range():
    torch = pytest.importorskip("torch")
    for device in ("cpu", "meta"):
        source = torch.empty(3, device=device)
        indices = k.arange(source, n=5)
        assert (
            indices.shape == (5,)
            and indices.dtype == torch.int32
            and indices.device == source.device
        )
    source = jnp.ones(3)
    for indices in (
        k.arange(n=5),
        k.arange(source, n=5),
        jax.jit(lambda a: k.arange(a, n=5))(source),
    ):
        assert indices.dtype == np.int32 and indices.device == source.device
        np.testing.assert_array_equal(indices, np.arange(5))
    like = ir.Value((3,), np.dtype(np.float64))
    with ir.Builder((like,)) as builder:
        explicit, default = k.arange(like, n=5), k.arange(n=5)
    assert explicit.shape == default.shape == (5,) and explicit.dtype == default.dtype == np.int32
    assert [ins.inputs for ins in builder.body] == [(like,), ()]
    assert builder.body[0].work == builder.body[1].work


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("in_dims", [(None, 0), (0, None), (0, 0)])
@pytest.mark.filterwarnings("error:An output with one or more elements was resized:UserWarning")
def test_torch_binary_scaling_batches_values_and_exponents_without_warnings(dtype, in_dims):
    torch = pytest.importorskip("torch")
    values = np.array([[0.5, -0.0, 2.0], [1.0, -0.0, 0.25]])
    if dtype == "complex128":
        values = values.astype(complex) * (1 + 0.25j)
    powers = np.array([[1, 2, -1], [-1, 0, 3]], dtype=np.int32)
    x = torch.tensor(values if in_dims[0] == 0 else values[0], dtype=getattr(torch, dtype))
    exponent = torch.tensor(powers if in_dims[1] == 0 else powers[0])
    x_ref = values if in_dims[0] == 0 else values[0]
    e_ref = powers if in_dims[1] == 0 else powers[0]
    expected = np.ldexp(x_ref.real, e_ref)
    if dtype == "complex128":
        expected = expected + 1j * np.ldexp(x_ref.imag, e_ref)
    with stx.use_backend("torch"):
        scale = backend_of(x).kernels["ldexp"]
        mapped = torch.func.vmap(scale, in_dims=in_dims)
        torch.testing.assert_close(mapped(x, exponent), torch.tensor(expected))
        compiled = torch.compile(mapped, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x, exponent), torch.tensor(expected))
        _, tangent = torch.func.jvp(lambda z: mapped(z, exponent), (x,), (torch.ones_like(x),))
        torch.testing.assert_close(
            tangent, torch.tensor(2.0 ** np.broadcast_to(e_ref, (2, 3))).to(x.dtype)
        )
        gradient = torch.func.grad(lambda z: mapped(z, exponent).real.sum())(x)
        expected_gradient = 2.0 ** np.broadcast_to(e_ref, (2, 3))
        if in_dims[0] is None:
            expected_gradient = expected_gradient.sum(axis=0)
        torch.testing.assert_close(gradient, torch.tensor(expected_gradient).to(x.dtype))


def test_core_solve_checks_the_returned_subnormal_solution():
    from structax.backends.numpy import NumPy

    core = 1024 * np.eye(16, dtype=np.float32)
    rhs = np.zeros(16, dtype=np.float32)
    solve = NumPy().kernels["_core_solve"]
    # Both solutions round to 2^14 subnormal units. An extra half unit
    # in the exact answer gives a relative backward error of 1/65537.
    for fraction, expected in ((0, True), (0.5, False)):
        rhs[0] = np.ldexp(2**14 + fraction, -139)
        value, valid = solve(core, rhs)
        assert value[0] == 2**-135
        assert bool(valid) is expected


def test_core_and_public_lu_use_the_same_hadamard_norm():
    from structax.backends.numpy import NumPy

    # ‖H‖₂ = 4 max|Hᵢⱼ|. A half-unit rounding error gives η = 1/(4m + 1)
    # for an answer of m subnormal units. The two cases straddle the cutoff.
    core = 1024 * la.hadamard(16, dtype=np.float32)
    solve = NumPy().kernels["_core_solve"]
    with stx.use_backend("numpy"):
        for m, expected in ((16384, False), (20480, True)):
            rhs = np.full(16, np.ldexp(m + 0.5, -139), np.float32)
            value, valid = solve(core, rhs)
            assert value[0] == np.ldexp(float(m), -149)
            assert not np.any(value[1:])
            assert bool(valid) is expected
            checked = stx.results(stx.solve(stx.dense(core), rhs))
            assert checked.status == (Status.OK if expected else Status.UNRESOLVED)
            np.testing.assert_allclose(checked.diagnostics.backward_error, 1 / (4 * m + 1))


@pytest.mark.usefixtures("jax_x64_disabled")
def test_jax_composite_routines_use_physical_precision():

    from structax.backends.jax import JAX

    rng = np.random.default_rng(20)
    core = rng.normal(size=(4, 4)) + 3 * np.eye(4)
    rhs = rng.normal(size=4)
    value, valid = JAX().kernels["_core_solve"](core, rhs)
    assert value.dtype == np.dtype("float32")
    assert valid
    np.testing.assert_allclose(value, np.linalg.solve(core, rhs), rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_native_and_traced_residuals_promote_integers_and_preserve_columns(backend, dtype):
    from structax.backends.accuracy import Accuracy
    from structax.backends.operations import Operations

    b = backend.array(np.array([[3, 0, 0], [4, 0, 1]], dtype=dtype))
    ax = backend.array(np.array([[3, 0, 0], [4, 0, -1]], dtype=dtype))
    driver = backend_of(b)
    native = Accuracy(Operations(driver.kernels), canonical_dtype, lambda: driver.default_dtype)
    direct = native.backward_error(ax, b, b, None)
    traced = backward_error(ax, b, b, None)
    assert native.tolerance(2, b.dtype) == tolerance(2, b.dtype)
    assert canonical_dtype(direct) == canonical_dtype(traced)
    for value in (direct, traced):
        np.testing.assert_array_equal(_reference_array(value), [0, 0, 1])
    large = native.backward_error(ax, b, b, 2.0)
    small = native.backward_error(ax, b, b, 1.0)
    np.testing.assert_allclose(_reference_array(large), [0, 0, 2 / 3])
    np.testing.assert_array_equal(_reference_array(small), [0, 0, 1])


@pytest.mark.parametrize("transfer", ["identity", "diagonal", "dense"])
def test_affine_prefix_transports_nonzero_state_once(monkeypatch, transfer):
    from structax.backends import scans

    monkeypatch.setattr(scans, "use_parallel_scan", lambda n, array: True)
    prefix = jax.lax.associative_scan
    calls = []

    def count(*args):
        calls.append(1)
        return prefix(*args)

    monkeypatch.setattr(jax.lax, "associative_scan", count)
    state = jnp.array([[2.0], [-1.0]])
    rows = jnp.arange(12.0).reshape(6, 2, 1)
    matrices = jnp.tile(jnp.array([[0.5, 0.25], [0.0, 0.5]]), (6, 1, 1))
    extra = {"identity": (), "diagonal": (matrices[:, :, 0],), "dense": (matrices,)}[transfer]

    def fallback(step, initial, *arrays):
        return initial, jnp.zeros_like(rows), jnp.ones(6, dtype=jnp.int32)

    def run(initial):
        return scans.jax_affine_scan(
            fallback,
            None,
            initial,
            rows,
            *extra,
            block_sources=True,
            dense_transfers=transfer == "dense",
        )

    def reference(initial):
        history = []
        for i in range(6):
            history.append(initial)
            if transfer == "dense":
                initial = matrices[i] @ initial
            elif transfer == "diagonal":
                initial = matrices[i, :, 0, None] * initial
            initial = initial + rows[i]
        return initial, jnp.stack(history)

    ends, outputs, status = run(state)
    assert len(calls) == 1
    np.testing.assert_array_equal(status, 0)
    end, history = reference(state)
    np.testing.assert_allclose(ends, end)
    np.testing.assert_allclose(outputs, history)

    def gradient(fn):
        return jax.jit(jax.grad(lambda x: jnp.sum(fn(x)[1])))(state)

    np.testing.assert_allclose(gradient(run), gradient(reference))


@pytest.mark.torch
@pytest.mark.parametrize("complex_values", [False, True])
def test_torch_core_reuses_checked_factor_for_solve_and_derivatives(monkeypatch, complex_values):
    torch = pytest.importorskip("torch")
    matrix = torch.tensor([[1.0, 2.0], [4.0, 3.0]], dtype=torch.float64)
    if complex_values:
        matrix = matrix + 0.25j
    source = torch.tensor([[0.5], [2.0]], dtype=matrix.dtype)
    from structax.backends.torch import Torch

    expected = torch.linalg.solve
    calls = []
    factor = torch.linalg.lu_factor_ex

    def record(*args, **kwargs):
        calls.append(1)
        return factor(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("the checked LU was discarded")

    monkeypatch.setattr(torch.linalg, "lu_factor_ex", record)
    monkeypatch.setattr(torch.linalg, "solve", forbidden)
    solve = Torch().kernels["_core_solve"]
    args = (matrix, source)
    directions = (torch.ones_like(matrix), source * 0.5)

    def checked(a, b):
        return solve(a, b)[0]

    actual = torch.func.jvp(checked, args, directions)
    assert len(calls) == 1
    torch.testing.assert_close(actual, torch.func.jvp(expected, args, directions))
    value, vjp = torch.func.vjp(checked, *args)
    torch.testing.assert_close(vjp(value), torch.func.vjp(expected, *args)[1](value))
    assert len(calls) == 2


def test_square_root_divided_difference_rejects_a_zero_eigenspace_without_dividing():
    from types import SimpleNamespace

    from structax.calculus.differentials import divided_differences

    values = ir.Value((2,), np.dtype("float64"))
    with stx.use_backend("numpy"), ir.Builder((values,)) as trace:
        roots = k.sqrt(values)
        slopes = divided_differences(
            SimpleNamespace(name="sqrtm"), values, roots, values[0], roots[0]
        )
        program = trace.finish(slopes)
    with np.errstate(divide="raise", invalid="raise"):

        def evaluate(first):
            data = np.array([first, 4.0])
            return ir.run(program, (data,), backend_of(data))[0]

        valid = evaluate(1.0)
        failed = evaluate(0.0)
    assert valid.status == Status.OK and failed.status == Status.UNRESOLVED
    np.testing.assert_allclose(valid.value, [0.5, 1 / 3], rtol=1e-14)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_prefix_sum_keeps_precision_and_has_linear_cost(backend, dtype):
    data = np.arange(1, 13, dtype=dtype).reshape(6, 2)
    with stx.use_backend(backend.name):
        slot = ir.Value(data.shape, data.dtype)
        with ir.Builder((slot,)) as trace:
            program = trace.finish(k.prefix_sum(slot))
        value = k.prefix_sum(backend.array(data))
    assert int(program.work.flops) == data.size
    assert canonical_dtype(value) == data.dtype
    np.testing.assert_array_equal(np.asarray(value), np.cumsum(data, axis=0))
