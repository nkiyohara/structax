"""An accepted solve satisfies its tolerance when the rows of a column differ widely in scale."""

from fractions import Fraction
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax import checks
from structax import kernels as k
from structax.checks import backward_error_metrics, within_tolerance
from structax.methods import (
    CG,
    GMRES,
    LSMR,
    MINRES,
    BiCGSTAB,
    BlockCG,
    BlockGMRES,
    Chebyshev,
    FlexibleCG,
    FlexibleGMRES,
)
from structax.result import Status

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)
OK, FAILED = int(Status.OK), int(Status.NOT_CONVERGED)


def _squares(values):
    parts = (p for v in np.ravel(values) for p in (float(np.real(v)), float(np.imag(v))))
    return sum((Fraction(p) ** 2 for p in parts), Fraction(0))


def _residual_squares(diagonal, x, b):
    """Exact ‖b − D x‖² of stored numbers, without any floating-point operation."""
    total = Fraction(0)
    for d, u, v in zip(diagonal, x, b, strict=True):
        for part in (np.real, np.imag):
            total += (Fraction(float(part(v))) - Fraction(float(d)) * Fraction(float(part(u)))) ** 2
    return total


def _refined(backend, b, atol, **options):
    a = stx.dense(backend.array(np.eye(len(b))), stx.positive_definite)
    method = stx.methods.IterativeRefinement(
        factor_dtype="float32", residual_dtype="float64", rtol=0.0, atol=atol, corrections=1
    )
    return stx.results(stx.solve(a, backend.array(b), method=method), **options)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("atol,expected", [(2.0**-1010, FAILED), (2.0**-999, OK)])
def test_refinement_keeps_a_small_row_beside_a_large_one(backend, verify, atol, expected):
    b = np.array([2.0**110, 2.0**-1000])
    # The float32 factor rounds the second row to zero, so x = (2¹¹⁰, 0).
    exact = _residual_squares((1, 1), (2.0**110, 0.0), b)
    assert (exact <= Fraction(atol) ** 2) is (expected == OK)
    answer = _refined(backend, b, atol, verify_residuals=verify)
    assert int(answer.status) == expected
    if verify:
        np.testing.assert_allclose(
            to_host_array(answer.diagnostics.residual_norm), 2.0**-1000, rtol=1e-15
        )


def test_refinement_columns_fail_independently(backend):
    b = np.array([[1.0, 2.0**110, 0.0], [2.0, 2.0**-1000, 0.0]])
    answer = _refined(backend, b, 2.0**-1010)
    np.testing.assert_array_equal(to_host_array(answer.status), [OK, FAILED, OK])
    value = to_host_array(answer.value)
    np.testing.assert_array_equal(value[:, [0, 2]], b[:, [0, 2]])
    assert np.isnan(value[:, 1]).all()


def test_recover_replaces_only_the_unconverged_column(backend):
    b = np.array([[1.0, 2.0**110], [2.0, 2.0**-1000]])
    answer = _refined(backend, b, 2.0**-1010)
    fallback = _refined(backend, np.full((2, 2), 7.0), 2.0**-1010)
    value = to_host_array(stx.recover(answer, fallback).value)
    np.testing.assert_array_equal(value, [[1.0, 7.0], [2.0, 7.0]])


SOLVERS = {
    "cg": lambda **o: CG(**o),
    "minres": lambda **o: MINRES(**o),
    "gmres": lambda **o: GMRES(**o),
    "lsmr": lambda **o: LSMR(**o),
    "bicgstab": lambda **o: BiCGSTAB(**o),
    "chebyshev": lambda **o: Chebyshev(interval=(1.0, 2.0), **o),
    "flexible_cg": lambda **o: FlexibleCG(**o),
    "flexible_gmres": lambda **o: FlexibleGMRES(**o),
    "block_cg": lambda **o: BlockCG(**o),
    "block_gmres": lambda **o: BlockGMRES(**o),
}


def _iterate(backend, solver, b, diagonal=(1.0, 2.0), **options):
    dtype = np.asarray(b).dtype
    a = stx.dense(backend.array(np.diag(np.asarray(diagonal, dtype=dtype))), stx.positive_definite)
    options = dict(rtol=0.0, max_iterations=1, preconditioner=None) | options
    verify = options.pop("verify_residuals", False)
    method = SOLVERS[solver](**options)
    query = stx.lstsq if solver == "lsmr" else stx.solve
    return stx.results(query(a, backend.array(b), method=method), verify_residuals=verify)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("solver", SOLVERS)
def test_iteration_does_not_accept_a_vanished_row(backend, solver, verify):
    # Dividing by 10²⁵ removes the second row and the tolerance from float32.
    b = np.array([1e25, 1e-22], dtype=np.float32)
    answer = _iterate(backend, solver, b, atol=1e-24, verify_residuals=verify)
    assert int(answer.status) != OK
    if solver in ("cg", "minres", "gmres", "lsmr"):
        assert int(answer.status) == FAILED
        assert int(answer.diagnostics.iterations) == 1


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("solver", ["cg", "minres", "gmres", "lsmr"])
def test_iteration_columns_are_judged_at_their_own_scales(backend, solver, dtype):
    info = np.finfo(dtype)
    large, small = 2.0 ** (info.maxexp * 2 // 3), 2.0 ** (-info.maxexp * 2 // 3)
    b = np.array([[3, large, 0, large], [0, small, 0, 0]], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        b = b * dtype(1j)
    answer = _iterate(backend, solver, b, atol=small / 8)
    np.testing.assert_array_equal(to_host_array(answer.status), [OK, FAILED, OK, OK])
    value = to_host_array(answer.value)
    assert value.dtype == dtype
    for j in (0, 2, 3):
        assert _residual_squares((1, 2), value[:, j], b[:, j]) <= Fraction(small / 8) ** 2
    # The same rows pass once the tolerance exceeds the exact residual.
    accepted = _iterate(backend, solver, b, atol=4 * small)
    np.testing.assert_array_equal(to_host_array(accepted.status), OK)
    value = to_host_array(accepted.value)
    assert _residual_squares((1, 2), value[:, 1], b[:, 1]) <= Fraction(4 * small) ** 2


@pytest.mark.parametrize("solver", ["cg", "minres", "gmres"])
def test_native_convergence_flag_agrees_with_the_status(backend, solver):
    kernel = dict(cg=k.conjugate_gradient, minres=k.minres, gmres=k.gmres)[solver]
    options = dict(precondition=None, rtol=0.0, atol=1e-24, max_iterations=1)
    if solver == "gmres":
        options["restart"] = 1
    b = backend.array(np.array([[1e25, 1.0], [1e-22, 0.0]], dtype=np.float32))
    result = kernel(lambda v: v, b, **options)
    np.testing.assert_array_equal(to_host_array(result.iterations), [1, 1])
    np.testing.assert_array_equal(to_host_array(result.converged), [False, True])


@pytest.mark.parametrize("solver", ["gmres", "bicgstab", "flexible_cg", "lsmr"])
def test_warm_start_is_judged_on_the_original_equation(backend, solver):
    b = np.array([1e25, 1e-22], dtype=np.float32)
    guess = backend.array(np.array([1e25, 0.0], dtype=np.float32))
    for atol, expected in ((1e-24, FAILED), (1e-21, OK)):
        answer = _iterate(backend, solver, b, atol=atol, x0=guess, max_iterations=0)
        assert int(answer.status) == expected


@pytest.mark.parametrize("verify", [True, False])
def test_stationarity_does_not_accept_an_underflowed_normal_residual(backend, verify):
    # Aᴴ b = 10⁻⁵⁰ is zero in float32, but x = 0 is not a least-squares solution.
    b = np.array([1e-25, 0.0], dtype=np.float32)
    answer = _iterate(
        backend, "lsmr", b, (1e-25, 2e-25), rtol=1e-3, atol=0.0, max_iterations=0,
        verify_residuals=verify,
    )  # fmt: skip
    assert int(answer.status) == FAILED
    solved = _iterate(
        backend, "lsmr", b, (1e-25, 2e-25), rtol=1e-3, atol=0.0, max_iterations=4,
        verify_residuals=verify,
    )  # fmt: skip
    assert int(solved.status) == OK
    np.testing.assert_allclose(to_host_array(solved.value), [1, 0], atol=2e-3)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_tolerance_matches_exact_arithmetic_at_every_scale(backend, dtype):
    info = np.finfo(dtype)
    big, tiny = float(info.max), float(info.tiny)
    middle = 2.0 ** (info.maxexp // 4)
    pairs = [
        ([middle, 4 * tiny], [middle, 0]),  # the large rows cancel exactly
        ([middle, 4 * tiny], [middle, 4 * tiny]),  # everything cancels
        ([big, 1], [-big, 1]),  # the difference overflows
        ([big, 4 * tiny], [big, 0]),
        ([0, 0], [0, 0]),
        ([0, 0], [4 * tiny, 0]),
        ([1.25 * tiny, 0], [tiny, 0]),  # normal operands, subnormal difference
        ([0, middle], [4 * tiny, middle]),
    ]
    b, ax = (np.array(rows, dtype=dtype).T for rows in zip(*pairs, strict=True))
    if np.issubdtype(dtype, np.complexfloating):
        b, ax = b.conj() * dtype(1j), ax.conj() * dtype(1j)
    exact = [_squares_of_difference(b[:, j], ax[:, j]) for j in range(b.shape[1])]
    tolerances = [
        (0.0, 0.0),
        (0.0, tiny / 8),
        (0.0, 2 * tiny),
        (0.0, 8 * tiny),
        (0.0, big),
        (1e-3, 0.0),
        (1e-300, 0.0),
        (3.0, 0.0),
        (float(info.eps), 8 * tiny),
    ]
    with stx.use_backend(backend.name):
        for rtol, atol in tolerances:
            expected = [_accepts(r, _squares(b[:, j]), rtol, atol) for j, r in enumerate(exact)]
            got = within_tolerance(backend.array(ax), backend.array(b), rtol, atol)
            np.testing.assert_array_equal(to_host_array(got), expected, err_msg=str((rtol, atol)))


def _squares_of_difference(b, ax):
    return _residual_squares(np.ones(len(b)), ax, b)


def _accepts(residual, rhs, rtol, atol):
    """√residual ≤ rtol √rhs + atol for exact squares, decided by integer arithmetic."""
    rtol, atol = Fraction(rtol), Fraction(atol)
    rest = residual - rtol**2 * rhs - atol**2
    return rest <= 0 or rest**2 <= 4 * rtol**2 * atol**2 * rhs


def test_norms_keep_their_own_exponents(backend):
    b = backend.array(np.array([[2.0**1000, 0.0], [3 * 2.0**-1000, 0.0]]))
    ax = backend.array(np.array([[2.0**1000, 0.0], [0.0, 0.0]]))
    with stx.use_backend(backend.name):
        error, residual, rhs = map(to_host_array, backward_error_metrics(ax, ax, b, None))
    np.testing.assert_array_equal(residual, [3 * 2.0**-1000, 0])
    np.testing.assert_array_equal(rhs, [2.0**1000, 0])
    np.testing.assert_array_equal(error, [0, 0])


def _solution(a, b, solver, atol):
    matrix = stx.dense(a, stx.positive_definite)
    options = dict(rtol=0.0, atol=atol, max_iterations=4, preconditioner=None)
    return stx.results(stx.solve(matrix, b, method=SOLVERS[solver](**options)))


@pytest.mark.parametrize("solver", ["cg", "gmres", "minres"])
def test_derivatives_beside_a_rejected_column_stay_finite(autodiff_backend, solver):
    backend = autodiff_backend
    a = backend.array(2 * np.eye(2))
    # Column 1 cannot converge, because its second row vanishes when divided by 2⁷⁰⁰.
    b = np.array([[1.0, 2.0**700], [0.0, 2.0**-700]])
    direction = np.array([[1.0, 1.0], [0.0, 0.0]])
    b, start, direction = map(backend.array, (b, np.eye(2), direction))
    atol = 2.0**-710

    def loss(b):
        kept = stx.recover(_solution(a, b, solver, atol), _solution(a, start, solver, atol))
        return kept.value[0].sum()

    if backend.name == "jax":
        value, gradient = jax.jit(jax.value_and_grad(loss))(b)
        _, tangent = jax.jvp(loss, (b,), (direction,))
    else:
        import torch

        gradient, value = torch.func.grad_and_value(loss)(b)
        _, tangent = torch.func.jvp(loss, (b,), (direction,))
    assert float(value) == 0.5 and float(tangent) == 0.5
    np.testing.assert_array_equal(to_host_array(gradient), [[0.5, 0], [0, 0]])


def test_residual_norm_gradient_crosses_scales(autodiff_backend):
    backend = autodiff_backend
    ax = np.array([[2.0**110], [0.0]])
    b = np.array([[2.0**110], [2.0**-300]])

    def norm(b, ax):
        return backward_error_metrics(ax, ax, b, None)[1].sum()

    with stx.use_backend(backend.name):
        if backend.name == "jax":
            gradient = jax.jit(jax.grad(norm))(jnp.asarray(b), jnp.asarray(ax))
        else:
            import torch

            gradient = torch.func.grad(norm)(backend.array(b), backend.array(ax))
    np.testing.assert_allclose(to_host_array(gradient), [[0], [1]], atol=1e-15)


@pytest.mark.torch
@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
@pytest.mark.parametrize("solver", ["cg", "minres", "gmres", "lsmr"])
@pytest.mark.parametrize("vector", [False, True])
def test_compiled_graph_rejects_a_vanished_row(solver, compiler, vector):
    torch = pytest.importorskip("torch")
    method = SOLVERS[solver](rtol=0.0, atol=1e-24, max_iterations=1, preconditioner=None)

    @stx.compute
    def solve(a, b):
        matrix = stx.dense(a, stx.positive_definite)
        query = stx.lstsq if solver == "lsmr" else stx.solve
        return query(matrix, b, method=method)

    a = torch.eye(2)
    b = torch.tensor([[1e25, 3.0], [1e-22, 0.0]])
    compiled = torch.compile(solve, fullgraph=True, isolate_recompiles=True, backend=compiler)
    try:
        value = compiled(a, b[:, 0] if vector else b)
    finally:
        torch._dynamo.reset()
    assert torch.isnan(value if vector else value[:, 0]).all()
    if not vector:
        torch.testing.assert_close(value[:, 1], b[:, 1])


def _answer(backend, query, matrix, b, dtype, **options):
    """The value and the status, from a compiled function on JAX."""

    def run(matrix, b):
        result = stx.results(query(matrix, b), **options)
        return result.value, result.status

    if backend.name == "jax":
        run = jax.jit(run)
    value, status = run(*(backend.array(np.asarray(v, dtype)) for v in (matrix, b)))
    return to_host_array(value), int(to_host_array(status))


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize(
    ("matrix", "b", "atol"),
    [
        # ‖Aᴴ b‖ is 1e-22, from a row that vanishes when b is divided by its largest entry.
        ([[0.0], [1.0]], [1e25, 1e-22], 1e-24),
        # Both rows of the scaled residual survive, but not their product with A.
        ([[0.0], [2.0**-80]], [2.0**100, 1.0], 2.0**-90),
    ],
)
def test_least_squares_keeps_a_small_informative_row(backend, matrix, b, atol, verify):
    method = stx.methods.LSMR(rtol=0.0, atol=atol, max_iterations=1, preconditioner=None)
    value, status = _answer(
        backend,
        lambda a, b: stx.lstsq(stx.dense(a), b, method=method),
        matrix,
        b,
        np.float32,
        verify_residuals=verify,
    )
    assert status == Status.NOT_CONVERGED
    assert np.isnan(value).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stationarity_against_exact_products(backend, dtype):
    """Accept a minimizer exactly, and nothing whose product is above the tolerance."""
    info = np.finfo(dtype)
    top, low = 2.0 ** (info.maxexp - 28), 2.0 ** (info.minexp + 50)
    a = backend.array(np.array([[0.0], [1.0]], dtype))
    b = backend.array(np.array([top, low], dtype))
    for x, expected in ((low, True), (low / 2, False), (0.0, False)):
        x = backend.array(np.array([x], dtype))
        image = a @ x
        residual = checks.residual(image, b)
        normal = checks.combine(residual, [a.T @ vector for _, vector in residual.parts])
        holds = checks.least_squares_converged(image, normal, x, b, 0.0, low / 8, residual=residual)
        assert bool(to_host_array(holds)) is expected


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_row_at_the_overflow_limit_keeps_a_normal_one(backend, dtype, verify):
    """Halving the smallest normal numbers would flush them to zero on XLA."""
    info = np.finfo(dtype)
    top, tiny = 2.0 ** (info.maxexp - 1), 2.0**info.minexp
    method = stx.methods.CG(rtol=0.0, atol=tiny, max_iterations=1, preconditioner=None)
    value, status = _answer(
        backend,
        lambda d, b: stx.solve(stx.diag(d, stx.positive_definite), b, method=method),
        [1.0, 2.0],
        [top, 1.5 * tiny],
        dtype,
        verify_residuals=verify,
    )
    assert status == Status.NOT_CONVERGED
    assert np.isnan(value).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_each_row_has_its_own_offset(backend, dtype):
    """Neighbors at the bottom of the range differ by a subnormal beside any other row."""
    info = np.finfo(dtype)
    tiny = 2.0**info.minexp
    difference = tiny / 2
    for top in (1.0, 2.0 ** (info.maxexp - 1)):
        b = backend.array(np.array([top, 1.5 * tiny], dtype))
        image = backend.array(np.array([top, tiny], dtype))
        within = checks.within_tolerance
        for atol, expected in ((difference, True), (difference * 0.75, False)):
            run = partial(within, rtol=0.0, atol=atol)
            run = jax.jit(run) if backend.name == "jax" else run
            assert bool(to_host_array(run(image, b))) is expected


def test_an_infinite_bound_admits_nothing(backend):
    """A product that overflows is no tolerance. Finite factors with a huge product are."""
    one, huge, inf = (backend.array(np.float32(v)) for v in (1.0, 2.0**127, np.inf))
    norm = 0, one
    assert not to_host_array(checks.at_most(norm, (1e-3, inf, norm)))
    assert not to_host_array(checks.at_most(norm, (1.0, norm), (inf,)))
    assert to_host_array(checks.at_most((250, one), (huge, huge, norm)))
    assert not to_host_array(checks.at_most((260, one), (huge, huge, norm)))


def test_a_python_float_keeps_its_precision_beside_an_array(backend):
    x = backend.array(np.array([1.0, 2.0**1000]))
    np.testing.assert_array_equal(to_host_array(k.mul(x, 0.1)), [0.1, 0.1 * 2.0**1000])
    np.testing.assert_array_equal(to_host_array(k.le(x, 2.0**999)), [True, False])
    np.testing.assert_array_equal(to_host_array(k.maximum(x, 2.0**1001)), [2.0**1001] * 2)


def test_a_ratio_of_lengths_outside_the_range(backend):
    x = backend.array(np.full((16, 2), 2.0**127, np.float32))
    y = backend.array(np.array([[2.0**-100, 0.0]], np.float32))
    power, length = checks.quotient(x, y)
    ratio = np.ldexp(np.asarray(to_host_array(length), np.float64), to_host_array(power))
    np.testing.assert_array_equal(ratio, [2.0**229, 0.0])


def _tall(scale):
    rng = np.random.default_rng(0)
    base = rng.uniform(0.4, 1, (16, 2))
    b = rng.normal(size=16) + base @ np.array([1.0, -2.0])
    return (base * scale).astype(np.float32), b.astype(np.float32)


@pytest.mark.parametrize("verify", [True, False])
def test_an_overflowing_witness_accepts_no_iterate(backend, verify):
    """‖A w‖ exceeds float32 here, and one step leaves the solution far from the minimizer."""
    matrix, b = _tall(2.0**126.25)
    method = stx.methods.LSMR(
        rtol=1e-3, atol=0.0, max_iterations=1, x0=backend.array(np.zeros(2, np.float32))
    )
    _, status = _answer(
        backend,
        lambda a, b: stx.lstsq(stx.dense(a), b, method=method),
        matrix,
        b,
        np.float32,
        verify_residuals=verify,
    )
    assert status == Status.NOT_CONVERGED


@pytest.mark.parametrize("scale", [2.0**-100, 1.0, 2.0**100])
@pytest.mark.parametrize("iterative", [True, False])
def test_least_squares_converges_at_every_matrix_scale(backend, scale, iterative):
    matrix, b = _tall(scale)
    method = stx.methods.LSMR(rtol=1e-5, atol=0.0, max_iterations=20) if iterative else None
    value, status = _answer(
        backend, lambda a, b: stx.lstsq(stx.dense(a), b, method=method), matrix, b, np.float32
    )
    assert status == Status.OK
    exact = np.linalg.lstsq(matrix.astype(float), b.astype(float), rcond=None)[0]
    np.testing.assert_allclose(value, exact, rtol=1e-3)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize(
    ("matrix", "b", "options", "expected"),
    [
        # The product of the tiny row with the large entry of A is 2, or 32 atol.
        (
            [[0.0], [2.0**127]],
            [2.0**56, 2.0**-126],
            dict(rtol=0.0, atol=2.0**-4, preconditioner=None),
            Status.NOT_CONVERGED,
        ),
        # Zero is the exact minimizer. No small row of b meets a nonzero entry of A.
        ([[0.0], [0.0], [1.0]], [1.0, 2.0**-40, 0.0], {}, Status.OK),
        ([[0.0], [0.0], [0.0], [1.0]], [1.0, 2.0**-40, 2.0**-80, 0.0], {}, Status.OK),
        # The products with a large and a small row cancel exactly.
        ([[1.0], [2.0**80]], [1.0, -(2.0**-80)], {}, Status.OK),
    ],
)
def test_the_adjoint_decides_which_small_rows_matter(backend, matrix, b, options, expected, verify):
    method = stx.methods.LSMR(max_iterations=1, **options)
    value, status = _answer(
        backend,
        lambda a, b: stx.lstsq(stx.dense(a), b, method=method),
        matrix,
        b,
        np.float32,
        verify_residuals=verify,
    )
    assert status == expected
    np.testing.assert_array_equal(value, [0.0 if expected == Status.OK else np.nan])


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("position", ["top", "middle"])
@pytest.mark.parametrize("swap", [False, True])
def test_each_part_of_a_complex_entry_has_its_own_offset(backend, dtype, position, swap, verify):
    """A large real part would flush a normal imaginary part to zero on XLA, or the reverse."""
    info = np.finfo(dtype)
    tiny = 2.0**info.minexp
    parts = 2.0 ** (info.maxexp - 1 if position == "top" else info.maxexp // 3), 1.5 * tiny
    entry = complex(*(parts[::-1] if swap else parts))
    method = stx.methods.CG(rtol=0.0, atol=tiny, max_iterations=1, preconditioner=None)
    value, status = _answer(
        backend,
        lambda d, b: stx.solve(stx.diag(d, stx.positive_definite), b, method=method),
        np.array([1.0, 2.0], dtype),
        np.array([entry, 0], dtype),
        dtype,
        verify_residuals=verify,
    )
    small = value[0].real if swap else value[0].imag
    assert status == Status.NOT_CONVERGED or small == 1.5 * tiny


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_no_stationary_point_is_certified_against_exact_products(backend, dtype):
    """Random entries across the whole range. Only a bound that holds may be accepted."""
    rng = np.random.default_rng(205)
    info = np.finfo(dtype)

    def entries(shape):
        # XLA reads a subnormal input as zero.
        low = rng.integers(info.minexp + 1, info.maxexp - 1)
        high = rng.integers(low, info.maxexp - 1, endpoint=True)
        x = np.ldexp(
            rng.choice([-0.75, -0.5, 0.5, 0.625], shape), rng.integers(low, high + 1, shape)
        )
        return np.where(rng.random(shape) < 0.3, 0, x)

    def draw(shape):
        x = entries(shape)
        return (x + 1j * entries(shape) if info.dtype != dtype else x).astype(dtype)

    def exact(x):
        return Fraction(float(x.real)), Fraction(float(x.imag))

    accepted = rejected = 0
    for trial in range(180):
        a, b = draw((3, 1)), draw(3)
        if trial % 3 == 0:
            a[rng.random(3) < 0.6] = 0
        if trial % 3 == 1:
            # Pair small rows of b with large entries of A. Only then do they decide.
            powers = np.frexp(np.maximum(abs(b.real), abs(b.imag)))[1]
            target = np.clip(rng.integers(-60, 60) - powers, info.minexp + 1, info.maxexp - 2)
            a = (np.ldexp(rng.choice([0, 0.5, 0.75], 3), target)[:, None]).astype(dtype)
        square = [Fraction(0), Fraction(0)]
        for (p, q), (r, s) in zip(map(exact, a[:, 0]), map(exact, b), strict=True):
            square[0] += p * r + q * s
            square[1] += p * s - q * r
        square = square[0] ** 2 + square[1] ** 2
        size = (square.numerator.bit_length() - square.denominator.bit_length()) // 2
        atol = 2.0 ** np.clip(size + rng.choice([-3, 3]), info.minexp - info.nmant, info.maxexp - 2)
        with np.errstate(all="ignore"):
            matrix, rhs = backend.array(a), backend.array(b)
            residual = checks.residual(rhs * 0, rhs)
            adjoint = backend.array(a.conj().T)
            normal = checks.combine(residual, [adjoint @ v for _, v in residual.parts])
            holds = checks.least_squares_converged(
                rhs * 0, normal, matrix[0] * 0, rhs, 0.0, float(atol), residual=residual
            )
        # The other way to be accepted is a small residual.
        compatible = sum(Fraction(float(v)) ** 2 for v in (*b.real, *b.imag)) <= Fraction(atol) ** 2
        if to_host_array(holds):
            accepted += 1
            assert compatible or square <= Fraction(atol) ** 2 * Fraction(1001, 1000)
        else:
            rejected += 1
    assert accepted > 20 and rejected > 20


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("k", [63, 64, 65, 70, 85])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
def test_a_coordinate_survives_the_cancellation_of_a_larger_one(backend, dtype, k, verify):
    """Aᴴ b is (0, 32 atol). Its first coordinate cancels between the two parts of b, and the
    second is further below it than the range of the dtype."""
    unit = 1 if np.finfo(dtype).dtype == dtype else 1j
    single = np.finfo(dtype).bits == 32
    top, last, gap = (60, -110, k) if single else (500, -600, k + 448)
    small = 2.0 ** (top - gap)
    matrix = [[1, 0], [-(2.0**gap), 2.0 ** (last - top + gap)], [0, 1]]
    atol = 2.0 ** (last - 5)
    method = stx.methods.LSMR(rtol=0.0, atol=atol, max_iterations=1, preconditioner=None)
    _, status = _answer(
        backend,
        lambda a, b: stx.lstsq(stx.dense(a), b, method=method),
        np.array(matrix, dtype),
        np.array([unit * 2.0**top, unit * small, 0], dtype),
        dtype,
        verify_residuals=verify,
    )
    assert status == Status.NOT_CONVERGED
