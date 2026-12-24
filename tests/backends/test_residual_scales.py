"""An accepted solve satisfies its tolerance when the rows of a column differ widely in scale."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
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
