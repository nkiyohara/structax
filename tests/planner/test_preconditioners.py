import jax
import numpy as np
import pytest
from scipy.linalg import circulant, toeplitz
from support.cases import representative_cases

import structax as stx
from structax.backends import backend_of
from structax.ir import Builder, Value, run
from structax.operators import Circulant, Diagonal, Sum
from structax.planner.preconditioners import chan, choose, jacobi, leading_terms, strang
from structax.rules import default_rules

jax.config.update("jax_enable_x64", True)


@pytest.mark.slow
@pytest.mark.parametrize("n", [1, 5, 6])
@pytest.mark.parametrize("implicit_row", [False, True])
def test_chan_is_the_projection_onto_circulants_in_each_orientation(n, implicit_row):
    column = np.array([5, 2 + 1j, 3 - 5j])[:n]
    row = None if implicit_row else np.array([np.nan, 1j, 4 + 3j, 2j])[:n]
    upper = np.conj(column) if row is None else row
    matrix = toeplitz(np.pad(column, (0, n - len(column))), np.pad(upper, (0, n - len(upper))))
    operator = stx.toeplitz(column, row=row, n=n)
    for a, reference in (
        (operator, matrix),
        (operator.T, matrix.T),
        (operator.H, matrix.conj().T),
        (operator.T.H, matrix.conj()),
    ):
        projection = sum(np.roll(reference, (j, j), axis=(0, 1)) for j in range(n)) / n
        approximation = chan(a)
        assert isinstance(approximation, Circulant)
        np.testing.assert_allclose(approximation.matvec(np.eye(n)), projection, atol=1e-14)


@pytest.mark.parametrize("n", [1, 5, 6])
def test_strang_keeps_the_central_diagonals_and_wraps_them(n):
    column = np.array([6, 3 - 1j, 2j, 1])[:n]
    row = np.array([np.nan, -3j])[:n]
    lower = np.pad(column, (0, n - len(column)))
    upper = np.pad(row, (0, n - len(row)))
    expected = [lower[0]]
    for j in range(1, n):
        if 2 * j == n:
            expected.append(0)
        else:
            expected.append(lower[j] if 2 * j < n else upper[n - j])
    matrix = stx.toeplitz(column, n=n, row=row)
    np.testing.assert_array_equal(strang(matrix).column, expected)
    np.testing.assert_allclose(
        strang(matrix.H).matvec(np.eye(n)), circulant(expected).conj().T, atol=1e-14
    )


def test_chan_traces_a_vector_program_and_preserves_single_precision():
    values = Value((3,), np.dtype("float32"))
    with Builder((values,)) as builder:
        column = chan(stx.toeplitz(values, n=8)).column
        program = builder.finish(column)
    assert all(len(v.shape) <= 1 for step in program.body for v in step.outputs)
    stored = np.array([2, -0.5, 0.25], dtype=np.float32)
    (result,) = run(program, (stored,), backend_of(stored))
    assert result.value.dtype == stored.dtype
    np.testing.assert_allclose(result.value, [2, -7 / 16, 3 / 16, 0, 0, 0, 3 / 16, -7 / 16])


def test_chan_weights_are_finite_when_matrix_order_exceeds_half_precision_range():
    original = stx.toeplitz(np.array([2, 1], dtype=np.float16), n=70_000)
    column = np.asarray(chan(original).column)
    assert column.dtype == np.float16
    np.testing.assert_array_equal(column[[0, 1, -1]], [2, 1, 1])
    assert np.count_nonzero(column) == 3


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (chan, [4, 0.75 + 1.5j, 0, 0.75 - 1.5j]),
        (strang, [4, 1 + 2j, 0, 1 - 2j]),
    ],
)
def test_eager_torch_circulant_factory_preserves_backend_dtype_and_device(factory, expected):
    torch = pytest.importorskip("torch")
    column = torch.tensor([4, 1 + 2j, 0.5j], dtype=torch.complex64, device="cpu")
    matrix = stx.toeplitz(column, n=4)
    with torch.device("meta"):
        result = factory(matrix).column
    assert isinstance(result, torch.Tensor)
    assert result.dtype == column.dtype and result.device == column.device
    torch.testing.assert_close(result, column.new_tensor(expected))


def test_choice_checks_structural_prefixes_and_preserves_weights():
    terms = (
        stx.diag(np.array([1.0, 2.0])),
        stx.dense(np.eye(2)),
        stx.triangular(np.eye(2)),
        stx.identity(2),
    )
    matrix = 2 * terms[0] + terms[1] - terms[2] + terms[3]
    tried = []

    def plans(factory, candidate):
        tried.append(candidate)
        return not isinstance(candidate, Sum) or len(candidate.terms) == 1

    factory, chosen = choose(matrix, plans)
    assert factory is leading_terms and chosen is tried[-1]
    assert [len(x.terms) if isinstance(x, Sum) else 1 for x in tried] == [3, 2, 1]
    for candidate in tried:
        if isinstance(candidate, Sum):
            for term, weight in zip(candidate.terms, candidate.weights, strict=True):
                index = next(i for i, original in enumerate(terms) if type(term) is type(original))
                assert weight == (2, 1, -1, 1)[index]
    tied = stx.dense(np.eye(2)) + stx.dense(2 * np.eye(2))
    assert leading_terms(tied) is None


def test_choice_visits_jacobi_only_when_the_circulant_inverse_does_not_plan():
    data = Value((5,), np.dtype("float64"))
    matrix = stx.toeplitz(data)
    with Builder((data,)) as builder:
        factory, approximation = choose(matrix, lambda factory, a: isinstance(a, Circulant))
        assert factory is chan and isinstance(approximation, Circulant)
        assert not builder.holes
        factory, approximation = choose(matrix, lambda factory, a: isinstance(a, Diagonal))
        assert factory is jacobi
        ((question, entries, _, _),) = builder.holes
        assert question.operator is matrix and approximation.values is entries
        assert choose(matrix, lambda factory, a: False) is None


def test_rectangular_coefficients_offer_no_preconditioner():
    matrix = stx.dense(np.arange(6.0).reshape(3, 2))
    for coefficient in (matrix, matrix + matrix):
        assert (
            choose(coefficient, lambda factory, a: pytest.fail("unexpected inverse on a rectangle"))
            is None
        )


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_cg_skips_a_singular_selection_gram_prefix_and_uses_damped_jacobi(backend):
    array = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    selection = stx.select(array([0]), 2)
    matrix = stx.assume(selection.H @ selection + 0.5 * stx.identity(2), stx.positive_definite)
    query = stx.solve(matrix, array(np.ones(2)), method=stx.CG(rtol=1e-12))
    plan = stx.plan(query, limits=stx.Limits(form=0))
    explanation = plan.explain()
    assert "skipped leading_terms: CG requires positive_definite" in explanation
    assert "preconditioner: Diagonal (jacobi)" in explanation
    iteration = next(step for step in plan._program.body if step.op == "conjugate_gradient")
    action, _, precondition = iteration.inputs
    assert {"gather", "scatter_add"} <= {step.op for step in action.body}
    assert "div" in {step.op for step in precondition.body}
    answer = plan(query, return_result=True)
    assert answer.ok and int(answer.diagnostics.iterations) == 1
    np.testing.assert_allclose(answer.value, [2 / 3, 2], rtol=1e-12)


def test_automatic_chan_and_jacobi_preserve_positive_definiteness_only_when_proved():
    column = np.array([3.0, 0.25])
    rhs = np.arange(1.0, 6.0)
    coefficient = stx.toeplitz(column, stx.positive_definite, n=5)
    query = stx.solve(coefficient, rhs, method=stx.CG(rtol=1e-12))
    plan = stx.plan(query)
    assert "preconditioner: Circulant (chan)" in plan.explain()
    assert plan(query, return_result=True).ok

    coefficient = stx.toeplitz(column, stx.invertible, n=5)
    query = stx.solve(coefficient, rhs, method=stx.GMRES(rtol=1e-12))
    plan = stx.plan(query)
    explanation = plan.explain()
    assert "skipped chan: GMRES requires invertible" in explanation
    assert "skipped jacobi: GMRES requires invertible" in explanation
    assert "no preconditioner" in explanation
    answer = plan(query, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(coefficient.matvec(answer.value), rhs, rtol=1e-12)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_cg_reports_a_nonhermitian_toeplitz_through_its_chan_preconditioner(backend):
    array = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    column = array([3.0, 1.0])
    row = array([3.0, 0.0])
    coefficient = stx.toeplitz(column, stx.positive_definite, row=row, n=3)
    query = stx.solve(coefficient, array([1.0, 1.0, 1.0]), method=stx.CG())
    plan = stx.plan(query)
    assert "preconditioner: Circulant (chan)" in plan.explain()
    assert ("M", stx.hermitian) in plan.verified
    assert ("K", stx.positive_definite) in plan.relied_on
    result = plan(query, return_result=True)
    assert int(result.status) == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value)).all()


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_explicit_chan_factory_runs_in_the_plan_backend(backend):
    cast = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    column = 1 / (1 + np.arange(31, dtype=float)) ** 2
    column[0] += 1
    rhs = np.random.default_rng(2).normal(size=len(column))
    a = stx.toeplitz(cast(column), stx.positive_definite)
    query = stx.solve(a, cast(rhs), method=stx.CG(preconditioner=chan, rtol=1e-12))
    answer = stx.compute(query, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(toeplitz(column), rhs), atol=1e-12)


@pytest.mark.parametrize(
    ("excluded", "description"),
    [
        (("diagonalize_circulant",), "preconditioner: Diagonal (jacobi)"),
        (("diagonalize_circulant", "diagonal_structured"), "no preconditioner"),
    ],
)
def test_auto_falls_back_only_to_structured_diagonals(excluded, description):
    n = 7
    matrix = stx.toeplitz(np.array([6.0, 1.0, 0.5]), stx.positive_definite, n=n)
    rhs = np.arange(1.0, n + 1)
    query = stx.solve(matrix, rhs, method=stx.CG(rtol=1e-12))
    plan = stx.plan(query, rules=default_rules.without(*excluded), limits=stx.Limits(form=n))
    assert description in plan.explain()
    answer = plan(query, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(matrix.matvec(answer.value), rhs, atol=1e-12)


def test_explicit_factory_without_an_inverse_plan_is_refused():
    n = 7
    matrix = stx.toeplitz(np.array([6.0, 1.0, 0.5]), stx.positive_definite, n=n)

    def by_action(a):
        return stx.linear(lambda v: v, a.shape, dtype=a.dtype)

    query = stx.solve(matrix, np.arange(1.0, n + 1), method=stx.CG(preconditioner=by_action))
    with pytest.raises(stx.PlanningError):
        stx.plan(query, limits=stx.Limits(form=n))


@pytest.mark.parametrize(*representative_cases(("implicit_row", [False, True]), ("n", [1, 5, 6])))
def test_chan_is_the_projection_onto_circulants_in_each_orientation_smoke(n, implicit_row):
    test_chan_is_the_projection_onto_circulants_in_each_orientation(n, implicit_row)
