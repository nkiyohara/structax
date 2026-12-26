import numpy as np
import pytest
from scipy.linalg import circulant, toeplitz
from support.cases import representative_cases

import structax as stx
from structax.api import default_rules
from structax.backends import backend_of
from structax.ir import Builder, Value, run
from structax.operators import Circulant, Sum
from structax.preconditioning import block_jacobi_preconditioner
from structax.preconditioning.policy import block_jacobi, chan, prefixes, strang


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


@pytest.mark.torch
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
    tried = tuple(prefixes(matrix))
    assert [len(x.terms) if isinstance(x, Sum) else 1 for x in tried] == [3, 2, 1]
    for candidate in tried:
        if isinstance(candidate, Sum):
            for term, weight in zip(candidate.terms, candidate.weights, strict=True):
                index = next(i for i, original in enumerate(terms) if type(term) is type(original))
                assert weight == (2, 1, -1, 1)[index]
    tied = stx.dense(np.eye(2)) + stx.dense(2 * np.eye(2))
    assert tuple(prefixes(tied)) == ()


def test_preconditioner_trials_keep_only_the_winning_factory_trace():
    matrix = stx.toeplitz(np.array([3.0, 0.2]), stx.positive_definite, n=5)
    query = stx.solve(matrix, np.arange(5.0), method=stx.methods.CG())
    normal = stx.plan(query)
    jacobi = stx.plan(query, rules=default_rules.without("chan"))
    chan_plan = stx.plan(query, rules=default_rules.without("jacobi"))
    assert "preconditioner: Diagonal (jacobi)" in normal.explain()
    assert "preconditioner: Circulant (chan)" in chan_plan.explain()
    assert normal._program.work == jacobi._program.work
    assert [i.op for i in normal._program.body] == [i.op for i in jacobi._program.body]
    for plan in (normal, jacobi, chan_plan):
        x = plan.results(query).unwrap()
        np.testing.assert_allclose(matrix.matvec(x), np.arange(5.0), atol=1e-12)


def test_rectangular_coefficients_offer_no_preconditioner():
    from structax.planner.preconditioners import proposals

    matrix = stx.dense(np.arange(6.0).reshape(3, 2))
    for coefficient in (matrix, matrix + matrix):
        assert not tuple(proposals(None, coefficient, ()))


def test_block_jacobi_declines_incompatible_partitions():
    wide, tall = stx.dense(np.eye(2, 3)), stx.dense(np.eye(3, 2))
    for operator in (
        stx.block_diag(wide, tall),
        stx.block([[wide, None], [None, tall]]),
        stx.block([[tall, stx.dense(np.ones((3, 1)))]]),
        stx.structures.block_banded((np.ones((2, 2, 3)),), (0,), block_shape=(3, 2)),
        stx.structures.block_banded((np.ones((2, 2, 2)),), (1,)),
    ):
        assert operator.shape[0] == operator.shape[1]
        assert block_jacobi(operator) is None
        with pytest.raises(ValueError, match="block Jacobi"):
            block_jacobi_preconditioner(operator)


def test_rectangular_diagonal_blocks_allow_solver_planning():
    a = stx.block_diag(stx.dense(np.eye(2, 3)), stx.dense(np.eye(3, 2)))
    rhs = np.array([1.0, 2.0, 0.0, 0.0, 0.0])
    for query in (stx.solve(a, rhs), stx.trace(stx.inv(a))):
        with pytest.raises(stx.PlanningError):
            stx.plan(query)
    answer = stx.results(stx.solve(a, rhs, method=stx.methods.GMRES()))
    np.testing.assert_allclose(a.matvec(answer.unwrap()), rhs, atol=1e-12)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_cg_skips_a_singular_selection_gram_prefix_and_uses_damped_jacobi(backend):
    array = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    selection = stx.selection(array([0]), 2)
    matrix = stx.assume(selection.H @ selection + 0.5 * stx.identity(2), stx.positive_definite)
    query = stx.solve(matrix, array(np.ones(2)), method=stx.methods.CG(rtol=1e-12))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    explanation = plan.explain()
    assert "skipped leading_terms: CG requires positive_definite" in explanation
    assert "preconditioner: Diagonal (jacobi)" in explanation
    iteration = next(step for step in plan._program.body if step.op == "conjugate_gradient")
    action, _, precondition = iteration.inputs
    assert {"gather", "scatter_add"} <= {step.op for step in action.body}
    assert "div" in {step.op for step in precondition.body}
    answer = plan.results(query)
    assert answer.ok and int(answer.diagnostics.iterations) == 1
    np.testing.assert_allclose(answer.value, [2 / 3, 2], rtol=1e-12)


def test_automatic_chan_and_jacobi_preserve_positive_definiteness_only_when_proved():
    column = np.array([3.0, 0.25])
    rhs = np.arange(1.0, 6.0)
    coefficient = stx.toeplitz(column, stx.positive_definite, n=5)
    query = stx.solve(coefficient, rhs, method=stx.methods.CG(rtol=1e-12))
    plan = stx.plan(query, rules=default_rules.without("jacobi"))
    assert "preconditioner: Circulant (chan)" in plan.explain()
    assert plan.results(query).ok

    coefficient = stx.toeplitz(column, stx.invertible, n=5)
    query = stx.solve(coefficient, rhs, method=stx.methods.GMRES(rtol=1e-12))
    plan = stx.plan(query)
    explanation = plan.explain()
    assert "skipped chan: GMRES requires invertible" in explanation
    assert "skipped jacobi: GMRES requires invertible" in explanation
    assert "no preconditioner" in explanation
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(coefficient.matvec(answer.value), rhs, rtol=1e-12)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_cg_reports_a_nonhermitian_toeplitz_through_its_circulant_preconditioner(backend):
    array = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    column = array([3.0, 1.0])
    row = array([3.0, 0.0])
    coefficient = stx.toeplitz(column, stx.positive_definite, row=row, n=3)
    query = stx.solve(coefficient, array([1.0, 1.0, 1.0]), method=stx.methods.CG())
    plan = stx.plan(query, rules=default_rules.without("jacobi"))
    assert "preconditioner: Circulant (chan)" in plan.explain()
    assert ("M", stx.hermitian) in plan.verified
    assert ("K", stx.positive_definite) in plan.relied_on
    result = plan.results(query)
    assert int(result.status) == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value)).all()


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_explicit_chan_factory_runs_in_the_plan_backend(backend):
    cast = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    column = 1 / (1 + np.arange(31, dtype=float)) ** 2
    column[0] += 1
    rhs = np.random.default_rng(2).normal(size=len(column))
    a = stx.toeplitz(cast(column), stx.positive_definite)
    query = stx.solve(a, cast(rhs), method=stx.methods.CG(preconditioner=chan, rtol=1e-12))
    answer = stx.results(query)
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
    query = stx.solve(matrix, rhs, method=stx.methods.CG(rtol=1e-12))
    plan = stx.plan(
        query, rules=default_rules.without(*excluded), limits=stx.Limits(max_dense_entries=n)
    )
    assert description in plan.explain()
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(matrix.matvec(answer.value), rhs, atol=1e-12)


def test_explicit_factory_without_an_inverse_plan_is_refused():
    n = 7
    matrix = stx.toeplitz(np.array([6.0, 1.0, 0.5]), stx.positive_definite, n=n)

    def by_action(a):
        return stx.linear(lambda v: v, a.shape, dtype=a.dtype)

    query = stx.solve(
        matrix, np.arange(1.0, n + 1), method=stx.methods.CG(preconditioner=by_action)
    )
    with pytest.raises(stx.PlanningError):
        stx.plan(query, limits=stx.Limits(max_dense_entries=n))


@pytest.mark.parametrize(*representative_cases(("implicit_row", [False, True]), ("n", [1, 5, 6])))
def test_chan_is_the_projection_onto_circulants_in_each_orientation_smoke(n, implicit_row):
    test_chan_is_the_projection_onto_circulants_in_each_orientation(n, implicit_row)


def test_the_default_rules_add_exactly_one_proposal_to_the_six_single_structure_ones():
    single = {
        "chan",
        "leading_terms",
        "jacobi",
        "block_jacobi",
        "nearest_kronecker",
        "incomplete_cholesky",
    }
    proposals = [rule.name for rule in default_rules if rule.kind == "preconditioner"]
    without = [
        rule.name
        for rule in default_rules.without("averaged_diagonal")
        if rule.kind == "preconditioner"
    ]
    assert len(proposals) == 7 and set(proposals) == single | {"averaged_diagonal"}
    assert len(without) == 6 and set(without) == single


def _spread(rng, n):
    basis, _ = np.linalg.qr(rng.normal(size=(n, n)))
    matrix = basis * np.logspace(-3, 2, n) @ basis.T
    return (matrix + matrix.T) / 2


@pytest.mark.parametrize("structure", ["kronecker", "kronecker sum", "toeplitz"])
def test_the_averaged_diagonal_preconditions_a_varying_noise_term(structure):
    rng = np.random.default_rng(31)
    if structure == "toeplitz":
        column = np.exp(-np.arange(48) / 8)
        term, matrix = stx.toeplitz(column, stx.positive_definite), toeplitz(column)
        noise = rng.uniform(0.05, 0.15, 48)
    else:
        a, b = _spread(rng, 8), _spread(rng, 6)
        factors = (stx.dense(x, stx.positive_definite) for x in (a, b))
        if structure == "kronecker":
            term, matrix = stx.kron(*factors), np.kron(a, b)
        else:
            term = stx.kron_sum(*factors)
            matrix = np.kron(a, np.eye(6)) + np.kron(np.eye(8), b)
        noise = rng.uniform(0.5, 1.5, 48)
    matrix = matrix + np.diag(noise)
    rhs = rng.normal(size=48)
    query = stx.solve(
        term + stx.diag(noise, stx.positive_definite), rhs, method=stx.methods.CG(rtol=1e-10)
    )
    limits = stx.Limits(max_dense_entries=64)
    others = [
        rule.name
        for rule in default_rules
        if rule.kind == "preconditioner" and rule.name != "averaged_diagonal"
    ]
    averaged = stx.plan(query, rules=default_rules.without(*others), limits=limits)
    assert "preconditioner: Sum (averaged_diagonal)" in averaged.explain()
    plain = stx.plan(
        query, rules=default_rules.without("averaged_diagonal", *others), limits=limits
    )
    assert "no preconditioner" in plain.explain()
    answers = averaged.results(query), plain.results(query)
    for answer in answers:
        assert answer.ok
        np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, rhs), rtol=1e-5, atol=1e-7)
    few, many = (int(answer.diagnostics.iterations) for answer in answers)
    assert few <= 20 and 2 * few < many


def test_the_averaged_diagonal_proposes_only_for_varying_diagonals_of_structured_sums():
    from structax.preconditioning.policy import averaged_diagonal

    toeplitz_term = stx.toeplitz(np.array([3.0, 0.5, 0.1]), stx.positive_definite)
    noise = stx.diag(np.array([1.0, 2.0, 3.0]), stx.positive_definite)
    for refused in (
        toeplitz_term,
        toeplitz_term + stx.identity(3),
        noise + stx.identity(3),
        toeplitz_term + noise + stx.dense(np.eye(3)),
    ):
        assert averaged_diagonal(refused) is None


def test_the_averaged_diagonal_is_definite_only_when_proved():
    """Beside an indefinite product the mean can lose the definiteness of the sum."""
    product = stx.kron(stx.diag(np.array([1.0, -1.0])), stx.dense(np.eye(2)))
    noise = np.array([0.1, 0.1, 1.5, 1.5])
    coefficient = stx.assume(product + stx.diag(noise), stx.positive_definite)
    averaged = np.diag([1.0, 1.0, -1.0, -1.0]) + noise.mean() * np.eye(4)
    assert np.linalg.eigvalsh(averaged).min() < 0
    others = ("jacobi", "leading_terms", "block_jacobi", "nearest_kronecker")
    query = stx.solve(coefficient, np.ones(4), method=stx.methods.CG(rtol=1e-12))
    plan = stx.plan(query, rules=default_rules.without(*others))
    assert "skipped averaged_diagonal: CG requires positive_definite" in plan.explain()
    np.testing.assert_allclose(plan(query), 1 / (np.array([1, 1, -1, -1]) + noise), rtol=1e-10)
