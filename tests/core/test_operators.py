from math import prod
from operator import matmul

import jax
import numpy as np
import pytest

import structax as stx
from structax.backends import backend_of
from structax.ir import Builder, Value, run
from structax.operators import Inverse, Product, Sum, Zero, same
from structax.planner.structure import bind_inputs, input_path, input_slots, separate_inputs
from structax.properties import implied
from structax.queries import LogAbsDet, SLogDet, logabsdet
from structax.rules import closure, factorizations, infer
from structax.rules import forms as factored_forms
from structax.rules.structured import combine_terms, mapped_direct_sum_form
from structax.structures.block_bands import BlockBidiagonal
from structax.structures.displacement import GKOFactor
from structax.structures.hierarchical import HSSULV, HODLRFactor
from structax.structures.sparse_direct import SparseTriangular


def test_product_normalizes_factors_and_checks_dimensions_before_cancellation():
    a = stx.dense(np.ones((2, 3)))
    b = stx.diag(np.arange(3.0))
    c = stx.dense(np.ones((3, 2)))
    assert stx.multi_dot((a,)) is a
    assert same(
        stx.multi_dot((a, stx.identity(3), b @ c)),
        a @ b @ c,
    )
    promised = stx.assume(a @ c, stx.invertible)
    assert stx.multi_dot((promised, a)).factors[0] is promised
    with pytest.raises(ValueError, match="at least one factor"):
        stx.multi_dot(())
    with pytest.raises(ValueError, match="incompatible product"):
        stx.multi_dot((a, stx.identity(2), c))


@pytest.mark.parametrize("kind", ["toeplitz", "circulant", "diagonal", "banded"])
def test_combining_oriented_leaf_terms_preserves_their_stored_coordinates(kind):
    first = np.array([2 + 0.5j, -1j, 1.25, 0.25j])
    second = np.array([3 - 0.25j, 0.75j, -0.5, 1.25j])
    weight = 0.4 + 0.3j
    indices = np.arange(4)
    differences = indices[:, None] - indices
    if kind == "toeplitz":
        a, b = stx.toeplitz(first[:2], n=4), stx.toeplitz(second, row=first[:3])
        below = np.pad(first[:2], (0, 2))
        above = np.pad(first[:3], (0, 1))
        a_dense = np.where(differences >= 0, below[differences], below[-differences].conj())
        b_dense = np.where(differences >= 0, second[differences], above[-differences])
    elif kind == "circulant":
        a, b = stx.circulant(first), stx.circulant(second)
        a_dense, b_dense = first[differences], second[differences]
    elif kind == "banded":
        a, b = stx.banded((first, second[1:]), (0, 1)), stx.banded((second, first[2:]), (0, -2))
        a_dense = np.diag(first) + np.diag(second[1:], 1)
        b_dense = np.diag(second) + np.diag(first[2:], -2)
    else:
        a, b = stx.diag(first), stx.diag(second)
        a_dense, b_dense = np.diag(first), np.diag(second)
    operator = a.T + weight * b.H
    structure, arrays = separate_inputs(operator)
    symbols = tuple(Value(arr.shape, arr.dtype) for arr in arrays)
    rhs = np.arange(1, 5, dtype=np.float64)
    vector = Value(rhs.shape, rhs.dtype)
    with Builder((*symbols, vector)) as builder:
        combined = combine_terms.body(bind_inputs(structure, symbols))
        assert type(combined) is type(a)
        if kind == "toeplitz":
            assert combined.column.shape == (3,) and combined.row.shape == (4,)
        program = builder.finish(combined.matvec(vector))
    (answer,) = run(program, (*arrays, rhs), backend_of(rhs))
    assert answer.status == stx.Status.OK
    np.testing.assert_allclose(answer.value, (a_dense.T + weight * b_dense.conj().T) @ rhs)


@pytest.mark.parametrize("weight", [0.25, 0.25 + 0.5j])
def test_combined_toeplitz_reads_the_dtype_of_a_torch_scalar_weight(weight):
    torch = pytest.importorskip("torch")

    a = stx.toeplitz(torch.tensor([3.0, 1.0j], dtype=torch.complex128))
    b = stx.toeplitz(torch.tensor([2.0, 1.0 - 0.5j], dtype=torch.complex128))
    scalar = torch.tensor(
        weight, dtype=torch.complex128 if isinstance(weight, complex) else torch.float64
    )
    operator = a + scalar * b
    with Builder():
        combined = combine_terms.body(operator)
    assert (combined.row is None) == (not scalar.is_complex())
    vector = torch.tensor([1.0, -2.0j], dtype=torch.complex128)
    torch.testing.assert_close(
        combined.matvec(vector), a.matvec(vector) + scalar * b.matvec(vector)
    )


@pytest.mark.parametrize("kind", ["dense", "diagonal", "weighted_identity"])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize(
    "name", ["solve", "lstsq", "logdet", "slogdet", "logabsdet", "eigvals", "svdvals"]
)
def test_integral_operators_have_inexact_numerical_answers(kind, dtype, name):
    scalar = dtype(2)
    entries = np.array([scalar, scalar])
    if kind == "dense":
        operator = stx.dense(np.diag(entries), stx.positive_definite)
    elif kind == "diagonal":
        operator = stx.diag(entries, stx.positive_definite)
    else:
        operator = stx.assume(scalar * stx.identity(2), stx.positive_definite)
    rhs = np.array([True, False], dtype=dtype)
    if name in ("lstsq", "solve"):
        query = getattr(stx, name)(operator, rhs)
        expected = rhs / float(scalar)
    elif name in ("logdet", "logabsdet", "slogdet"):
        query = (logabsdet if name == "logabsdet" else getattr(stx, name))(operator)
        magnitude = 2 * np.log(float(scalar))
        expected = (1.0, magnitude) if name == "slogdet" else magnitude
    else:
        query = getattr(stx, name)(operator)
        expected = entries
    answer = stx.results(query, limits=stx.Limits(max_dense_entries=4))
    assert answer.ok
    for value in jax.tree.leaves(answer.value):
        assert value.dtype == backend_of(entries).default_dtype
    np.testing.assert_allclose(answer.value, expected)


@pytest.mark.parametrize(
    "build",
    [
        lambda b: stx.dense(b),
        lambda b: stx.diag(b[0]),
        lambda b: stx.triangular(b),
        lambda b: stx.orthonormal(b),
        lambda b: stx.toeplitz(b[0]),
        lambda b: stx.toeplitz(np.ones(2), row=b[0]),
        lambda b: stx.circulant(b[0]),
        lambda b: stx.banded([b[0]], [0]),
        lambda b: stx.low_rank(b),
        lambda b: stx.identity(2, dtype=b.dtype),
        lambda b: stx.linear(lambda x: x, (2, 2), b.dtype),
        lambda b: b[0, 0] * stx.identity(2),
        lambda b: False * stx.identity(2),
        lambda b: True * stx.identity(2),
        lambda b: stx.identity(2) / b[0, 0],
    ],
)
def test_boolean_operator_entries_need_an_explicit_numeric_cast(build):
    with pytest.raises(TypeError, match="cast.*integer or floating"):
        build(np.ones((2, 2), dtype=bool))


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_integral_minimum_has_positive_magnitude_and_correct_phase(backend):
    d = np.array([-128], dtype=np.int8)
    if backend == "torch":
        d = pytest.importorskip("torch").from_numpy(d)
    a = stx.diag(d)
    determinant, spectrum = stx.results((stx.slogdet(a), stx.svdvals(a)))
    assert determinant.ok and spectrum.ok
    np.testing.assert_allclose(determinant.value, [-1.0, np.log(128.0)])
    np.testing.assert_allclose(spectrum.value, [128.0])


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_narrow_integer_solve_uses_a_floating_norm_bound(backend):
    matrix = np.array([[100, 60], [60, 100]], dtype=np.int8)
    rhs = np.ones(2, dtype=np.int8)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        matrix, rhs = torch.from_numpy(matrix), torch.from_numpy(rhs)
    a = stx.dense(matrix, stx.positive_definite)
    np.testing.assert_allclose(a.norm_bound(), 160.0, rtol=1e-6)
    result = stx.results(stx.solve(a, rhs))
    assert result.ok
    np.testing.assert_allclose(result.value, np.ones(2) / 160, rtol=1e-6)


@pytest.mark.parametrize("count", [None, 3])
def test_sample_of_integer_covariance_uses_working_precision(count):
    key = jax.random.key(13)
    covariance = stx.diag(np.array([4, 9], np.int32), stx.positive_definite)
    draw = stx.results(stx.sample(covariance, key, num_samples=count))
    shape = (2,) if count is None else (2, count)
    scale = np.array([2, 3]) if count is None else np.array([[2], [3]])
    assert draw.ok and draw.value.dtype == backend_of(key).default_dtype
    np.testing.assert_allclose(draw.value, scale * jax.random.normal(key, shape, draw.value.dtype))


def test_weak_weights_and_mixed_integer_least_squares_keep_the_answer_precision():
    torch = pytest.importorskip("torch")
    assert (2 * stx.identity(2)).dtype is None
    assert (0.5 * stx.identity(2)).dtype == "real"
    assert (1j * stx.identity(2)).dtype == "complex"
    b = torch.tensor([1.0, 2.0], dtype=torch.float32)
    a = stx.dense(torch.diag(torch.tensor([2, 4], dtype=torch.int64)), stx.positive_definite)
    singular, solution = stx.results((stx.svdvals(a), stx.lstsq(a, b)))
    assert singular.ok and singular.value.dtype == torch.float64
    assert solution.ok and solution.value.dtype == torch.float32
    np.testing.assert_allclose(solution.value, [0.5, 0.5])
    with jax.enable_x64(False):
        q = stx.slogdet(2 * stx.identity(2))
        answer = stx.results(q)
        assert answer.ok and answer.value[1].dtype == np.float32
        np.testing.assert_allclose(answer.value, [1.0, np.log(4.0)])
        rhs = np.array([1, 2], np.int32)
        for weight, dtype in ((0.5, np.float32), (1j, np.complex64)):
            product = stx.results(stx.apply(weight * stx.identity(2), rhs))
            assert product.ok and product.value.dtype == dtype
            np.testing.assert_allclose(product.value, weight * rhs)


def test_torch_inverse_diagonal_uses_the_precision_of_its_stored_entries():
    torch = pytest.importorskip("torch")
    inverse = stx.inv(stx.diag(torch.tensor([2, 4], dtype=torch.int64), stx.positive_definite))
    diagonal, trace, determinant = stx.results(
        (stx.diagonal(inverse), stx.trace(inverse), stx.slogdet(inverse))
    )
    assert diagonal.ok and diagonal.value.dtype == torch.float64
    assert trace.ok and trace.value.dtype == torch.float64
    np.testing.assert_allclose(diagonal.value, [0.5, 0.25])
    np.testing.assert_allclose(trace.value, 0.75)
    assert determinant.ok and all(x.dtype == torch.float64 for x in determinant.value)
    np.testing.assert_allclose(determinant.value, [1.0, -np.log(8.0)])


def test_exact_integer_queries_keep_their_entry_dtype():
    a = stx.diag(np.array([2, 3], dtype=np.int32))
    b = np.array([1, 1], dtype=np.int32)
    queries = (stx.apply(a, b), stx.quadratic_form(a, b), stx.diagonal(a), stx.trace(a))
    for answer, expected in zip(stx.results(queries), [[2, 3], 5, [2, 3], 5], strict=True):
        assert answer.ok and answer.value.dtype.kind in "iu"
        np.testing.assert_array_equal(answer.value, expected)
    result = stx.results(stx.solve(stx.identity(2), b))
    assert result.ok and result.value.dtype == b.dtype


@pytest.mark.parametrize("ask", [stx.apply, stx.quadratic_form, stx.solve, stx.lstsq])
def test_boolean_query_vectors_need_an_explicit_numeric_cast(ask):
    with pytest.raises(TypeError, match="cast.*integer or floating"):
        ask(stx.identity(2), np.ones(2, dtype=bool))


def test_integer_inverse_and_matrix_function_entries_have_working_precision():
    entries = np.array([2, 4], np.int16)
    a = stx.diag(entries, stx.positive_definite)
    result = stx.compute((stx.diagonal(stx.inv(a)), stx.trace(stx.inv(a))))
    np.testing.assert_allclose(result[0], [0.5, 0.25])
    np.testing.assert_allclose(result[1], 0.75)
    for operator, expected in (
        (stx.sqrtm(a), np.sqrt(entries.astype(float))),
        (stx.logm(a), np.log(entries.astype(float))),
        (stx.expm(a), np.exp(entries.astype(float))),
        (stx.fractional_matrix_power(a, -1), 1.0 / entries),
        (stx.fractional_matrix_power(a, 0.5), np.sqrt(entries.astype(float))),
    ):
        answer = stx.results(stx.apply(operator, np.ones(2, dtype=np.int16)))
        assert answer.ok and answer.value.dtype == backend_of(entries).default_dtype
        np.testing.assert_allclose(answer.value, expected)
    a = stx.diag(np.array([100], dtype=np.int8), stx.positive_definite)
    squared = stx.results(stx.apply(stx.fractional_matrix_power(a, 2), np.ones(1, dtype=np.int8)))
    assert squared.ok
    np.testing.assert_allclose(squared.value, [10000.0])


def test_split_symbolic_leaves_with_the_root_backend():
    array = np.eye(2)
    root, _ = separate_inputs(stx.dense(array) @ stx.dense(array))
    value = Value(array.shape, array.dtype)
    symbolic = stx.dense(value) @ stx.dense(value)
    with pytest.raises(stx.Unsupported, match="pass backend="):
        separate_inputs(symbolic)
    structure, values = separate_inputs(symbolic, backend=root.backend)
    assert structure == root
    assert values == (value,)
    assert same(bind_inputs(structure, values), symbolic)


def orientations(operator, matrix):
    return (
        (operator, matrix),
        (operator.T, matrix.T),
        (operator.H, matrix.conj().T),
        (operator.T.H, matrix.conj()),
    )


@pytest.mark.parametrize("columns", [None, 2])
def test_leaf_and_composite_actions(columns):
    matrix = np.array([[1 + 2j, -3j], [2 - 1j, 4]])
    diagonal = np.diag(matrix)
    a = stx.dense(matrix)
    d = stx.diag(diagonal)
    permutation = np.array([1, 2, 0])
    basis, _ = np.linalg.qr(np.vstack((matrix, [1, 1j])))
    for operator, reference in (
        (a, matrix),
        (d, np.diag(diagonal)),
        (stx.identity(2), np.eye(2)),
        (Zero((2, 3)), np.zeros((2, 3))),
        (stx.triangular(matrix), np.tril(matrix)),
        (stx.triangular(matrix, lower=False, unit=True), np.triu(matrix, 1) + np.eye(2)),
        (stx.orthonormal(basis), basis),
        (stx.permutation(permutation), np.eye(3)[permutation]),
        (a - 2j * d, matrix - 2j * np.diag(diagonal)),
        (a @ d, matrix @ np.diag(diagonal)),
    ):
        for oriented, expected in orientations(operator, reference):
            assert oriented.shape == expected.shape
            width = expected.shape[1]
            rhs = np.arange(width * (columns or 1), dtype=float) + 0.5j
            if columns is not None:
                rhs = rhs.reshape(width, columns)
            np.testing.assert_allclose(oriented.matvec(rhs), expected @ rhs, atol=1e-12)


def test_normalization_and_declared_units():
    matrix = np.array([[2.0, 1.0], [0.0, 3.0]])
    a = stx.dense(matrix)
    q = stx.orthonormal(np.eye(3)[:, :2])
    assert isinstance(q.H @ q, type(stx.identity(2)))
    assert isinstance(q @ q.H, Product)
    assert isinstance(stx.inv(q.H @ stx.dense(np.eye(3)[:, :2])), Inverse)
    assert same(a, stx.dense(matrix)) and not same(a, stx.dense(matrix.copy()))
    assert same(stx.inv(stx.inv(a)), a)
    assert same(stx.inv(a @ a.T), stx.inv(a.T) @ stx.inv(a))
    with pytest.raises(stx.Unsupported):
        stx.inv(a).matvec(np.ones(2))
    assert same(a @ stx.identity(2), a)
    assert same(a + Zero((2, 2)), a)
    weighted = a - 2 * a + a
    assert isinstance(weighted, Zero)
    assert weighted.shape == a.shape and weighted.dtype == a.dtype
    distinct_sum = a - 2 * a.T + a
    assert isinstance(distinct_sum, Sum)
    assert distinct_sum.weights == (2, -2) and len(distinct_sum.terms) == 2
    promised = stx.assume(a + a.H, stx.hermitian)
    assert promised.H is promised
    assert (promised + a).terms[0] is promised


def test_implied_properties_include_transitive_consequences():
    result = implied(iter([stx.positive_definite]))
    assert isinstance(result, frozenset)
    assert result == {
        stx.positive_definite,
        stx.positive_semidefinite,
        stx.invertible,
        stx.hermitian,
        stx.normal,
    }


@pytest.mark.parametrize("query", [stx.apply, stx.diagonal, stx.trace])
@pytest.mark.parametrize("singular", [False, True])
def test_inverse_cancellation_preserves_the_inverse_domain(query, singular):
    from structax.operators import coefficient, inverse_operand

    with stx.use_backend("numpy"):
        inverse = stx.inv(stx.diag(np.array([0.0 if singular else 1.0, 2.0])))
        difference = inverse - inverse
        assert inverse_operand(difference) is None
        assert coefficient(difference) is None
        args = (np.ones(2),) if query is stx.apply else ()
        answer = stx.results(query(difference, *args))
    if singular:
        assert answer.status == stx.Status.UNRESOLVED
        assert np.isnan(answer.value).all()
    else:
        assert answer.ok
        np.testing.assert_array_equal(answer.value, 0)


def test_zero_scaled_inverse_with_residual_verification():
    with stx.use_backend("numpy"):
        operator = 0 * stx.inv(stx.diag(np.array([1.0, 2.0])))
        answer = stx.results(stx.apply(operator, np.ones(2)))
    assert answer.ok
    np.testing.assert_equal(answer.value, np.zeros(2))


def test_pseudoinverse_cancellation_checks_the_promised_rank():
    with stx.use_backend("numpy"):
        operator = stx.pinv(stx.diag(np.array([0.0, 2.0])), rank=2)
        answer = stx.results(stx.apply(operator - operator, np.ones(2)))
    assert answer.status == stx.Status.VIOLATED


def test_slots_facts_and_shapes():
    values = np.array([[2.0, 0.0], [1.0, 3.0]])
    lower = stx.triangular(values)
    root = lower @ lower.H
    assert same(factored_forms.sqrt_factor.parts(root)[0], lower)
    basis, middle = factored_forms.congruence.parts(root)
    assert same(basis, lower) and middle.shape == lower.shape
    assert factored_forms.eigen.parts(root) is None
    assert factored_forms.sqrt_factor.parts(lower @ stx.triangular(values.copy()).H) is None
    basis = stx.orthonormal(values)
    diagonal = stx.diag(np.array([2.0, 3.0]))
    spectral = basis @ diagonal @ basis.H
    assert same(factored_forms.eigen.parts(spectral)[0], basis)
    assert same(factored_forms.congruence.parts(spectral)[1], diagonal)
    a = stx.dense(values, stx.positive_definite)
    assert stx.hermitian in infer(a, stx.default_rules)
    assert stx.positive_definite in infer(a + a, stx.default_rules)
    assert stx.positive_definite not in infer(np.array(-1.0) * a, stx.default_rules)
    b = np.ones(2)
    structure, arrays = separate_inputs({"quantities": [stx.apply(root, b), stx.slogdet(root)]})
    assert len(input_slots(structure)) == len(arrays) == 2
    assert hash(structure) == hash(
        separate_inputs({"quantities": [stx.apply(root, b.copy()), stx.slogdet(root)]})[0]
    )
    root_slots = structure.tree["quantities"][0].operator
    assert input_path(structure, root_slots.factors[0]) == "K.factors[0]"
    updated = bind_inputs(structure, (2 * values, b))["quantities"][0].operator
    np.testing.assert_allclose(updated.matvec(b), 4 * values @ values.T @ b)


@pytest.mark.parametrize("factorization", [factorizations.cholesky, factorizations.lu])
def test_one_factorization_serves_all_orientations(factorization):
    matrix = np.array([[1.0, 2j, -1.0], [3.0, 0.5j, 2.0], [2j, 1.0, 2.0]])
    if factorization is factorizations.cholesky:
        matrix = matrix @ matrix.conj().T + np.eye(3)
    value = Value(matrix.shape, matrix.dtype)
    vector = Value((3,), matrix.dtype)
    operator = stx.dense(value)
    with Builder((value, vector)) as builder:
        results = []
        for oriented in (operator, operator.T, operator.H, operator.H.T):
            form = factorization.body(oriented, (oriented,))
            assert factored_forms.solvable.parts(form) is not None
            results.append(form.matvec(vector))
        program = builder.finish(results)
    assert sum(step.op == factorization.name for step in program.body) == 1
    rhs = np.array([1j, 0.5, -2.0])
    results = run(program, (matrix, rhs), backend_of(matrix))
    for answer, expected in zip(
        results, (matrix, matrix.T, matrix.conj().T, matrix.conj()), strict=True
    ):
        np.testing.assert_allclose(answer.value, expected @ rhs, atol=1e-12)
        assert np.all(answer.status == stx.Status.OK)


def test_zero_diagonal_is_guarded_in_traced_solve():
    d = Value((2,), np.dtype(float))
    rhs = Value((2, 3), np.dtype(float))
    with Builder((d, rhs)) as builder:
        result = closure.solve_diagonal.body(stx.inv(stx.diag(d)), rhs)
        program = builder.finish(result)
    values = np.array([1.0, 0.0])
    (answer,) = run(program, (values, np.ones((2, 3))), backend_of(values))
    assert np.any(answer.status == stx.Status.UNRESOLVED)


@pytest.mark.parametrize("unit", [True, False])
def test_triangular_solve_and_determinant_use_only_selected_entries(unit):
    stored = np.array([[2j, np.nan], [1 + 2j, 3j]])
    coefficient = np.tril(stored)
    if unit:
        np.fill_diagonal(coefficient, 1)
        np.fill_diagonal(stored, np.nan)
    matrix = Value((2, 2), stored.dtype)
    vector = Value((2, 3), stored.dtype)
    rhs = np.array([[1, 2j, 3], [4, 5, 6j]])
    leaf = stx.triangular(matrix, unit=unit)
    for oriented, expected in orientations(leaf, coefficient):
        with Builder((matrix, vector)) as builder:
            solution = closure.solve_triangular.body(stx.inv(oriented), vector)
            determinant = closure.slogdet_leaf.body(oriented)
            program = builder.finish((solution, determinant))
        x, det = run(program, (stored, rhs), backend_of(rhs))
        np.testing.assert_allclose(x.value, np.linalg.solve(expected, rhs), atol=1e-12)
        np.testing.assert_allclose(det.value, np.linalg.slogdet(expected), atol=1e-12)
        assert np.all(x.status == stx.Status.OK) and np.all(det.status == stx.Status.OK)


def test_dynamic_weight_aliases_and_scalar_promotion():
    a = stx.diag(np.ones(2, dtype=np.float32))
    b = stx.diag(np.arange(1.0, 3.0, dtype=np.float32))
    assert (a + a).dtype == np.float32
    weight = np.array(0.75, np.float32)
    coalesced_structure, coalesced_arrays = separate_inputs(weight * a + weight * a)
    assert len(coalesced_arrays) == 2 and np.allclose(coalesced_arrays[0], 1.5)
    structure, arrays = separate_inputs(weight * a + weight * b)
    assert len(arrays) == 3 and arrays[0] is weight
    assert structure.tree.weights[0] is structure.tree.weights[1]


def test_kronecker_axes_and_orientations_on_rectangular_factors():
    first = np.arange(6).reshape(2, 3) + 1j
    second = np.arange(8).reshape(4, 2) - 2j
    third = np.array([[1j, 2], [3, 4]])
    operator = stx.kron(stx.dense(first), stx.kron(stx.dense(second), stx.dense(third)))
    assert len(operator.factors) == 3
    for oriented, reference in orientations(operator, np.kron(np.kron(first, second), third)):
        rhs = np.arange(reference.shape[1] * 3).reshape(-1, 3)
        np.testing.assert_allclose(oriented.matvec(rhs), reference @ rhs)
        np.testing.assert_allclose(oriented.matvec(rhs[:, 0]), reference @ rhs[:, 0])


def test_query_result_types_for_hermitian_and_general_operators():
    matrix = stx.dense(np.eye(3, dtype=np.complex64))
    vector = np.ones((3, 2), dtype=np.float64)
    assert stx.apply(matrix, vector).output_spec(frozenset()) == ((3, 2), np.complex128)
    assert stx.quadratic_form(matrix, vector).output_spec(frozenset()) == ((2,), np.complex128)
    assert stx.eigvals(matrix).output_spec({stx.hermitian}) == ((3,), np.float32)
    assert stx.eigvals(matrix).output_spec(frozenset()) == ((3,), np.complex64)
    assert stx.slogdet(matrix).output_spec(frozenset()) == (((), np.complex64), ((), np.float32))


def test_shared_complex_pencils_preserve_term_order_on_each_axis():
    first = np.array([[3.0, 1j], [-1j, 3.0]])
    second = np.array([[1.0, 1.0], [1.0, -1.0]])
    specs = tuple(Value(first.shape, arr.dtype) for arr in (first, second))
    a, b = stx.dense(specs[0], stx.positive_definite), stx.dense(specs[1], stx.hermitian)
    weights = (1.5, -0.25)
    expression = weights[0] * stx.kron(a, b) + weights[1] * stx.kron(b, a)
    eye = Value((4, 4), first.dtype)
    with Builder((*specs, eye), properties=lambda op: infer(op, stx.default_rules)) as builder:
        requests = factorizations.separate_axes.forms(expression)
        forms = tuple(factorizations.pencil.body(req.operators, req.operators) for req in requests)
        factored = factorizations.separate_axes.body(expression, forms)
        assert factored_forms.congruence.parts(factored) is not None
        output = builder.finish(factored.matvec(eye))
    (result,) = run(output, (first, second, np.eye(4, dtype=first.dtype)), backend_of(first))
    assert result.status == stx.Status.OK
    np.testing.assert_allclose(
        result.value,
        weights[0] * np.kron(first, second) + weights[1] * np.kron(second, first),
        atol=1e-12,
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_partial_separation_preserves_tensor_order_on_equal_sized_axes(axis):
    first = np.array([[2.0, 0.4j], [-0.4j, 1.5]])
    second = np.array([[1.0, -0.2], [-0.2, 3.0]])
    terms, matrices = [], []
    for i, pair in enumerate(((first, second), (second, first))):
        entries = np.array([1.0 + i, 3.0 - i])
        factors = [stx.dense(v) for v in pair]
        factors.insert(axis, stx.diag(entries))
        terms.append(stx.kron(*factors))
        parts = list(pair)
        parts.insert(axis, np.diag(entries))
        matrices.append(np.kron(np.kron(parts[0], parts[1]), parts[2]))
    a = stx.assume(terms[0] + 0.7 * terms[1], stx.positive_definite)
    structure, arrays = separate_inputs(a)
    symbols = tuple(Value(v.shape, v.dtype) for v in arrays)
    rhs = np.arange(1, 9, dtype=np.float64).reshape(8, 1)
    vector = Value(rhs.shape, rhs.dtype)
    with Builder((*symbols, vector), properties=lambda op: infer(op, stx.default_rules)) as ir:
        operator = bind_inputs(structure, symbols)
        rule = factorizations.separate_one_axis
        requests = rule.forms(operator)[axis]
        form = rule.body(operator, (requests[0].operators,), requests=requests)
        _, blocks = factored_forms.blockwise.parts(form)
        assert blocks.num_blocks == 2 and blocks.bind_block().shape == (4, 4)
        assert stx.positive_definite in blocks.bind_block().properties
        program = ir.finish(form.matvec(vector))
    (answer,) = run(program, (*arrays, rhs), backend_of(first))
    assert answer.status == stx.Status.OK
    np.testing.assert_allclose(answer.value, (matrices[0] + 0.7 * matrices[1]) @ rhs, atol=1e-12)


def test_partial_pencil_solve_and_logdet_include_the_nonunitary_basis_in_both_modes():
    a = np.array([[3.0, 0.2j], [-0.2j, 2.0]])
    c = np.array([[1.1, 0.15], [0.15, 0.8]])
    diagonal = np.array([2.0, 2.5, 1.5])
    off = np.array([0.25, -0.1])
    rhs = np.arange(6.0) + 0.5j

    def queries(entries):
        b = stx.banded((off, entries, off), (-1, 0, 1), stx.positive_definite)
        d = stx.banded((entries,), (0,), stx.positive_definite)
        k = stx.kron(b, stx.dense(a, stx.positive_definite)) + stx.kron(
            d, stx.dense(c, stx.hermitian)
        )
        k = stx.assume(k, stx.positive_definite)
        return stx.solve(k, rhs), stx.logdet(k)

    matrix = np.kron(np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1), a)
    matrix += np.kron(np.diag(diagonal), c)
    plan = stx.plan(queries(diagonal), limits=stx.Limits(max_dense_entries=0))
    x, logdet = plan.results(queries(diagonal))
    assert x.ok and logdet.ok
    assert "separate_one_axis" in plan.explain()
    np.testing.assert_allclose(x.value, np.linalg.solve(matrix, rhs), rtol=1e-12)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(matrix)[1], rtol=1e-12)

    def values(entries):
        solution, determinant = plan(queries(entries))
        return solution, determinant

    direction = np.array([0.3, -0.8, 0.4])
    seed = np.arange(6)[::-1] + 1j * np.arange(6)
    weight = jax.numpy.asarray(0.75)
    _, (dx, dlog) = jax.jvp(values, (diagonal,), (direction,))
    perturbation = np.kron(np.diag(direction), a + c)
    np.testing.assert_allclose(dx, -np.linalg.solve(matrix, perturbation @ x.value), rtol=1e-12)
    np.testing.assert_allclose(dlog, np.trace(np.linalg.solve(matrix, perturbation)), rtol=1e-12)
    _, transpose = jax.vjp(values, diagonal)
    (bar,) = transpose((seed.conj(), weight))
    forward = np.vdot(seed, dx).real + weight * dlog
    np.testing.assert_allclose(forward, np.dot(bar, direction), rtol=1e-12)


@pytest.mark.parametrize(
    "shape",
    (
        factored_forms.sqrt_factor,
        factored_forms.congruence,
        factored_forms.solvable,
        factored_forms.eigen,
    ),
    ids=lambda s: s.name,
)
def test_stack_form_lifts_the_block_factors_and_the_oriented_diagonal(shape):
    bases = np.array([[[2.0, 0], [0.5j, 1.0]], [[1.0, 0], [0.2, 3.0]]])
    entries = np.array([[1.0, -2.0], [4.0, 3.0]])
    if shape == factored_forms.eigen:
        bases = np.linalg.qr(bases)[0]
        entries = entries + 0.25j

    def block(b, d):
        basis = stx.orthonormal(b) if shape == factored_forms.eigen else stx.triangular(b)
        if shape == factored_forms.solvable:
            return basis
        if shape == factored_forms.sqrt_factor:
            return basis @ basis.H
        return basis @ stx.diag(d).H @ basis.H

    blocks = stx.mapped_direct_sum(block, bases, entries)
    with Builder(properties=lambda op: infer(op, stx.default_rules)):
        form = mapped_direct_sum_form.body(
            blocks, (blocks,), requests=mapped_direct_sum_form.forms(blocks, shape=shape)
        )
        assert shape.parts(form) is not None
    expected = bases
    if shape != factored_forms.solvable:
        middle = np.ones_like(entries) if shape == factored_forms.sqrt_factor else entries.conj()
        expected = (bases * middle[:, None, :]) @ bases.conj().swapaxes(-1, -2)
    reference = np.block([[expected[0], np.zeros((2, 2))], [np.zeros((2, 2)), expected[1]]])
    np.testing.assert_allclose(form.matvec(np.eye(4)), reference, atol=1e-13)


def test_stack_eigen_form_of_identities_has_no_array_inputs():
    blocks = stx.mapped_direct_sum(lambda _: stx.identity(2), np.empty((3, 0)))
    with Builder(properties=lambda op: infer(op, stx.default_rules)):
        requests = mapped_direct_sum_form.forms(blocks, shape=factored_forms.eigen)
        form = mapped_direct_sum_form.body(blocks, (blocks,), requests=requests)
    assert same(form, stx.identity(6))


def test_block_actions_and_low_rank_recognition():
    from structax.rules.forms import lowrank_split, lowrank_terms, unit_block

    a, b = np.arange(6.0).reshape(3, 2), np.array([[2.0, -1.0], [3.0, 2.0]])
    op = stx.block(((stx.dense(a), None), (stx.dense(b), stx.dense(b))))
    ref = np.block([[a, np.zeros((3, 2))], [b, b]])
    direct = stx.block_diag(stx.dense(a), stx.dense(b))
    ref_direct = np.block([[a, np.zeros((3, 2))], [np.zeros((2, 2)), b]])
    for matrix, expected in ((op, ref), (direct, ref_direct)):
        for oriented, reference in orientations(matrix, expected):
            np.testing.assert_allclose(oriented.matvec(np.eye(reference.shape[1])), reference)
    lower = stx.block(((stx.identity(2), None), (stx.dense(b), stx.identity(2))))
    assert unit_block(lower) == "lower"
    assert unit_block(lower.H) == "upper"
    original = stx.identity(3, dtype=a.dtype)
    update = stx.low_rank(a)
    assert stx.positive_semidefinite in infer(update, stx.default_rules)
    assert stx.positive_definite in infer(original + update, stx.default_rules)
    _, left, middle, right = lowrank_split(original + update, 1)
    assert same(left, right)
    assert middle.shape == (2, 2)
    total = original - 0.5 * update
    assert tuple(lowrank_terms(total)) == (1,)
    base, left, middle, right = lowrank_split(total, 1)
    assert same(base, original)
    np.testing.assert_allclose((left @ middle @ right.H).matvec(np.eye(3)), -0.5 * a @ a.T)


@pytest.mark.parametrize("lower", [False, True], ids=["upper", "lower"])
@pytest.mark.parametrize("singular", [False, True], ids=["invertible", "singular"])
def test_determinant_of_a_block_triangle(lower, singular):
    """A block-triangular determinant is the product of its square diagonal blocks' determinants."""
    # Seed 68.
    d = stx.diag(np.array([0.0 if singular else -2.0, 3.0]))
    i = stx.identity(2)
    last = stx.diag(np.array([1.0, 0.0])) if singular else i
    block = stx.block([[d, i], [None, last]])
    answer = stx.results(
        stx.slogdet(block.T if lower else block), limits=stx.Limits(max_dense_entries=0)
    )
    assert answer.status == (stx.Status.UNRESOLVED if singular else stx.Status.OK)
    expected = [np.nan, np.nan] if singular else [-1.0, np.log(6.0)]
    np.testing.assert_allclose(answer.value, expected)


@pytest.mark.parametrize("lower", [False, True], ids=["upper", "lower"])
def test_solve_on_a_block_triangle(lower):
    """A block-triangular system with invertible diagonal blocks is solved by substitution."""
    # Deep seed 1.
    a = stx.diag(np.array([1.0, 2.0]))
    d = stx.diag(np.array([3.0, 4.0]))
    block = stx.block([[a, stx.identity(2)], [None, d]])
    answer = stx.results(
        stx.solve(block.T if lower else block, np.ones(4)),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert answer.ok
    expected = [1.0, 0.5, 0.0, 0.125] if lower else [2.0 / 3.0, 0.375, 1.0 / 3.0, 0.25]
    np.testing.assert_allclose(answer.value, expected)


def test_typeless_leaves_preserve_float32():
    a = stx.dense(np.eye(3, dtype=np.float32))
    permutation = stx.permutation(np.array([2, 0, 1]))
    blank = stx.identity(3)
    assert blank.dtype is None and permutation.dtype is None
    assert stx.kron(blank, permutation).dtype is None
    assert (permutation @ a).dtype == np.float32
    rhs = np.ones(3, dtype=np.float32)
    assert stx.apply(permutation, rhs).output_spec(frozenset()) == ((3,), rhs.dtype)
    assert stx.trace(blank).output_spec(frozenset()) == ((), "real")
    assert stx.eigvals(permutation).output_spec(frozenset()) == ((3,), "complex")


def test_actions_and_bounds_record_the_original_operator_in_every_orientation():
    from structax.operators import Factored

    a = np.array([[3 + 1j, 1], [-2j, 2]])
    b = np.array([[1j, 2], [1, 4]])
    left, right = stx.dense(a), stx.dense(b)
    linear = stx.linear(lambda x, matrix: matrix @ x, a.shape, a.dtype, inputs=(a,))
    factored = Factored(left, right, np.int32(stx.Status.OK))
    zero = np.zeros_like(a)
    permutation = np.array([1, 0])
    examples = (
        (left, a),
        (stx.diag(np.diag(a)), np.diag(np.diag(a))),
        (stx.identity(2), np.eye(2)),
        (Zero((2, 2)), zero),
        (stx.triangular(a), np.tril(a)),
        (stx.permutation(permutation), np.eye(2)[permutation]),
        (stx.orthonormal(np.linalg.qr(a)[0]), np.linalg.qr(a)[0]),
        (left + 0.3j * right, a + 0.3j * b),
        (left @ right, a @ b),
        (stx.kron(left, right), np.kron(a, b)),
        (stx.block_diag(left, right), np.block([[a, zero], [zero, b]])),
        (stx.block(((left, None), (right, left))), np.block([[a, zero], [b, a]])),
        (stx.multiply(left, right), a * b),
        (stx.structures.tensor_train((a[None, :, :, None], b[None, :, :, None])), np.kron(a, b)),
        (linear, a),
        (factored, a),
    )
    for operator, matrix in examples:
        for oriented, reference in orientations(operator, matrix):
            tree, arrays = separate_inputs(oriented)
            params = tuple(Value(v.shape, v.dtype) for v in arrays)
            rhs = np.linspace(1, 2, reference.shape[1]).astype(np.complex128)
            vector = Value(rhs.shape, rhs.dtype)
            with Builder((*params, vector)) as builder:
                symbolic = bind_inputs(tree, params)
                result = symbolic.matvec(vector)
                bound = symbolic.norm_bound()
                program = builder.finish((result, bound) if bound is not None else result)
            assert result is vector or any(result in ins.outputs for ins in program.body)
            answer, *bounds = run(program, (*arrays, rhs), backend_of(rhs))
            np.testing.assert_allclose(answer.value, reference @ rhs, atol=1e-12)
            if operator is linear:
                assert bound is None
            else:
                assert np.linalg.norm(reference, 2) <= bounds[0].value * (1 + 1e-14)


def test_forming_a_wide_map_uses_its_shorter_side():
    matrix = Value((2, 100), np.dtype(np.complex128))
    operator = stx.linear(lambda x, a: a @ x, matrix.shape, matrix.dtype, inputs=(matrix,))
    with Builder((matrix,)) as builder:
        form = factorizations.materialize_dense.body(operator)
    assert form.shape == (2, 100)
    (query, _, *_) = builder.holes[0]
    assert query.vector.shape == (2, 2)
    assert same(query.operator, operator.H)
    assert all(prod(value.shape) <= 200 for ins in builder.body for value in ins.outputs)


def test_two_term_logdet_drops_the_unused_unitary_phases():
    first = stx.dense(np.array([[3.0, 1.0], [1.0, 2.0]]), stx.positive_definite)
    second = stx.dense(np.diag([1.0, 2.0, 3.0]), stx.positive_definite)
    other_first = stx.dense(np.diag([1.0, 2.0]), stx.hermitian)
    other_second = stx.dense(np.diag([3.0, 2.0, 1.0]), stx.hermitian)
    matrix = stx.kron(first, second) + stx.kron(other_first, other_second)
    plan = stx.plan(stx.logdet(matrix))
    names = [instruction.op for instruction in plan._program.body]
    assert names.count("eigh") == 2
    assert "lu" not in names


def test_congruences_request_only_the_magnitude_of_their_basis():
    q = Value((2, 2), np.dtype(complex))
    d = Value((4,), np.dtype(float))
    permutation = stx.permutation(np.array([1, 0]))
    basis = stx.kron(stx.orthonormal(q) @ permutation, permutation)
    middle = stx.diag(d)
    matrix = basis @ middle @ basis.H
    with Builder((q, d)) as builder:
        closure.logdet_congruent.body(matrix, (matrix,))
    (query,) = [query for query, *_ in builder.holes]
    assert isinstance(query, LogAbsDet) and same(query.operator, basis)
    with Builder((q, d)) as builder:
        closure.slogdet_congruent.body(matrix)
    phase, magnitude = (query for query, *_ in builder.holes)
    assert isinstance(phase, SLogDet) and same(phase.operator, middle)
    assert isinstance(magnitude, LogAbsDet) and same(magnitude.operator, basis)


@pytest.mark.parametrize("last_basis,last_block", [(1.0, 4.0), (0.0, 4.0), (1.0, -4.0)])
def test_block_congruence_logdet_checks_basis_and_blocks(last_basis, last_block):
    blocks = stx.mapped_direct_sum(
        lambda d: stx.diag(d, stx.positive_definite), np.array([[1.0, 2.0], [3.0, last_block]])
    )
    basis = stx.diag(np.array([2.0, 1.0, 1.0, last_basis]))
    answer = stx.results(
        stx.logdet(basis @ blocks @ basis.H), limits=stx.Limits(max_dense_entries=0)
    )
    if last_basis > 0 and last_block > 0:
        assert answer.ok
        np.testing.assert_allclose(answer.value, np.log(96.0))
    else:
        assert answer.status == stx.Status.VIOLATED and np.isnan(answer.value)


def test_logabsdet_compares_to_the_dense_reference():
    q = stx.orthonormal(np.array([[0, 1j], [1, 0]], dtype=np.complex64))
    basis = stx.triangular(np.array([[2, 0], [1j, 3]], dtype=np.complex64)) @ q
    d = stx.diag(np.array([-4, 2], dtype=np.float32))
    matrices = (
        basis,
        stx.kron(basis, d),
        stx.block_diag(basis, stx.identity(1)),
        basis @ d @ basis.H,
        stx.dense(np.array([[0, 2], [3, 1]], dtype=np.float32)),
    )
    for matrix in matrices:
        plan = stx.plan(logabsdet(matrix))
        result = plan.results(logabsdet(matrix))
        assert result.ok and result.value.dtype == np.float32
        entries = matrix.matvec(np.eye(matrix.shape[1], dtype=matrix.dtype))
        np.testing.assert_allclose(result.value, np.linalg.slogdet(entries)[1], rtol=1e-6)
        if matrix is basis:
            assert "logabsdet_unitary" in plan.explain()
            assert all(instruction.op != "lu" for instruction in plan._program.body)


def test_zero_determinant_and_its_inverse_have_unresolved_log_magnitude():
    matrix = stx.diag(np.array([0.0, -3.0]))
    magnitude, inverse = stx.results((logabsdet(matrix), logabsdet(stx.inv(matrix))))
    assert magnitude.status == stx.Status.UNRESOLVED and np.isnan(magnitude.value)
    assert inverse.status == stx.Status.UNRESOLVED and np.isnan(inverse.value)


def test_constant_determinant_contributions_inherit_saved_factor_status():
    basis = stx.orthonormal(np.eye(2))
    failed = stx.operators.Factored(basis, basis, np.int32(stx.Status.VIOLATED))
    middle = stx.diag(np.array([2.0, 3.0]))
    queries = (logabsdet(failed), stx.logdet(failed @ middle @ failed.H))
    for answer in stx.results(queries):
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value)


def test_a_neutral_element_stays_when_it_promotes_the_result():
    a = stx.dense(np.eye(3, dtype=np.float32))
    real_eye = stx.identity(3, dtype=np.float32)
    complex_eye = stx.identity(3, dtype=np.complex128)
    real_zero = Zero((3, 3), np.float32)
    complex_zero = Zero((3, 3), np.complex128)
    assert same(a @ real_eye, a)
    assert same(real_zero + a, a)
    for expression in (complex_eye @ a, a @ complex_eye, complex_zero + a, a + complex_zero):
        assert expression.dtype == np.complex128
        answer = expression.matvec(np.ones(3, dtype=np.float32))
        assert answer.dtype == np.complex128
        np.testing.assert_array_equal(answer, np.ones(3))


@pytest.mark.parametrize("weight", [0.0, 2.0, 1j])
def test_weighted_determinant_preserves_precision(weight):
    matrix = np.diag(np.array([2.0, 3.0], np.float32))
    operator = stx.dense(matrix) * weight
    answer = stx.results(stx.slogdet(operator))
    assert answer.status == (stx.Status.UNRESOLVED if weight == 0 else stx.Status.OK)
    phase, magnitude = answer.value
    assert phase.dtype == operator.dtype and magnitude.dtype == np.float32
    expected = (np.nan, np.nan) if weight == 0 else np.linalg.slogdet(weight * matrix)
    np.testing.assert_allclose((phase, magnitude), expected)


def test_plan_reuses_the_structure_and_reads_new_preconditioner_values():
    import gc
    import weakref

    diagonal = np.array([1.0, 4.0, 9.0])
    operator = stx.diag(diagonal, stx.positive_definite)
    rhs = np.ones(3)

    def query(entries):
        return stx.solve(
            operator,
            rhs,
            method=stx.CG(
                rtol=1e-12,
                max_iterations=1,
                preconditioner=stx.diag(entries, stx.positive_definite),
            ),
        )

    first_entries = diagonal.copy()
    ref = weakref.ref(first_entries)
    first = query(first_entries)
    second = query(np.ones_like(diagonal))
    first_structure, first_values = separate_inputs(first)
    second_structure, second_values = separate_inputs(second)
    assert first_structure == second_structure
    assert first_structure.tree.method.preconditioner.values in input_slots(first_structure)
    assert any(value is first_entries for value in first_values)
    assert (
        bind_inputs(first_structure, second_values).method.preconditioner.values
        is second.method.preconditioner.values
    )
    plan = stx.plan(first)
    assert plan is stx.plan(second)
    assert plan.results(first).ok
    assert plan.results(second).status == stx.Status.NOT_CONVERGED
    del first_values, first, first_entries
    gc.collect()
    assert ref() is None


def test_literal_weights_and_scalar_array_weights_have_distinct_structures():
    matrix = stx.dense(np.eye(2))
    real, real_leaves = separate_inputs(matrix * 2.0)
    complex_number, _ = separate_inputs(matrix * (2.0 + 0j))
    dynamic, dynamic_leaves = separate_inputs(matrix * np.array(2.0))
    assert real != complex_number
    assert real != dynamic
    assert len(real_leaves) == 1 and len(dynamic_leaves) == 2
    assert dynamic == separate_inputs(matrix * np.array(3.0))[0]


def test_psd_congruence_distinguishes_complex_transposes_and_adjoints():
    middle = stx.diag(np.array([1.0, 0.0]), stx.positive_semidefinite)
    real = np.arange(6.0).reshape(3, 2)
    for x in (stx.dense(real), stx.dense(real + 1j)):
        assert stx.positive_semidefinite in infer(x @ middle @ x.H, stx.default_rules)
        facts = infer(x @ middle @ x.T, stx.default_rules)
        assert (stx.positive_semidefinite in facts) == (x.dtype.kind != "c")


def test_only_positive_literal_weights_infer_definiteness_of_a_sum():
    part = stx.diag(np.array([1.0, 0.0]), stx.positive_semidefinite)
    positive = stx.identity(2)
    semidefinite = infer(0.5 * part + 2 * part, stx.default_rules)
    assert stx.positive_semidefinite in semidefinite and stx.positive_definite not in semidefinite
    assert stx.positive_definite in infer(part + 0.5 * positive, stx.default_rules)
    for weight in (-0.5, 1j, np.array(0.5)):
        facts = infer(part + weight * positive, stx.default_rules)
        assert stx.positive_semidefinite not in facts and stx.positive_definite not in facts


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("dtype", [np.int64, np.float32])
@pytest.mark.parametrize("selected", [False, True], ids=["diagonal", "selection"])
def test_a_typeless_identity_takes_the_other_terms_entry_dtype(backend, dtype, selected):
    array = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    entries = np.array([2**54 + 1 if dtype == np.int64 else 1.5, 3], dtype=dtype)
    part = stx.diag(array(entries))
    if selected:
        indices = np.array([1, 1])
        R = stx.selection(array(indices), 3)
        part = R.H @ part @ R
        expected = np.ones(3, dtype=dtype)
        np.add.at(expected, indices, entries)
    else:
        expected = entries + 1
    K = part + stx.identity(len(expected))
    limits = stx.Limits(max_dense_entries=0)
    diagonal, trace = stx.results((stx.diagonal(K), stx.trace(K)), limits=limits)
    assert diagonal.ok and trace.ok
    assert np.asarray(diagonal.value).dtype == dtype and np.asarray(trace.value).dtype == dtype
    np.testing.assert_array_equal(diagonal.value, expected)
    np.testing.assert_array_equal(trace.value, np.sum(expected, dtype=dtype))
    factored = stx.factor(K, limits=limits)
    assert factored.ok and np.asarray(factored.factorization.values).dtype == dtype
    np.testing.assert_array_equal(factored.factorization.values, expected)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("dtype", [np.int64, np.float32])
@pytest.mark.parametrize(
    ("compose", "expected_diagonal"),
    [
        (stx.kron, lambda d: np.repeat(d, 2)),
        (stx.block_diag, lambda d: np.concatenate((d, np.ones_like(d)))),
        (matmul, lambda d: d),
    ],
    ids=["kronecker", "mapped_direct_sum", "product"],
)
def test_a_composite_types_a_retained_identity_and_keeps_its_promises(
    backend, dtype, compose, expected_diagonal
):
    array = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    entries = np.array([2**54 + 1 if dtype == np.int64 else 1.5, 3], dtype=dtype)
    unit = stx.identity(2)
    if compose is matmul:
        unit = stx.assume(unit, stx.positive_definite)
    operator = compose(stx.diag(array(entries)), unit)
    parts = operator.blocks if compose is stx.block_diag else operator.factors
    assert unit.dtype is None and parts[1].dtype == dtype
    assert parts[1].properties == unit.properties

    diagonal, trace = stx.results(
        (stx.diagonal(operator), stx.trace(operator)), limits=stx.Limits(max_dense_entries=0)
    )
    expected = expected_diagonal(entries)
    assert diagonal.ok and trace.ok
    for answer, reference in ((diagonal, expected), (trace, np.sum(expected, dtype=dtype))):
        assert np.asarray(answer.value).dtype == dtype
        np.testing.assert_array_equal(answer.value, reference)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("dtype", [np.int64, np.float32])
@pytest.mark.parametrize("kind", ["kronecker", "mapped_direct_sum", "sum_in_kronecker"])
def test_a_weighted_identity_inherits_precision_through_weak_parts(backend, dtype, kind):
    array = np.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    entries = np.array([2**54 + 1 if dtype == np.int64 else 1.5, 3], dtype=dtype)
    stored = stx.diag(array(entries))
    weighted = stx.assume(2 * stx.identity(2), stx.positive_definite)
    weak = weighted + stx.identity(2) if kind == "sum_in_kronecker" else weighted
    if kind == "mapped_direct_sum":
        operator = stx.block_diag(stored, weak)
        parts = operator.blocks
        expected = np.concatenate((entries, np.full(2, 2, dtype)))
    else:
        operator = stx.kron(stored, weak)
        parts = operator.factors
        expected = np.kron(entries, np.full(2, 3 if kind == "sum_in_kronecker" else 2, dtype))
    normalized = parts[1].terms[0] if kind == "sum_in_kronecker" else parts[1]
    assert parts[0] is stored and weighted.dtype is None
    assert normalized.properties == weighted.properties and normalized.terms[0].dtype == dtype

    diagonal, trace = stx.results(
        (stx.diagonal(operator), stx.trace(operator)), limits=stx.Limits(max_dense_entries=0)
    )
    assert diagonal.ok and trace.ok
    for answer, reference in ((diagonal, expected), (trace, np.sum(expected, dtype=dtype))):
        assert np.asarray(answer.value).dtype == dtype
        np.testing.assert_array_equal(answer.value, reference)


def test_a_weak_identity_gets_a_concrete_dtype_even_at_default_precision():
    for token, dtype in ((None, np.float64), ("complex", np.complex128)):
        part = stx.diag(np.ones(2, dtype))
        weighted = 2 * stx.identity(2, dtype=token)
        K = stx.kron(part, weighted)
        inherited = K.factors[1].terms[0].dtype
        assert K.factors[0] is part and isinstance(inherited, np.dtype) and inherited == dtype


@pytest.mark.parametrize("kind", ["permutation", "selection"])
def test_a_sum_of_an_integer_diagonal_and_a_fixed_zero_one_leaf_is_exact(kind):
    entries = np.array([2**54 + 1, 3], dtype=np.int64)
    indices = np.array([0, 1])
    part = stx.permutation(indices) if kind == "permutation" else stx.selection(indices, 2)
    diagonal = stx.results(
        stx.diagonal(stx.diag(entries) + part), limits=stx.Limits(max_dense_entries=0)
    )
    assert diagonal.ok and diagonal.value.dtype == entries.dtype
    np.testing.assert_array_equal(diagonal.value, entries + 1)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_permutation_queries_report_invalid_indices_with_one_plan(backend):
    from structax.backends import use_backend

    def queries(indices):
        permutation = stx.permutation(np.array(indices))
        rhs = np.array([1.0, 2.0])
        return (
            permutation @ rhs,
            permutation.H @ rhs,
            stx.slogdet(permutation),
            stx.logabsdet(permutation),
        )

    with use_backend(backend):
        valid = queries([1, 0])
        plan = stx.plan(valid)
        action, adjoint, signed, magnitude = plan.results(valid)
        assert all(answer.ok for answer in (action, adjoint, signed, magnitude))
        np.testing.assert_array_equal(action.value, [2, 1])
        np.testing.assert_array_equal(adjoint.value, [2, 1])
        np.testing.assert_array_equal(signed.value, [-1, 0])
        assert magnitude.value == 0

        for indices in ([0, 0], [8, 0], [-1, 0]):
            invalid = queries(indices)
            assert stx.plan(invalid) is plan
            for answer in plan.results(invalid):
                assert answer.status == stx.Status.VIOLATED
                assert np.isnan(answer.value).all()


@pytest.mark.parametrize("dimension", [-0.5, 2.5, 2.9, True])
def test_identity_and_linear_require_static_integer_dimensions(dimension):
    with pytest.raises(TypeError, match="static nonnegative integer"):
        stx.identity(dimension)
    for shape in ((dimension, 2), (2, dimension)):
        with pytest.raises(TypeError, match="static nonnegative integer"):
            stx.linear(lambda x: x, shape, np.float32)


def test_identity_and_linear_keep_zero_and_numpy_integer_dimensions():
    for size in (0, np.int32(0), np.int64(2)):
        rhs = np.ones(size, dtype=np.float32)
        for operator in (stx.identity(size), stx.linear(lambda x: x, (size, size), np.float32)):
            assert operator.shape == (size, size)
            assert all(type(n) is int for n in operator.shape)
            answer = stx.results(operator @ rhs)
            assert answer.ok
            np.testing.assert_array_equal(answer.value, rhs)
    with pytest.raises(ValueError, match="nonnegative"):
        stx.identity(-1)
    for shape in ((-1, 2), (2, -1)):
        with pytest.raises(ValueError, match="nonnegative"):
            stx.linear(lambda x: x, shape, np.float32)


def test_float_factorizations_of_duplicate_integer_coo_entries_use_float_action():
    p = jax.numpy.array([0, 0])
    operator = stx.sparse(jax.numpy.array([100, 100], dtype=np.int8), p, p, (1, 1))
    rhs = jax.numpy.ones(1)
    applied, signed, solved = stx.results(
        (operator @ rhs, stx.slogdet(operator), stx.solve(operator, rhs))
    )
    unchecked = stx.results(stx.solve(operator, rhs), verify_residuals=False)
    assert all(answer.ok for answer in (applied, signed, solved, unchecked))
    np.testing.assert_array_equal(applied.value, [200.0])
    np.testing.assert_allclose(signed.value, [1.0, np.log(200)])
    np.testing.assert_allclose(solved.value, [0.005])
    np.testing.assert_allclose(unchecked.value, solved.value)


def test_norm_bounds_of_a_unit_triangle_and_an_unknown_part():
    dense = stx.dense(np.eye(3))
    unit = stx.triangular(np.array([[np.nan, np.nan], [2.0, np.nan]]), unit=True)
    assert np.isclose(unit.norm_bound(), 3)
    for unknown in (stx.linear(lambda x: x, (3, 3), float), stx.inv(dense)):
        assert unknown.norm_bound() is None
        assert (dense + unknown).norm_bound() is None


def test_logdet_of_a_downdate_checks_its_small_matrix():
    base = stx.diag(np.ones(3), stx.positive_definite)
    update = stx.low_rank(np.array([[1.0], [0.0], [0.0]]))
    for weight, expected in ((-0.5, stx.Status.OK), (-2.0, stx.Status.VIOLATED)):
        answer = stx.results(stx.logdet(base + weight * update))
        assert answer.status == expected
        if answer.ok:
            assert np.isclose(answer.value, np.log1p(weight))
        else:
            assert np.isnan(answer.value)


@pytest.mark.parametrize("scalar_middle", [False, True])
def test_a_low_rank_updates_inner_and_outer_weights_are_both_dynamic(scalar_middle):
    u = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [1.0, 0.0]])
    U = stx.dense(u)
    rhs = np.array([0.5, 1.0, -2.0, 1.0])
    limits = stx.Limits(max_dense_entries=4)
    plans = []
    for w, s in ((np.array(0.1), np.array(0.3)), (np.array(0.2), np.array(0.6))):
        middle = s * stx.identity(2)
        matrix = s * np.eye(2)
        if not scalar_middle:
            middle = middle + stx.diag(np.array([2.0, 1.0]))
            matrix = matrix + np.diag([2.0, 1.0])
        operator = stx.identity(4) + w * (U @ middle @ U.H)
        determinant = stx.logdet if scalar_middle else stx.slogdet
        queries = (stx.solve(operator, rhs), determinant(operator))
        plan = stx.plan(queries, limits=limits)
        plans.append(plan)
        solution, det = plan.results(queries)
        reference = np.eye(4) + w * u @ matrix @ u.T
        assert solution.ok and det.ok and "woodbury" in plan.explain()
        np.testing.assert_allclose(solution.value, np.linalg.solve(reference, rhs))
        expected = np.linalg.slogdet(reference)
        np.testing.assert_allclose(det.value, expected[1] if scalar_middle else expected)
    assert plans[0] is plans[1]


def test_positive_update_can_repair_an_indefinite_base():
    base = stx.dense(np.diag([-1.0, 2.0]), stx.hermitian)
    matrix = base + 2 * stx.low_rank(np.array([[1.0], [0.0]]))
    answer = stx.results(stx.logdet(matrix))
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.log(2.0))


def test_method_description_shows_only_nondefault_settings():
    assert stx.CG().describe() == "stx.CG()"
    assert (
        stx.CG(rtol=1e-12, preconditioner=None).describe()
        == "stx.CG(rtol=1e-12, preconditioner=None)"
    )
    assert stx.CG(preconditioner=stx.identity(3)).describe() == "stx.CG(preconditioner=<operator>)"


def test_double_inverse_transports_the_promises_its_operand_inherits():
    a = stx.dense(np.eye(3), stx.symmetric)
    positive = stx.inv(stx.assume(stx.inv(a), stx.positive_definite))
    assert same(positive, stx.assume(a, stx.positive_definite))
    unitary = stx.inv(stx.assume(stx.inv(a), stx.unitary, stx.isometric))
    assert same(unitary, stx.assume(a, stx.unitary))
    assert stx.inv(stx.inv(a)) is a


@pytest.mark.parametrize("combine", [stx.kron, stx.block_diag, matmul])
def test_inverse_distributes_the_whole_expressions_invariant_promises(combine):
    a, b = stx.dense(np.eye(2)), stx.diag(np.ones(2))
    original = combine(a, b)
    invariant = (
        stx.hermitian,
        stx.symmetric,
        stx.normal,
        stx.invertible,
        stx.positive_semidefinite,
        stx.positive_definite,
    )
    promised = stx.assume(
        original, *invariant, stx.isometric, stx.full_column_rank, stx.full_row_rank
    )
    expected = stx.assume(stx.inv(original), *invariant)
    assert same(stx.inv(promised), expected)
    assert same(stx.inv(stx.inv(promised)), stx.assume(original, *invariant))
    unitary = stx.assume(original, stx.unitary)
    assert same(stx.inv(unitary), unitary.H)


def test_a_rectangular_product_keeps_the_named_solve_on_its_square_factor():
    matrix = np.arange(6.0).reshape(3, 2)
    coefficient = np.array([[2.0, 0.5], [0.5, 3.0]])
    product = stx.dense(matrix) @ stx.inv(stx.dense(coefficient, stx.positive_definite))
    key = jax.random.key(3)
    method = stx.Hutchinson(4, inner_method=stx.CG(rtol=1e-12))
    query = stx.diagonal(product, method=method, key=key)
    plan = stx.plan(query)
    assert "conjugate_gradients" in plan.explain()
    answer = plan.results(query)
    probes = jax.random.rademacher(key, (2, method.num_probes), np.float64)
    images = matrix @ np.linalg.solve(coefficient, probes)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.mean(probes * images[:2], axis=1))


def test_named_cg_checks_the_residual_of_a_coefficient_containing_an_inverse():
    matrix = np.array([[3.0, 0.2], [0.2, 2.0]])
    diagonal = np.array([2.0, 3.0])
    a = stx.dense(matrix, stx.positive_definite)
    k = stx.assume(a + stx.inv(stx.diag(diagonal, stx.positive_definite)), stx.positive_definite)
    rhs = np.ones(2)
    reference = matrix + np.diag(1 / diagonal)
    for iterations in (0, 2):
        cg = stx.CG(max_iterations=iterations, rtol=1e-12, preconditioner=None)
        query = stx.solve(k, rhs, method=cg)
        plan = stx.plan(query)
        assert any(i.op == "conjugate_gradient" for i in plan._program.body)
        answer = plan.results(query)
        assert np.isfinite(answer.diagnostics.backward_error)
        if iterations == 0:
            assert answer.status == stx.Status.NOT_CONVERGED
            assert np.isnan(answer.value).all()
        else:
            assert answer.ok
            np.testing.assert_allclose(answer.value, np.linalg.solve(reference, rhs))
            assert np.linalg.norm(reference @ answer.value - rhs) <= cg.rtol * np.linalg.norm(rhs)


def test_bound_availability_for_every_operator_kind():
    from structax.algebra.network import TensorSlice
    from structax.functions.compatible import _KernelShift
    from structax.functions.spectral.queries import _MetricMap, _Pencil
    from structax.functions.subspaces import _Frames
    from structax.operators import (
        AppliedFunction,
        BandedLU,
        Factored,
        FixedExpression,
        FunctionVariation,
        MatrixFunction,
        Operator,
        ToeplitzLevinson,
        bounded,
        guard_operator,
    )
    from structax.operators.expressions import ActionVariation
    from structax.structures._semiseparable import SemiseparableQR
    from structax.structures.block_bands import BandedQ
    from structax.structures.sparse_direct import SparseQR
    from structax.structures.sparse_direct.factor import _SparsePermutation
    from structax.structures.sparse_direct.selected_inverse import _SelectedSparseTriangular
    from structax.structures.tiled import _PeriodicSpectrum

    matrix = np.eye(3)
    entries = np.ones(3)
    a, d = stx.dense(matrix), stx.diag(entries)
    lu = BandedLU(entries[None, :], np.arange(3), 0, 0)
    unknown = stx.linear(lambda x: x, (3, 3), matrix.dtype)
    cauchy = stx.structures.cauchy_like(entries, -entries, 2 * matrix, matrix)
    gko = GKOFactor(cauchy, np.arange(3, dtype=np.int32), 2 * matrix, matrix, entries)
    hss_leaf = stx.structures.hss((matrix,), (entries[:, None],))
    kernel = stx.structures.tiled_kernel(lambda x, y: x[:, None] * y[None, :], entries)
    selected = stx.selection(np.array([1, 1]), 3)
    pattern = stx.sparse(entries, np.arange(3), np.arange(3), (3, 3))
    cases = (
        a,
        guard_operator(a, np.int32(stx.Status.OK)),
        stx.as_operator(matrix, out_axes=(0,), in_axes=(1,)),
        TensorSlice(matrix[None, :, :], 0, 0),
        stx.dense(matrix.astype(complex)).real,
        stx.dense(matrix.astype(complex)).imag,
        d,
        stx.identity(3),
        Zero((3, 3)),
        stx.triangular(matrix),
        stx.orthonormal(matrix),
        stx.permutation(np.arange(3)),
        _SparsePermutation(np.arange(3), (0, 1, 2)),
        _PeriodicSpectrum(entries),
        selected,
        pattern,
        stx.sparsity.static_sparse(entries, (0, 1, 2), (0, 1, 2), (3, 3)),
        SparseTriangular(entries, (0, 1, 2), (0, 1, 2), (3, 3)),
        _SelectedSparseTriangular(
            entries, (0, 1, 2), (0, 1, 2), (3, 3), inverse_lower=entries, inverse_upper=entries
        ),
        unknown,
        kernel,
        selected @ kernel,
        stx.multiply(pattern, kernel),
        stx.structures.tiled_kernel(lambda x, y: x[:, None] * y[None, :], entries, bound=3),
        stx.circulant(entries),
        stx.structures.convolution(entries, (3,), boundary="reflect"),
        stx.toeplitz(entries),
        stx.banded([entries], [0]),
        stx.structures.block_banded((matrix[None, :, :],), (0,)),
        BlockBidiagonal(matrix[None, :, :], np.empty((0, 3, 3), dtype=matrix.dtype)),
        BandedQ(np.array([[1.0, 0.0]]), (2, 2), 1),
        stx.state_space.semiseparable(entries, entries[:, None], entries[:, None]),
        stx.state_space.semiseparable_triangular(entries, entries[:, None], entries[:, None]),
        stx.state_space.lti_state_space(d, entries, entries, length=2),
        cauchy,
        gko,
        stx.structures.hodlr((matrix,), ()),
        hss_leaf,
        HODLRFactor((matrix,)),
        HSSULV(
            hss_leaf,
            (),
            (),
            matrix,
            np.arange(3, dtype=np.int32),
            np.array(1.0),
            np.array(0.0),
        ),
        lu,
        ToeplitzLevinson(entries, entries),
        stx.structures.block_toeplitz(np.eye(2)[None, :, :]),
        stx.structures.block_circulant(np.eye(2)[None, :, :]),
        stx.structures.bccb(np.ones((2, 2))),
        stx.structures.bttb(np.ones((3, 3)), shape=(2, 2)),
        stx.state_space.block_causal_state_space(
            np.zeros((1, 1, 1)),
            np.ones((2, 1, 1)),
            np.ones((2, 1, 1)),
            np.ones((2, 1, 1)),
        ),
        SemiseparableQR(
            stx.state_space.semiseparable(entries, entries[:, None], entries[:, None]),
            np.eye(3),
            np.ones((2, 1)),
            np.zeros((2, 1)),
            1,
        ),
        stx.factor(
            stx.assume(
                stx.structures.hss(
                    (2 * np.eye(2), 2 * np.eye(2)),
                    (np.ones((2, 1)) * 0.1, np.ones((2, 1)) * 0.1),
                    b_generators=((np.array([[0.1]]),),),
                ),
                stx.positive_definite,
            ),
            limits=stx.Limits(max_dense_entries=4),
        ).factorization.factors[0],
        SparseQR(
            np.ones(3),
            np.zeros(0),
            np.zeros(0),
            stx.sparsity.analyze_sparse_qr(
                stx.sparsity.static_sparse(entries, (0, 1, 2), (0, 1, 2), (3, 3))
            ),
        ),
        stx.dft(3),
        stx.axis_permutation((2, 3), (1, 0)),
        stx.dst(3),
        stx.dct(3),
        stx.wavelet(4),
        stx.randomized.sparse_sketch((3, 4), key=1),
        stx.symplectic_form(2),
        stx.polar(a),
        stx.partial_trace(stx.dense(np.eye(4)), shape=(2, 2), axes=0),
        stx.cp_unfold((np.ones((2, 2)), np.ones((3, 2))), row_modes=0),
        stx.tucker_unfold(np.ones((2, 2)), (np.eye(2), np.eye(2)), row_modes=0),
        stx.reflective_tridiagonal(3),
        _Pencil(a, d),
        _MetricMap(a, d, d),
        _KernelShift(a, stx.orthonormal(np.ones((3, 1)) / np.sqrt(3))),
        _Frames(stx.orthonormal(matrix), stx.orthonormal(matrix)),
        a + d,
        a @ d,
        stx.kron(a, d),
        stx.rowwise_kron(matrix, matrix),
        stx.block_diag(a, d),
        stx.block([[a, d], [d, a]]),
        stx.multiply(a, a),
        stx.structures.tensor_train((matrix[None, :, :, None],)),
        stx.mapped_direct_sum(stx.dense, matrix[None, :, :]),
        stx.inv(a),
        stx.pinv(a),
        stx.null_space(a),
        Factored(a, lu, np.int32(0)),
        AppliedFunction(a, MatrixFunction("expm")),
        ActionVariation(FixedExpression(stx.inv(a)), stx.inv(a)),
        FunctionVariation(FixedExpression(stx.expm(a)), stx.expm(a)),
        stx.kron(unknown, a),
        stx.mapped_direct_sum(
            lambda m: stx.linear(lambda x, y: y @ x, (3, 3), m.dtype, inputs=(m,)),
            matrix[None, :, :],
        ),
    )

    def concrete_kinds(base):
        for kind in base.__subclasses__():
            if (
                kind.__module__.startswith("structax.")
                and not kind.__module__.startswith("structax.interop.")
                and kind.shape is not Operator.shape
            ):
                yield kind
            yield from concrete_kinds(kind)

    assert {type(a) for a in cases} == set(concrete_kinds(Operator))
    for a in cases:
        assert (a.norm_bound() is not None) == bounded(a), type(a).__name__


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fourier_precision_and_circulant_form(dtype):
    n = 5
    x = np.arange(n, dtype=dtype)
    f = stx.dft(n)
    complex_type = np.promote_types(dtype, np.complex64)
    for transform in (f, f.T, stx.inv(f) @ f):
        value = stx.results(stx.apply(transform, x))
        assert value.ok and value.value.dtype == complex_type
    a = stx.circulant(np.array([4, 0.5, -0.3, 0.4, 0], dtype=dtype))
    rhs = np.column_stack((x, x[::-1]))
    for b in (rhs, (rhs + 0.25j).astype(complex_type)):
        answer = stx.results(stx.solve(a, b))
        assert np.all(answer.ok) and answer.value.dtype == b.dtype
        matrix = a.column[(np.arange(n)[:, None] - np.arange(n)) % n]
        np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, b), rtol=2e-5, atol=1e-6)


def test_false_hermitian_circulant_is_reported_before_real_projection():
    a = stx.circulant(np.array([3.0, 1.0, 0.0]), stx.positive_definite)
    for query in (stx.logdet(a), stx.solve(a, np.ones(3))):
        answer = stx.results(query)
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value).all()


def test_structured_orientations_and_complex_toeplitz_solves():
    import scipy.linalg as la

    column = np.array([5.0, 0.4 + 0.2j, 0.2 - 0.1j, 0.1j])
    row = np.array([17j, 0.5 - 0.25j])
    bottom = column[1:3]
    upper = np.array([1j, 0.2j, -0.25j])
    a = stx.toeplitz(column, stx.positive_definite)
    cases = (
        (a, la.toeplitz(column)),
        (
            stx.toeplitz(column, row=row, n=5),
            la.toeplitz(np.pad(column, (0, 1)), np.pad(row, (0, 3))),
        ),
        (stx.circulant(column), la.circulant(column)),
        (stx.banded([bottom, upper], [-2, 1]), np.diag(bottom, -2) + np.diag(upper, 1)),
    )
    for operator, matrix in cases:
        b = np.arange(2 * len(matrix)).reshape(len(matrix), 2) + 0.5j
        for oriented, expected in orientations(operator, matrix):
            np.testing.assert_allclose(oriented.matvec(b), expected @ b, atol=1e-12)
            if operator is a:
                solved = stx.results(stx.solve(oriented, b))
                assert np.all(solved.ok)
                np.testing.assert_allclose(solved.value, np.linalg.solve(expected, b), atol=1e-12)
    bad = stx.toeplitz(column + 1j, stx.positive_definite)
    assert stx.results(stx.logdet(bad)).status == stx.Status.VIOLATED


def test_stack_requires_unchanged_slices_and_preserves_aliases():
    matrices = np.stack([np.eye(2), 2 * np.eye(2)])
    calls = []

    def blocks(a):
        calls.append(a.shape)
        return stx.dense(a) @ stx.dense(a)

    stacked = stx.mapped_direct_sum(blocks, matrices)
    assert stacked.arrays()[0] is matrices
    assert len(stacked.arrays()) == 1
    for original in (stacked, stacked.H, stx.inv(stacked)):
        parts = original.bind_block((matrices[1],))
        assert parts.shape == (2, 2)
    assert calls == [(2, 2)]
    with pytest.raises(TypeError, match="ShapeOnlyArray"):
        stx.mapped_direct_sum(lambda m: stx.dense(2 * m), matrices)


def test_mixed_bands_keep_the_promoted_diagonal_and_guard_singular_inverse():
    main = np.array([1, 2, 3, 4], np.float32)
    below = np.ones(3, np.complex128)
    lower = stx.banded((main, below), (0, -1))
    answer = stx.results(stx.diagonal(lower))
    assert answer.value.dtype == np.complex128
    np.testing.assert_array_equal(answer.value, main)
    singular = stx.banded((np.array([0.0, 1.0, 1.0, 1.0]), below), (0, -1))
    answer = stx.results(stx.diagonal(stx.inv(singular @ singular.H)))
    assert answer.status == stx.Status.UNRESOLVED
    assert np.all(np.isnan(answer.value))


def test_stack_adjoint_and_inverse_keep_complex_weights_in_their_slots():
    matrices = np.array([[[2.0, 1.0], [0.0, 3.0]], [[1.0, 0.0], [-1.0, 2.0]]])
    weights = np.array([2 + 1j, 1 - 2j])
    a = stx.mapped_direct_sum(lambda w, m: stx.dense(m) * w, weights, matrices)
    _, inputs = separate_inputs((a, a.H, stx.inv(a.H)))
    assert len(inputs) == 2
    assert a.H.shape == (4, 4)
    rhs = np.ones((2, 2))
    result = stx.results(stx.solve(a.H, rhs.ravel()))
    assert result.ok
    reference = np.stack(
        [
            np.linalg.solve((w * m).conj().T, x)
            for w, m, x in zip(weights, matrices, rhs, strict=True)
        ]
    )
    np.testing.assert_allclose(result.value, reference.ravel(), atol=1e-12)


def test_keys_share_slots_only_with_other_keys():
    for key in (jax.random.key(1), jax.random.PRNGKey(1)):
        operator = stx.identity(3)
        eigen = stx.eigvals(operator, k=2, method=stx.Lanczos(), key=key)
        singular = stx.svdvals(operator, k=2, method=stx.Lanczos(), key=key)
        tree, arrays = separate_inputs((eigen, singular))
        assert tree.tree[0].key is tree.tree[1].key
        assert tree.tree[0].key.dtype == "key" and arrays[0] is key
        assert eigen.output_spec({stx.hermitian})[0] == singular.output_spec(set())[0] == (2,)
    key = jax.random.PRNGKey(2)
    tree, arrays = separate_inputs(stx.eigvals(stx.diag(key), key=key))
    assert tree.tree.operator.values.index != tree.tree.key.index
    assert tree.tree.operator.values.dtype == np.uint32
    assert arrays[0] is arrays[1] is key


@pytest.mark.parametrize("transpose", [False, True])
def test_levinson_generators_are_reused_for_solve_and_determinants(transpose):
    from structax.operators import ToeplitzLevinson

    column = (0.4 + 0.2j) ** np.arange(7)
    a = stx.toeplitz(column, stx.positive_definite)
    if transpose:
        a = a.T
    matrix = np.asarray(a.matvec(np.eye(7)))
    rhs = np.arange(14.0).reshape(7, 2)
    queries = (stx.solve(a, rhs), stx.logdet(a))
    assert sum(i.op == "levinson" for i in stx.plan(queries)._program.body) == 1
    saved = stx.factor(a, for_queries=(stx.solve, stx.logdet))
    assert isinstance(saved.factorization, ToeplitzLevinson) and saved.ok
    assert saved.factorization.last.shape == saved.factorization.variances.shape == (7,)
    reused = (stx.solve(saved, rhs), stx.logdet(saved), stx.slogdet(saved), logabsdet(saved))
    plan = stx.plan(reused)
    assert all(i.op != "levinson" for i in plan._program.body)
    x, ld, signed, magnitude = plan.results(reused)
    phase, reference = np.linalg.slogdet(matrix)
    assert all(np.all(r.ok) for r in (x, ld, signed, magnitude))
    np.testing.assert_allclose(x.value, np.linalg.solve(matrix, rhs), atol=2e-14)
    np.testing.assert_allclose(
        (ld.value, *signed.value, magnitude.value), (reference, phase, reference, reference)
    )


def test_exact_zero_and_unresolved_singular_values():
    b = np.array([1.0, -2.0, 3.0])
    exact = stx.results(stx.lstsq(stx.diag(np.array([2j, -1.0, 0.0])), b))
    assert exact.ok
    np.testing.assert_allclose(exact.value, [-0.5j, 2.0, 0.0])
    tiny = stx.diag(np.array([2.0, 1.0, 1e-20]))
    refused = stx.results(stx.lstsq(tiny, b))
    assert refused.status == stx.Status.UNRESOLVED and np.isnan(refused.value).all()
    stated = stx.results(stx.lstsq(tiny, b, rtol=1e-12))
    assert stated.ok
    np.testing.assert_allclose(stated.value, [0.5, -2.0, 0.0])


def test_truncating_a_triangular_core_and_typeless_isometries():
    entries = np.array([[4.0, 1.0], [99.0, 0.001]])
    triangle = stx.triangular(entries, lower=False)
    b = np.array([1.0, 2.0])
    answer = stx.results(stx.lstsq(triangle, b, rtol=1e-2))
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.pinv(np.triu(entries), rcond=1e-2) @ b)

    q = stx.orthonormal(np.eye(4, 3))
    for operator in (q, q.H, stx.identity(3)):
        rhs = np.ones(operator.shape[0], dtype=np.float32)
        query = stx.lstsq(operator, rhs, rtol=0.1)
        plan = stx.plan(query)
        assert all(i.op != "svd" for i in plan._program.body)
        x = plan.results(query)
        assert x.ok
        np.testing.assert_allclose(x.value, operator.H.matvec(rhs))
        if operator.dtype is None:
            assert x.value.dtype == rhs.dtype


def test_kronecker_singular_triplets_and_global_cutoff():
    left = np.diag([1.0, 0.2])
    right = np.diag([1.0, 0.2])
    operator = stx.kron(stx.diag(left.diagonal()), stx.diag(right.diagonal()))
    rhs = np.array([2.0, 1.0, -1.0, 3.0])
    answer = stx.results(stx.lstsq(operator, rhs, rtol=0.1))
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.pinv(np.kron(left, right), rcond=0.1) @ rhs)

    tall = np.array([[1.0, 2.0], [2.0, -1.0], [0.0, 1.0]])
    wide = np.array([[1.0, 0.0, -1.0], [0.0, -2.0, 1.0]])
    operator = stx.kron(stx.dense(tall), stx.dense(wide))
    query = stx.svdvals(operator)
    plan = stx.plan(query)
    assert "isometric_kron" in plan.explain()
    answer = plan.results(query)
    reference = np.linalg.svd(np.kron(tall, wide), compute_uv=False)
    assert answer.ok
    np.testing.assert_allclose(answer.value, reference, atol=1e-14)
    np.testing.assert_array_equal(answer.value[-2:], 0)


def test_matrix_power_domain_depends_on_the_exponent():
    a = stx.diag(np.array([-2.0, 4.0]))
    vector = np.array([1.0, 1.0])
    reciprocal = stx.results(stx.apply(stx.fractional_matrix_power(a, -1), vector))
    assert reciprocal.ok
    np.testing.assert_allclose(reciprocal.value, [-0.5, 0.25])
    for operator, exponent in [(a, 0.5), (stx.diag(np.array([0.0, 2.0])), -2)]:
        answer = stx.results(stx.apply(stx.fractional_matrix_power(operator, exponent), vector))
        assert answer.status == stx.Status.VIOLATED and np.isnan(answer.value).all()
    constant = stx.results(stx.apply(stx.fractional_matrix_power(stx.diag(np.zeros(2)), 0), vector))
    assert constant.ok
    np.testing.assert_array_equal(constant.value, vector)


def test_failed_levinson_factor_guards_later_answers():
    a = stx.toeplitz(np.array([1.0, 2.0, 0.0, 0.0]), stx.positive_definite)
    saved = stx.factor(a, for_queries=(stx.logdet, stx.solve))
    assert saved.status == stx.Status.VIOLATED
    x, (phase, magnitude) = (
        stx.results(stx.solve(saved, np.ones(4))),
        stx.compute(stx.slogdet(saved)),
    )
    assert x.status == stx.Status.VIOLATED
    assert np.isnan(x.value).all() and np.isnan(phase) and np.isnan(magnitude)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("complex_vector", [False, True])
@pytest.mark.parametrize("output_dtype", ["float32", "float64"])
def test_jacobian_uses_model_precision_for_seeds_and_promotes_the_answer(
    transpose, complex_vector, output_dtype
):
    x = jax.numpy.array([1.0, 2.0], dtype="float32")

    def model(point):
        return jax.numpy.stack((point[0] + 2 * point[1], 3 * point[0])).astype(output_dtype)

    jac = stx.jacobian(model, x)
    assert jac.dtype == np.dtype(output_dtype)
    vector = np.array([1 + 2**-30, -0.75])
    if complex_vector:
        vector = vector + 1j * np.array([0.5, 1 + 2**-29])
    answer = stx.results(stx.apply(jac.H if transpose else jac, vector))

    # AD acts at the model's precision even when the query vector is float64.
    matrix = np.array([[1, 2], [3, 0]], dtype="float32")
    expected = (matrix.T if transpose else matrix) @ vector.astype(
        "complex64" if complex_vector else "float32"
    )
    assert answer.ok and answer.value.dtype == vector.dtype
    np.testing.assert_array_equal(answer.value, expected)


def test_default_limit_refuses_to_form_a_gauss_newton_matrix_and_offers_cg():
    x = jax.numpy.linspace(-0.5, 0.5, 8)
    jac = stx.jacobian(jax.numpy.sin, x)
    gram = stx.assume(jac.H @ jac + stx.identity(8), stx.positive_definite)
    rhs = jax.numpy.ones_like(x)
    with pytest.raises(stx.PlanningError) as error:
        stx.plan(stx.solve(gram, rhs))
    assert "64 entries" in str(error.value)
    assert "stx.solve(K, y, method=stx.CG())" in error.value.options
    answer = stx.results(stx.solve(gram, rhs, method=stx.CG()))
    assert answer.ok
    np.testing.assert_allclose(answer.value, 1 / (1 + np.cos(x) ** 2))


@pytest.mark.parametrize("constructor", [stx.jacobian, stx.hessian])
@pytest.mark.parametrize("dtype", ["complex64", "int32", "bool"])
def test_differential_operator_requires_a_real_floating_input(constructor, dtype):
    with pytest.raises(stx.Unsupported, match="real floating input"):
        constructor(lambda point: point, np.ones(2, dtype=dtype))


@pytest.mark.parametrize("constructor", [stx.jacobian, stx.hessian])
@pytest.mark.parametrize("dtype", ["complex64", "int32", "bool"])
def test_differential_operator_requires_a_real_floating_output(constructor, dtype):
    def model(point):
        output = point if constructor is stx.jacobian else point.sum()
        return output.astype(dtype)

    with pytest.raises(stx.Unsupported, match="real floating output"):
        constructor(model, np.ones(2))


@pytest.mark.parametrize("constructor", [stx.jacobian, stx.hessian])
def test_differential_operator_checks_input_and_output_rank(constructor):
    with pytest.raises(ValueError, match="rank 1"):
        constructor(lambda x: x, np.ones((1, 2)))
    with pytest.raises(ValueError, match="output.*shape"):
        constructor(lambda x: x[:, None], np.ones(2))


@pytest.mark.parametrize("constructor", [stx.jacobian, stx.hessian])
@pytest.mark.parametrize("bound_method", [False, True])
def test_differential_operator_reuses_a_callable_with_new_inputs(constructor, bound_method):
    class Model:
        __hash__ = None

        def __call__(self, point, scale):
            value = scale * point**3
            return value if constructor is stx.jacobian else value.sum()

    model = Model()
    v = np.ones(2)
    x = np.array([1.0, 2.0])
    scale = np.array([0.5, 1.5])
    first = stx.apply(constructor(model.__call__ if bound_method else model, x, scale), v)
    second = stx.apply(constructor(model.__call__ if bound_method else model, x + 2, scale * 2), v)
    plan = stx.plan(first)
    assert plan is stx.plan(second)
    expected = 3 * (x + 2) ** 2 if constructor is stx.jacobian else 6 * (x + 2)
    np.testing.assert_allclose(plan(second), expected * (2 * scale))


@pytest.mark.parametrize("prop", [stx.hermitian, stx.symmetric, stx.unitary, stx.positive_definite])
def test_a_promise_must_fit_the_shape(prop):
    with pytest.raises(ValueError, match="requires a square operator"):
        stx.dense(np.ones((2, 3)), prop)
    assert stx.dense(np.ones((3, 2)), stx.isometric).H.shape == (2, 3)
    with pytest.raises(ValueError, match="full column rank"):
        stx.assume(stx.dense(np.ones((2, 3))), stx.isometric)


def test_literal_zero_multiple_has_no_inverse():
    with pytest.raises(ValueError, match="multiplied by zero"):
        stx.solve(0 * stx.identity(2), np.ones(2))
    empty = 0 * stx.identity(0)
    assert stx.inv(empty).shape == (0, 0)
