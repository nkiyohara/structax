"""Soundness and structured algebra, against independent dense references."""

import gc
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.stats import multivariate_t
from support.cases import representative_cases

import structax as stx
from structax.backends import backend_of, canonical_dtype, use_backend
from structax.distributions import Gaussian, StudentT
from structax.ir import Builder, Value, run
from structax.operators import Zero, same
from structax.rules import default_rules, infer
from structax.structures.sparse_direct import static_sparse

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=["numpy", "jax", "torch"])
def array(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")

        def convert(x):
            return torch.from_numpy(np.asarray(x).copy())
    elif request.param == "jax":
        convert = jnp.asarray
    else:
        convert = np.asarray
    with use_backend(request.param):
        yield convert


@pytest.mark.parametrize("checked", [True, False])
@pytest.mark.parametrize("query", ["apply", "quad", "trace", "diagonal", "matrix", "slogdet"])
def test_nonfinite_outputs_are_never_ok(array, checked, query):
    entries = array(np.array([1.0, np.nan]))
    a = stx.diag(entries)
    q = (
        getattr(stx, query)(a, array(np.ones(2)))
        if query in ("apply", "quad")
        else getattr(stx, query)(a)
    )
    answer = stx.compute(q, check=checked, limits=stx.Limits(form=4), return_result=True)
    assert np.all(np.asarray(answer.status) != stx.Status.OK)
    values = answer.value if isinstance(answer.value, tuple) else (answer.value,)
    for value in values:
        assert np.all(np.isnan(np.asarray(value)))


@pytest.mark.parametrize("query", ["apply", "quad"])
def test_finite_guard_is_per_column(array, query):
    a = stx.diag(array(np.ones(2)))
    b = array(np.array([[1.0, np.nan, 1e200], [2.0, 3.0, 1e200]]))
    if query == "apply":
        a = a * 1e200
    with np.errstate(over="ignore", invalid="ignore"):
        answer = stx.compute(getattr(stx, query)(a, b), check=False, return_result=True)
    np.testing.assert_array_equal(
        answer.status, [stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.UNRESOLVED]
    )
    assert np.all(np.isfinite(np.asarray(answer.value)[..., 0]))
    assert np.all(np.isnan(np.asarray(answer.value)[..., 1:]))


@pytest.mark.parametrize("query", ["apply", "quad", "trace", "diagonal"])
def test_randomized_finiteness_invariant(array, query):
    rng = np.random.default_rng(728)
    for _ in range(8):
        entries = rng.choice([0.0, 1.0, 1e200, 1e308, np.nan, np.inf], 3)
        a = stx.diag(array(entries)) * 2
        q = (
            getattr(stx, query)(a, array(rng.choice([1.0, 1e200, np.nan], 3)))
            if query in ("apply", "quad")
            else getattr(stx, query)(a)
        )
        with np.errstate(over="ignore", invalid="ignore"):
            answer = stx.compute(q, check=False, return_result=True)
        assert np.all(np.isfinite(np.asarray(answer.value))) or np.all(
            np.asarray(answer.status) != stx.Status.OK
        )


@pytest.mark.parametrize("form", ["precision", "covariance", "canonical"])
def test_integer_gaussian_promotes_before_arithmetic(array, form):
    operator = stx.diag(array(np.array([2], dtype=np.int32)))
    mean = array(np.array([-100000], dtype=np.int32))
    x = array(np.array([100000], dtype=np.int32))
    if form == "covariance":
        distribution = Gaussian.from_covariance(operator, mean)
        precision = 0.5
    else:
        args = (
            {"mean": mean}
            if form == "precision"
            else {"linear": array(np.array([-200000], dtype=np.int32))}
        )
        distribution = Gaussian.from_precision(operator, **args)
        precision = 2.0
    answer = distribution.log_prob(x, return_result=True)
    reference = -0.5 * (precision * 200000.0**2 - np.log(precision) + np.log(2 * np.pi))
    assert np.all(np.asarray(answer.ok))
    np.testing.assert_allclose(answer.value, reference, rtol=2e-6)
    assert canonical_dtype(distribution.mean()).kind == "f"


def test_integer_condition_accumulates_in_floating_precision(array):
    operator = stx.diag(array(np.array([2], dtype=np.int32)))
    distribution = Gaussian.from_precision(operator, mean=array(np.array([100000], dtype=np.int32)))
    observation = stx.dense(array(np.array([[100000]], dtype=np.int32)))
    posterior = distribution.condition(
        observation, array(np.array([100000], dtype=np.int32)), noise=1.0
    )
    np.testing.assert_allclose(
        posterior.mean(return_result=True).unwrap(), [(200000.0 + 1e10) / (2 + 1e10)], rtol=2e-6
    )


@pytest.mark.parametrize("inverse", [False, True])
def test_integer_student_t_before_subtraction(array, inverse):
    operator = stx.diag(array(np.array([2], dtype=np.int32)))
    loc = array(np.array([-100000], dtype=np.int32))
    factory = StudentT.from_inverse_scale if inverse else StudentT.from_scale
    distribution = factory(5.0, operator, loc=loc)
    answer = distribution.log_prob(array(np.array([100000], dtype=np.int32)), return_result=True)
    reference = multivariate_t(loc=[-100000], shape=[[0.5 if inverse else 2.0]], df=5).logpdf(
        [100000]
    )
    np.testing.assert_allclose(answer.unwrap(), reference, rtol=2e-6)


@pytest.mark.parametrize(
    "entries",
    [
        [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0]],
        [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 2.0]],
        [[1.0 + 2j, 3.0, 0.0], [0.0, -4j, 2.0], [0.0, 0.0, -3.0]],
    ],
)
def test_general_eigvals_from_schur(array, entries):
    entries = np.asarray(entries)
    a = stx.dense(array(entries))
    answer = stx.compute(stx.eigvals(a), return_result=True)
    expected = np.linalg.eigvals(entries).astype(complex)
    order = np.lexsort((-expected.imag, -expected.real, -np.abs(expected)))
    np.testing.assert_allclose(answer.unwrap(), expected[order], rtol=1e-10, atol=1e-10)
    assert "eigvals_from_schur" in str(stx.explain(stx.eigvals(a)))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_ssa_dead_intermediates_released_before_last_step(backend, monkeypatch):
    array = np.asarray if backend == "numpy" else pytest.importorskip("torch").as_tensor
    with use_backend(backend):
        x = Value((4,), np.dtype("float64"))
        with Builder((x,)) as builder:
            y = x
            for _ in range(20):
                y = y + 1.0
            program = builder.finish(y)
        data = array(np.arange(4.0))
        engine = backend_of(data)
        add = engine.kernels["add"]
        references = []

        def tracked(left, right):
            if len(references) == 19:
                gc.collect()
                assert all(ref() is None for ref in references[:-1])
                assert references[-1]() is left
            result = add(left, right)
            references.append(weakref.ref(result))
            return result

        monkeypatch.setitem(engine.kernels, "add", tracked)
        (answer,) = run(program, (data,), engine)
        np.testing.assert_allclose(answer.value, np.arange(4.0) + 20.0)
        assert len(references) == 20
        assert references[-1]() is answer.value


def test_skew_hermitian_facts_and_actions(array):
    entries = np.array([[1j, 2.0 + 1j], [-2.0 + 1j, -3j]])
    s = stx.dense(array(entries), stx.skew_hermitian)
    one = stx.identity(2)
    assert same(s.H, -s)
    assert stx.normal in infer(s, default_rules)
    for expression in (-s, 2 * s):
        assert stx.skew_hermitian in infer(expression, default_rules)
    basis = stx.dense(array(np.array([[1.0, 2.0], [3.0, 1.0]])))
    assert stx.skew_hermitian in infer(basis @ s @ basis.H, default_rules)
    assert stx.hermitian in infer(1j * s, default_rules)
    for shifted in (one + s, one - s, one + 2 * s, one - 2 * s):
        assert stx.invertible in infer(shifted, default_rules)
    cayley = stx.inv(one - s) @ (one + s)
    for expression, expected in (
        (stx.exp(s), expm(entries)),
        (cayley, np.linalg.solve(np.eye(2) - entries, np.eye(2) + entries)),
        (
            stx.inv(one - 2 * s) @ (one + 2 * s),
            np.linalg.solve(np.eye(2) - 2 * entries, np.eye(2) + 2 * entries),
        ),
    ):
        assert stx.unitary in infer(expression, default_rules)
        value = np.asarray(stx.compute(stx.matrix(expression), return_result=True).unwrap())
        np.testing.assert_allclose(value, expected, atol=1e-10)
        np.testing.assert_allclose(value.conj().T @ value, np.eye(2), atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize(
    "kind", ["dense", "diagonal", "sum", "product", "kron", "block", "block_diag", "low_rank"]
)
def test_operator_components_and_conjugation(array, kind):
    x = np.array([[1.0 + 2j, 3.0 - 1j], [2j, 4.0 + 3j]])
    y = np.array([[2.0 - 1j, 1.0 + 3j], [1.0, 3.0 - 2j]])
    a, b = stx.dense(array(x)), stx.dense(array(y))
    if kind == "diagonal":
        a, expected = stx.diag(array(x.diagonal())), np.diag(x.diagonal())
    elif kind == "sum":
        a, expected = (2.0 + 3j) * a - b, (2.0 + 3j) * x - y
    elif kind == "product":
        a, expected = a @ b, x @ y
    elif kind == "kron":
        a, expected = stx.kron(a, b), np.kron(x, y)
    elif kind == "block":
        a, expected = stx.block([[a, b], [b, a]]), np.block([[x, y], [y, x]])
    elif kind == "block_diag":
        a, expected = stx.block_diag(a, b), np.block([[x, np.zeros_like(x)], [np.zeros_like(x), y]])
    elif kind == "low_rank":
        a, expected = stx.low_rank(array(x)), x @ x.conj().T
    else:
        expected = x
    assert same(a.conj().conj(), a)
    vector = np.arange(a.shape[1]) + 1j
    for operator, reference in (
        (a.conj(), expected.conj()),
        (a.real, expected.real),
        (a.imag, expected.imag),
        (a.H.real, expected.conj().T.real),
        (a.T.imag, expected.T.imag),
    ):
        np.testing.assert_allclose(operator.matvec(array(vector)), reference @ vector, atol=1e-10)
        answer = stx.compute(
            stx.matrix(operator), limits=stx.Limits(form=expected.size), return_result=True
        )
        np.testing.assert_allclose(answer.unwrap(), reference, atol=1e-10)
    assert a.real.real is not None
    assert same(a.real.conj(), a.real)


def test_real_components_simplify_without_work(array):
    a = stx.dense(array(np.eye(3)))
    assert a.real is a
    assert a.conj() is a
    assert isinstance(a.imag, Zero)
    np.testing.assert_array_equal(
        stx.compute(stx.diagonal(a.imag), limits=stx.Limits(form=0), return_result=True).unwrap(), 0
    )


@pytest.mark.parametrize("normalized", [False, True])
def test_diagonal_congruence_and_root_thin_solves(array, normalized):
    rng = np.random.default_rng(20)
    n, r = 12, 2
    b = rng.normal(size=(n, r)) + 1j * rng.normal(size=(n, r))
    lower = np.tril(rng.normal(size=(n, n))) + 5 * np.eye(n)
    k = lower @ lower.T
    basis = stx.dense(array(b))
    root = stx.triangular(array(lower))
    covariance = (root @ root.H) if normalized else stx.dense(array(k), stx.positive_definite)
    expression = basis.H @ stx.inv(covariance) @ basis
    expected = b.conj().T @ np.linalg.solve(k, b)
    answer = stx.compute(stx.matrix(expression), limits=stx.Limits(form=r * r), return_result=True)
    np.testing.assert_allclose(answer.unwrap(), expected, rtol=1e-10, atol=1e-10)
    assert "congruence_through_root" in str(
        stx.explain(stx.matrix(expression), limits=stx.Limits(form=r * r))
    )
    diagonal = stx.compute(
        stx.diagonal(basis.H @ (root @ root.H) @ basis),
        limits=stx.Limits(form=0),
        return_result=True,
    )
    np.testing.assert_allclose(
        diagonal.unwrap(), np.diag(b.conj().T @ k @ b), rtol=1e-10, atol=1e-10
    )
    cost = stx.cost(stx.matrix(expression), limits=stx.Limits(form=r * r))
    assert (
        int(cost.factor.flops + sum(w.flops for w in cost.queries.values()) + cost.checks.flops)
        < 4 * n**3
    )
    with pytest.raises(stx.PlanningError):
        stx.plan(stx.matrix(expression), limits=stx.Limits(form=r * r - 1))


@pytest.mark.parametrize("kind", ["dense", "diagonal", "banded", "sparse"])
@pytest.mark.parametrize("valid", [False, True])
def test_diagonal_dominance_checked_in_linear_storage_work(array, kind, valid):
    diagonal = np.array([4.0, 5.0, 6.0]) if valid else np.array([0.0, 1.0, 0.0])
    off = np.ones(2)
    entries = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
    if kind == "dense":
        a = stx.dense(array(entries), stx.diagonally_dominant)
    elif kind == "diagonal":
        a = stx.diag(array(diagonal), stx.diagonally_dominant)
    elif kind == "banded":
        a = stx.banded(tuple(map(array, (off, diagonal, off))), (-1, 0, 1), stx.diagonally_dominant)
    else:
        rows, cols = np.nonzero(np.ones_like(entries))
        a = static_sparse(
            array(entries[rows, cols]),
            tuple(rows),
            tuple(cols),
            entries.shape,
            stx.diagonally_dominant,
        )
    answer = stx.compute(a @ array(np.ones(3)), check=False, return_result=True)
    assert np.all(np.asarray(answer.status) == (stx.Status.OK if valid else stx.Status.VIOLATED))
    assert stx.invertible in infer(a, default_rules)
    assert stx.diagonally_dominant in infer(2 * a, default_rules)


def test_gershgorin_facts_and_transpose_does_not_preserve_row_dominance(array):
    entries = np.array([[4.0, 1.0], [1.0, 3.0]])
    a = stx.dense(array(entries), stx.diagonally_dominant, stx.hermitian, stx.positive_diagonal)
    assert stx.positive_definite in infer(a, default_rules)
    np.testing.assert_allclose(
        stx.compute(stx.solve(a, array(np.ones(2))), return_result=True).unwrap(),
        np.linalg.solve(entries, np.ones(2)),
    )
    permutation = stx.permutation(array(np.array([1, 0])))
    assert stx.diagonally_dominant in infer(permutation @ a @ permutation.H, default_rules)
    asymmetric = stx.dense(array(np.array([[2.0, 1.0], [3.0, 4.0]])), stx.diagonally_dominant)
    assert stx.diagonally_dominant not in infer(asymmetric.T, default_rules)
    assert stx.diagonally_dominant in infer(asymmetric.conj(), default_rules)


@pytest.mark.parametrize("query", ["diagonal", "trace"])
def test_components_keep_structured_entry_queries(array, query):
    entries = np.array([1.0 + 2j, 3.0 - 4j, 5.0 + 6j])
    off = np.array([2j, 1j])
    a = stx.banded((array(entries), array(off)), (0, 1))
    for component, values in ((a.real, entries.real), (a.imag, entries.imag)):
        expected = values if query == "diagonal" else values.sum()
        answer = stx.compute(
            getattr(stx, query)(component), limits=stx.Limits(form=0), return_result=True
        )
        np.testing.assert_allclose(answer.unwrap(), expected)


def test_weak_complex_dtype_components_are_real(array):
    fourier = stx.fourier(3)
    matrix = np.exp(-2j * np.pi * np.arange(3)[:, None] * np.arange(3) / 3) / np.sqrt(3)
    for a, expected in ((fourier.real, matrix.real), (fourier.imag, matrix.imag)):
        answer = stx.compute(a @ array(np.ones(3)), return_result=True)
        assert canonical_dtype(answer.value).kind == "f"
        np.testing.assert_allclose(answer.unwrap(), expected @ np.ones(3), atol=1e-10)


def test_components_jit_and_derivatives():
    a = jnp.array([[1.0 + 2j, 3.0 - 4j], [5.0 + 6j, 7.0 - 8j]])
    x = jnp.array([2.0, 3.0])

    def f(entries):
        return jnp.sum(stx.compute(stx.dense(entries).real @ x))

    np.testing.assert_allclose(jax.jit(f)(a), np.sum(np.asarray(a).real @ x))
    np.testing.assert_allclose(jax.grad(f)(a), np.broadcast_to(x, a.shape))


def test_integer_query_keeps_integer_dtype(array):
    a = stx.dense(array(np.eye(2, dtype=np.int32)))
    answer = stx.compute(stx.matrix(a), return_result=True)
    assert canonical_dtype(answer.value).kind in "iu"
    np.testing.assert_array_equal(answer.unwrap(), np.eye(2, dtype=np.int32))


def test_sparse_dominance_coalesces_before_absolute_values(array):
    # Duplicate off-diagonal entries cancel, and a duplicate diagonal adds.
    a = static_sparse(
        array(np.array([1.0, 1.0, 100.0, -100.0, 3.0])),
        (0, 0, 0, 0, 1),
        (0, 0, 1, 1, 1),
        (2, 2),
        stx.diagonally_dominant,
    )
    answer = stx.compute(a @ array(np.ones(2)), return_result=True)
    np.testing.assert_allclose(answer.unwrap(), [2.0, 3.0])
    assert a.conj() is a


@pytest.mark.parametrize(
    *representative_cases(
        ("kind", ["dense", "diagonal", "sum", "product", "kron", "block", "block_diag", "low_rank"])
    )
)
def test_operator_components_and_conjugation_smoke(array, kind):
    test_operator_components_and_conjugation(array, kind)
