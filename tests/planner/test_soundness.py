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
from structax.api import default_rules
from structax.backends import backend_of, canonical_dtype, use_backend
from structax.distributions import Gaussian, StudentT
from structax.families.sparse.direct import static_sparse
from structax.ir import Builder, Value, run
from structax.operators import Zero, same
from structax.rules import infer


@pytest.mark.parametrize("checked", [True, False])
@pytest.mark.parametrize(
    "query", ["apply", "quadratic_form", "trace", "diagonal", "dense_entries", "slogdet"]
)
def test_nonfinite_outputs_are_never_ok(backend, checked, query):
    entries = backend.array(np.array([1.0, np.nan]))
    a = stx.diag(entries)
    q = (
        getattr(stx, query)(a, backend.array(np.ones(2)))
        if query in ("apply", "quadratic_form")
        else getattr(stx.linalg if query == "dense_entries" else stx, query)(a)
    )
    answer = stx.results(q, verify_residuals=checked, limits=stx.Limits(max_dense_entries=4))
    assert np.all(np.asarray(answer.status) != stx.Status.OK)
    values = answer.value if isinstance(answer.value, tuple) else (answer.value,)
    for value in values:
        assert np.all(np.isnan(np.asarray(value)))


@pytest.mark.parametrize("query", ["apply", "quadratic_form"])
def test_finite_guard_is_per_column(backend, query):
    a = stx.diag(backend.array(np.ones(2)))
    b = backend.array(np.array([[1.0, np.nan, 1e200], [2.0, 3.0, 1e200]]))
    if query == "apply":
        a = a * 1e200
    with np.errstate(over="ignore", invalid="ignore"):
        answer = stx.results(getattr(stx, query)(a, b), verify_residuals=False)
    np.testing.assert_array_equal(
        answer.status, [stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.UNRESOLVED]
    )
    assert np.all(np.isfinite(np.asarray(answer.value)[..., 0]))
    assert np.all(np.isnan(np.asarray(answer.value)[..., 1:]))


@pytest.mark.parametrize("query", ["apply", "quadratic_form", "trace", "diagonal"])
def test_randomized_finiteness_invariant(backend, query):
    rng = np.random.default_rng(728)
    for _ in range(8):
        entries = rng.choice([0.0, 1.0, 1e200, 1e308, np.nan, np.inf], 3)
        a = stx.diag(backend.array(entries)) * 2
        q = (
            getattr(stx, query)(a, backend.array(rng.choice([1.0, 1e200, np.nan], 3)))
            if query in ("apply", "quadratic_form")
            else getattr(stx, query)(a)
        )
        with np.errstate(over="ignore", invalid="ignore"):
            answer = stx.results(q, verify_residuals=False)
        assert np.all(np.isfinite(np.asarray(answer.value))) or np.all(
            np.asarray(answer.status) != stx.Status.OK
        )


@pytest.mark.parametrize("form", ["precision", "covariance", "canonical"])
def test_integer_gaussian_promotes_before_arithmetic(backend, form):
    operator = stx.diag(backend.array(np.array([2], dtype=np.int32)))
    mean = backend.array(np.array([-100000], dtype=np.int32))
    x = backend.array(np.array([100000], dtype=np.int32))
    if form == "covariance":
        distribution = Gaussian.from_covariance(operator, mean=mean)
        precision = 0.5
    else:
        args = (
            {"mean": mean}
            if form == "precision"
            else {"linear": backend.array(np.array([-200000], dtype=np.int32))}
        )
        distribution = Gaussian.from_precision(operator, **args)
        precision = 2.0
    answer = distribution.log_prob.results(x)
    reference = -0.5 * (precision * 200000.0**2 - np.log(precision) + np.log(2 * np.pi))
    assert np.all(np.asarray(answer.ok))
    np.testing.assert_allclose(answer.value, reference, rtol=2e-6)
    assert canonical_dtype(distribution.mean()).kind == "f"


def test_integer_condition_accumulates_in_floating_precision(backend):
    operator = stx.diag(backend.array(np.array([2], dtype=np.int32)))
    distribution = Gaussian.from_precision(
        operator, mean=backend.array(np.array([100000], dtype=np.int32))
    )
    observation = stx.dense(backend.array(np.array([[100000]], dtype=np.int32)))
    posterior = distribution.condition(
        observation, backend.array(np.array([100000], dtype=np.int32)), noise=1.0
    )
    np.testing.assert_allclose(
        posterior.mean(errors="raise"), [(200000.0 + 1e10) / (2 + 1e10)], rtol=2e-6
    )


@pytest.mark.parametrize("inverse", [False, True])
def test_integer_student_t_before_subtraction(backend, inverse):
    operator = stx.diag(backend.array(np.array([2], dtype=np.int32)))
    loc = backend.array(np.array([-100000], dtype=np.int32))
    factory = StudentT.from_inverse_scale if inverse else StudentT.from_scale
    distribution = factory(5.0, operator, loc=loc)
    answer = distribution.log_prob(
        backend.array(np.array([100000], dtype=np.int32)), errors="raise"
    )
    reference = multivariate_t(loc=[-100000], shape=[[0.5 if inverse else 2.0]], df=5).logpdf(
        [100000]
    )
    np.testing.assert_allclose(answer, reference, rtol=2e-6)


@pytest.mark.parametrize(
    "entries",
    [
        [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0]],
        [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 2.0]],
        [[1.0 + 2j, 3.0, 0.0], [0.0, -4j, 2.0], [0.0, 0.0, -3.0]],
    ],
)
def test_general_eigvals_from_schur(backend, entries):
    entries = np.asarray(entries)
    a = stx.dense(backend.array(entries))
    answer = stx.compute(stx.eigvals(a), errors="raise")
    expected = np.linalg.eigvals(entries).astype(complex)
    order = np.lexsort((-expected.imag, -expected.real, -np.abs(expected)))
    np.testing.assert_allclose(answer, expected[order], rtol=1e-10, atol=1e-10)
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

        monkeypatch.setattr(engine, "kernels", {**engine.kernels, "add": tracked})
        (answer,) = run(program, (data,), engine)
        np.testing.assert_allclose(answer.value, np.arange(4.0) + 20.0)
        assert len(references) == 20
        assert references[-1]() is answer.value


def test_skew_hermitian_facts_and_actions(backend):
    entries = np.array([[1j, 2.0 + 1j], [-2.0 + 1j, -3j]])
    s = stx.dense(backend.array(entries), stx.properties.skew_hermitian)
    one = stx.identity(2)
    assert same(s.H, -s)
    assert stx.properties.normal in infer(s, default_rules)
    for expression in (-s, 2 * s):
        assert stx.properties.skew_hermitian in infer(expression, default_rules)
    basis = stx.dense(backend.array(np.array([[1.0, 2.0], [3.0, 1.0]])))
    assert stx.properties.skew_hermitian in infer(basis @ s @ basis.H, default_rules)
    assert stx.hermitian in infer(1j * s, default_rules)
    for shifted in (one + s, one - s, one + 2 * s, one - 2 * s):
        assert stx.invertible in infer(shifted, default_rules)
    cayley = stx.inv(one - s) @ (one + s)
    for expression, expected in (
        (stx.expm(s), expm(entries)),
        (cayley, np.linalg.solve(np.eye(2) - entries, np.eye(2) + entries)),
        (
            stx.inv(one - 2 * s) @ (one + 2 * s),
            np.linalg.solve(np.eye(2) - 2 * entries, np.eye(2) + 2 * entries),
        ),
    ):
        assert stx.properties.unitary in infer(expression, default_rules)
        value = np.asarray(stx.compute(stx.linalg.dense_entries(expression), errors="raise"))
        np.testing.assert_allclose(value, expected, atol=1e-10)
        np.testing.assert_allclose(value.conj().T @ value, np.eye(2), atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize(
    "kind", ["dense", "diagonal", "sum", "product", "kron", "block", "block_diag", "low_rank"]
)
def test_operator_components_and_conjugation(backend, kind):
    x = np.array([[1.0 + 2j, 3.0 - 1j], [2j, 4.0 + 3j]])
    y = np.array([[2.0 - 1j, 1.0 + 3j], [1.0, 3.0 - 2j]])
    a, b = stx.dense(backend.array(x)), stx.dense(backend.array(y))
    if kind == "diagonal":
        a, expected = stx.diag(backend.array(x.diagonal())), np.diag(x.diagonal())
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
        a, expected = stx.low_rank(backend.array(x)), x @ x.conj().T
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
        np.testing.assert_allclose(
            operator.matvec(backend.array(vector)), reference @ vector, atol=1e-10
        )
        answer = stx.compute(
            stx.linalg.dense_entries(operator),
            limits=stx.Limits(max_dense_entries=expected.size),
            errors="raise",
        )
        np.testing.assert_allclose(answer, reference, atol=1e-10)
    assert same(a.real.real, a.real)
    assert same(a.real.conj(), a.real)


def test_real_components_simplify_without_work(backend):
    a = stx.dense(backend.array(np.eye(3)))
    assert a.real is a
    assert a.conj() is a
    assert isinstance(a.imag, Zero)
    np.testing.assert_array_equal(
        stx.compute(stx.diagonal(a.imag), limits=stx.Limits(max_dense_entries=0), errors="raise"), 0
    )


@pytest.mark.parametrize("normalized", [False, True])
def test_diagonal_congruence_and_root_thin_solves(backend, normalized):
    rng = np.random.default_rng(20)
    n, r = 12, 2
    b = rng.normal(size=(n, r)) + 1j * rng.normal(size=(n, r))
    lower = np.tril(rng.normal(size=(n, n))) + 5 * np.eye(n)
    k = lower @ lower.T
    basis = stx.dense(backend.array(b))
    root = stx.triangular(backend.array(lower))
    covariance = (
        (root @ root.H) if normalized else stx.dense(backend.array(k), stx.positive_definite)
    )
    expression = basis.H @ stx.inv(covariance) @ basis
    expected = b.conj().T @ np.linalg.solve(k, b)
    answer = stx.compute(
        stx.linalg.dense_entries(expression),
        limits=stx.Limits(max_dense_entries=r * r),
        errors="raise",
    )
    np.testing.assert_allclose(answer, expected, rtol=1e-10, atol=1e-10)
    assert "congruence_through_sqrt_factor" in str(
        stx.explain(
            stx.linalg.dense_entries(expression), limits=stx.Limits(max_dense_entries=r * r)
        )
    )
    diagonal = stx.compute(
        stx.diagonal(basis.H @ (root @ root.H) @ basis),
        errors="raise",
        limits=stx.Limits(max_dense_entries=0),
    )
    np.testing.assert_allclose(diagonal, np.diag(b.conj().T @ k @ b), rtol=1e-10, atol=1e-10)
    cost = stx.cost(
        stx.linalg.dense_entries(expression), limits=stx.Limits(max_dense_entries=r * r)
    )
    assert (
        int(cost.factor.flops + sum(w.flops for w in cost.queries.values()) + cost.checks.flops)
        < 4 * n**3
    )
    with pytest.raises(stx.PlanningError):
        stx.plan(
            stx.linalg.dense_entries(expression), limits=stx.Limits(max_dense_entries=r * r - 1)
        )


@pytest.mark.parametrize("kind", ["dense", "diagonal", "banded", "sparse"])
@pytest.mark.parametrize("valid", [False, True])
def test_diagonal_dominance_checked_in_linear_storage_work(backend, kind, valid):
    diagonal = np.array([4.0, 5.0, 6.0]) if valid else np.array([0.0, 1.0, 0.0])
    off = np.ones(2)
    entries = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
    if kind == "dense":
        a = stx.dense(backend.array(entries), stx.properties.diagonally_dominant)
    elif kind == "diagonal":
        a = stx.diag(backend.array(diagonal), stx.properties.diagonally_dominant)
    elif kind == "banded":
        a = stx.banded(
            tuple(map(backend.array, (off, diagonal, off))),
            (-1, 0, 1),
            stx.properties.diagonally_dominant,
        )
    else:
        rows, cols = np.nonzero(np.ones_like(entries))
        a = static_sparse(
            backend.array(entries[rows, cols]),
            tuple(rows),
            tuple(cols),
            entries.shape,
            stx.properties.diagonally_dominant,
        )
    answer = stx.results(a @ backend.array(np.ones(3)), verify_residuals=False)
    assert np.all(np.asarray(answer.status) == (stx.Status.OK if valid else stx.Status.VIOLATED))
    assert stx.invertible in infer(a, default_rules)
    assert stx.properties.diagonally_dominant in infer(2 * a, default_rules)


def test_gershgorin_facts_and_transpose_does_not_preserve_row_dominance(backend):
    entries = np.array([[4.0, 1.0], [1.0, 3.0]])
    a = stx.dense(
        backend.array(entries),
        stx.properties.diagonally_dominant,
        stx.hermitian,
        stx.properties.positive_diagonal,
    )
    assert stx.positive_definite in infer(a, default_rules)
    np.testing.assert_allclose(
        stx.compute(stx.solve(a, backend.array(np.ones(2))), errors="raise"),
        np.linalg.solve(entries, np.ones(2)),
    )
    permutation = stx.permutation(backend.array(np.array([1, 0])))
    assert stx.properties.diagonally_dominant in infer(
        permutation @ a @ permutation.H, default_rules
    )
    asymmetric = stx.dense(
        backend.array(np.array([[2.0, 1.0], [3.0, 4.0]])), stx.properties.diagonally_dominant
    )
    assert stx.properties.diagonally_dominant not in infer(asymmetric.T, default_rules)
    assert stx.properties.diagonally_dominant in infer(asymmetric.conj(), default_rules)


@pytest.mark.parametrize("query", ["diagonal", "trace"])
def test_components_keep_structured_entry_queries(backend, query):
    entries = np.array([1.0 + 2j, 3.0 - 4j, 5.0 + 6j])
    off = np.array([2j, 1j])
    a = stx.banded((backend.array(entries), backend.array(off)), (0, 1))
    for component, values in ((a.real, entries.real), (a.imag, entries.imag)):
        expected = values if query == "diagonal" else values.sum()
        answer = stx.compute(
            getattr(stx, query)(component), limits=stx.Limits(max_dense_entries=0), errors="raise"
        )
        np.testing.assert_allclose(answer, expected)


def test_weak_complex_dtype_components_are_real(backend):
    fourier = stx.structures.dft(3)
    matrix = np.exp(-2j * np.pi * np.arange(3)[:, None] * np.arange(3) / 3) / np.sqrt(3)
    for a, expected in ((fourier.real, matrix.real), (fourier.imag, matrix.imag)):
        answer = stx.compute(a @ backend.array(np.ones(3)), errors="raise")
        assert canonical_dtype(answer).kind == "f"
        np.testing.assert_allclose(answer, expected @ np.ones(3), atol=1e-10)


def test_components_jit_and_derivatives():
    a = jnp.array([[1.0 + 2j, 3.0 - 4j], [5.0 + 6j, 7.0 - 8j]])
    x = jnp.array([2.0, 3.0])

    def f(entries):
        return jnp.sum(stx.compute(stx.dense(entries).real @ x))

    np.testing.assert_allclose(jax.jit(f)(a), np.sum(np.asarray(a).real @ x))
    np.testing.assert_allclose(jax.grad(f)(a), np.broadcast_to(x, a.shape))


def test_integer_query_keeps_integer_dtype(backend):
    a = stx.dense(backend.array(np.eye(2, dtype=np.int32)))
    answer = stx.compute(stx.linalg.dense_entries(a), errors="raise")
    assert canonical_dtype(answer).kind in "iu"
    np.testing.assert_array_equal(answer, np.eye(2, dtype=np.int32))


def test_sparse_dominance_coalesces_before_absolute_values(backend):
    # Duplicate off-diagonal entries cancel, and a duplicate diagonal adds.
    a = static_sparse(
        backend.array(np.array([1.0, 1.0, 100.0, -100.0, 3.0])),
        (0, 0, 0, 0, 1),
        (0, 0, 1, 1, 1),
        (2, 2),
        stx.properties.diagonally_dominant,
    )
    answer = stx.compute(a @ backend.array(np.ones(2)), errors="raise")
    np.testing.assert_allclose(answer, [2.0, 3.0])
    assert a.conj() is a


@pytest.mark.parametrize(
    *representative_cases(
        ("kind", ["dense", "diagonal", "sum", "product", "kron", "block", "block_diag", "low_rank"])
    )
)
def test_operator_components_and_conjugation_smoke(backend, kind):
    test_operator_components_and_conjugation(backend, kind)


def test_checked_banded_solve_for_a_smooth_rhs_with_large_stiffness():
    """The constant mode of I + τ DᴴD has unit gain even when τ is large."""
    n, tau = 16, 1e7
    diagonal = 1 + tau * np.r_[1.0, np.full(n - 2, 2.0), 1.0]
    off = np.full(n - 1, -tau)
    with stx.use_backend("numpy"):
        op = stx.banded((off, diagonal, off), (-1, 0, 1), stx.positive_definite)
        bounds = op.norm_bounds()
        reference = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
        assert bounds.lower == 1 + 2 * tau
        assert bounds.lower <= np.linalg.norm(reference, 2) <= bounds.upper
        rhs = np.ones(n)
        result = stx.results(stx.inv(op) @ rhs, limits=stx.Limits(max_dense_entries=0))
        assert result.ok
        np.testing.assert_allclose(result.value, rhs, atol=1e-8, rtol=0)
        # Raw records with overlapping support cannot use that lower bound.
        duplicate = stx.operators.Banded((diagonal, -diagonal), (0, 0))
        assert duplicate.norm_bounds().lower is None


def test_gram_norm_uses_the_same_input_and_accounts_for_cancellation(backend):
    # The constant direction can carry more energy than any single coordinate.
    entries = np.full((12, 3), 1 + 2j)
    entries[::2] *= -1j
    u = backend.array(entries)
    op = stx.low_rank(u)
    norm = np.linalg.norm(entries @ entries.conj().T, 2)
    np.testing.assert_allclose(op.norm_bounds().lower, norm)
    np.testing.assert_allclose(stx.low_rank(stx.dense(u).H).norm_bounds().lower, norm / 2)
    # Equal entries in independent inputs give no reusable Gram identity.
    assert stx.low_rank(u, backend.array(entries.copy())).norm_bounds().lower is None
    assert stx.low_rank(u, -u).norm_bounds().lower is None
    shifted = stx.diag(backend.array(np.full(12, -norm / 2))) + op
    np.testing.assert_allclose(shifted.norm_bounds().lower, norm / 2)
    dominant = stx.diag(backend.array(np.full(12, -10 * norm))) + op
    np.testing.assert_allclose(dominant.norm_bounds().lower, 9 * norm)
    np.testing.assert_allclose(op.norm_bounds().upper, np.sum(np.abs(entries) ** 2))


def test_shifted_update_witnesses_allow_cancellation_and_nonreal_weights(backend):
    from structax.calculus.update_parts import shifted_product_lower_bound

    x = np.array([[1.0, 2.0j, 1.0], [1.0, 2.0j, 1.0]])
    design = stx.dense(backend.array(x))
    for weights in (np.array([2 + 1j, 0j]), np.array([2.0, -2.0])):
        op = stx.identity(3) + design.H @ stx.diag(backend.array(weights)) @ design
        matrix = np.eye(3) + (x.conj().T * weights) @ x
        lower = float(op.norm_bounds().lower)
        assert lower <= np.linalg.norm(matrix, 2) * (1 + 1e-12)
        assert lower == pytest.approx(13 if weights[0].imag else 1)
    u = np.array([[1.0], [0.0], [0.0]], dtype=np.complex128)
    update = stx.low_rank(backend.array(u), backend.array(u.copy()))
    # The first column cancels even though the update alone has norm two.
    for scale in (-2.0, 0.5j):
        op = 2 * stx.identity(3) + scale * update
        assert float(shifted_product_lower_bound(op)) == pytest.approx(abs(2 + scale))


def test_checked_woodbury_in_the_range_of_the_update():
    # Predictive Laplace solves have right-hand sides in the range of U.
    # A residual relative to ||A x|| alone can reject accurate columns.
    n = 32
    u = np.random.default_rng(6).normal(size=(n, 4)) * 3
    with stx.use_backend("numpy"):
        op = stx.diag(np.ones(n), stx.positive_definite) + stx.low_rank(u)
        rhs = u[:, :2]
        answer = stx.results(stx.inv(op) @ rhs, limits=stx.Limits(max_dense_entries=4**2))
        assert np.all(answer.ok)
        np.testing.assert_allclose(
            answer.value, np.linalg.solve(np.eye(n) + u @ u.T, rhs), atol=1e-13, rtol=0
        )
