"""Logarithms, definite pencils and Kronecker sums through their small factors.

Each identity holds on a domain. The failing controls give inputs just outside it, where a
formula without its checks still returns a finite number."""

from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import structax as stx
from structax.families.kronecker.kron_block import trace_inverse_kron_multi
from structax.functions.matrix_functions.log_closures import log_kronecker, trace_log

PD = stx.positive_definite
OK, UNRESOLVED, VIOLATED = (
    stx.Status.OK,
    stx.Status.UNRESOLVED,
    stx.Status.VIOLATED,
)


def noise(rng, shape, complex_data=False):
    entries = rng.normal(size=shape)
    return entries + 1j * rng.normal(size=shape) if complex_data else entries


def hermitian(rng, n, complex_data=False):
    entries = noise(rng, (n, n), complex_data)
    return (entries + entries.conj().T) / 2


def spd(rng, n, complex_data=False):
    entries = noise(rng, (n, n), complex_data)
    return entries @ entries.conj().T / n + np.eye(n)


def with_spectrum(rng, values):
    basis, _ = np.linalg.qr(rng.normal(size=(len(values),) * 2))
    entries = basis * np.asarray(values, float) @ basis.T
    return (entries + entries.T) / 2


def definite(entries):
    return stx.dense(entries, PD)


def spectral_log(entries):
    values, basis = jnp.linalg.eigh(entries)
    return (basis * jnp.log(values)) @ basis.conj().T


def refused(result, *statuses):
    assert int(np.max(result.status)) in map(int, statuses)
    for value in jax.tree.leaves(result.value):
        assert np.isnan(np.asarray(value)).all()


def outside_the_cone(rng):
    """Matrices without a principal logarithm, or without the promised symmetry, with the
    statuses that say so. Rounding moves a zero eigenvalue to either side of zero."""
    base = spd(rng, 4)
    return {
        "indefinite": (with_spectrum(rng, [1, 2, -3, 4]), (VIOLATED,)),
        # The determinant is positive, so log det alone looks valid.
        "two negative eigenvalues": (with_spectrum(rng, [-1, 2, -3, 4]), (VIOLATED,)),
        # The lower triangle belongs to a positive definite matrix.
        "upper triangle differs": (base + np.triu(np.ones((4, 4)), 1), (VIOLATED,)),
        "singular": (with_spectrum(rng, [0, 1, 2, 3]), (UNRESOLVED, VIOLATED)),
        "nan": (np.full((4, 4), np.nan), (UNRESOLVED,)),
    }


BAD = tuple(outside_the_cone(np.random.default_rng(0)))


# The trace of a logarithm.


@pytest.mark.parametrize("complex_data", [False, True])
def test_trace_log_reads_one_cholesky_factor(complex_data):
    rng = np.random.default_rng(1)
    a = spd(rng, 6, complex_data)
    query = stx.trace(stx.linalg.logm(definite(a)))
    plan = stx.plan(query)
    assert trace_log in plan.rules_used
    assert plan.relied_on == ()
    assert plan.verified == (("K.operand", stx.hermitian), ("K.operand", PD))
    answer = plan.results(query)
    assert answer.ok and np.asarray(answer.value).dtype == a.dtype
    np.testing.assert_allclose(answer.value, np.trace(scipy.linalg.logm(a)), rtol=1e-13)

    def value(entries):
        return stx.compute(stx.trace(stx.linalg.logm(definite(entries)))).real

    np.testing.assert_allclose(jax.grad(value)(a), np.linalg.inv(a).conj(), rtol=1e-12, atol=1e-14)
    direction = hermitian(rng, 6, complex_data)
    _, tangent = jax.jvp(value, (a,), (direction,))
    np.testing.assert_allclose(tangent, np.trace(np.linalg.solve(a, direction)).real, rtol=1e-12)


@pytest.mark.parametrize("product", [False, True])
@pytest.mark.parametrize("name", BAD)
def test_trace_log_refuses_matrices_outside_the_definite_cone(name, product):
    rng = np.random.default_rng(0)
    entries, statuses = outside_the_cone(rng)[name]
    operator = definite(entries)
    if product:
        operator = stx.kron(definite(spd(rng, 3)), operator)
    query = stx.trace(stx.linalg.logm(operator))
    assert trace_log in stx.plan(query).rules_used
    refused(stx.results(query), *statuses)
    tangents = jax.grad(
        lambda x: stx.compute(stx.trace(stx.linalg.logm(definite(x))), errors="nan")
    )(entries)
    assert not np.isfinite(tangents).any()


def test_trace_log_tests_the_symmetry_of_a_promised_sum():
    rng = np.random.default_rng(2)
    a, skew = spd(rng, 5), np.triu(np.ones((5, 5)), 1)
    good = stx.assume(stx.dense(a) + stx.dense(skew + skew.T + 5 * np.eye(5)), PD)
    bad = stx.assume(stx.dense(a) + stx.dense(skew + 5 * np.eye(5)), PD)
    assert stx.results(stx.trace(stx.linalg.logm(good))).ok
    refused(stx.results(stx.trace(stx.linalg.logm(bad))), VIOLATED)
    # A low-rank correction has no stored square matrix to compare with its adjoint.
    u = rng.normal(size=(30, 2))
    shifted = u + np.eye(30, 2)
    for right, status in ((u, OK), (shifted, VIOLATED)):
        update = stx.assume(stx.identity(30) + stx.dense(u) @ stx.dense(right.T), PD)
        result = stx.results(stx.trace(stx.linalg.logm(update)))
        assert int(result.status) == int(status)
    assert np.isnan(result.value)


def test_trace_log_needs_the_promise():
    a = spd(np.random.default_rng(3), 4)
    query = stx.trace(stx.linalg.logm(stx.dense(a)))
    assert trace_log not in stx.plan(query).rules_used
    np.testing.assert_allclose(stx.compute(query), np.trace(scipy.linalg.logm(a)), rtol=1e-12)


def test_trace_log_has_no_wrong_second_derivative():
    a = spd(np.random.default_rng(4), 3)
    with pytest.raises(stx.Unsupported, match="mixed variation"):
        jax.hessian(lambda x: stx.compute(stx.trace(stx.linalg.logm(definite(x)))))(a)


# The logarithm of a Kronecker product.


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("kind", ["apply", "diagonal", "quadratic_form", "trace"])
def test_log_kronecker_matches_the_dense_logarithm(kind, complex_data):
    rng = np.random.default_rng(5)
    a, b = spd(rng, 4, complex_data), spd(rng, 3, complex_data)
    x, weights = noise(rng, 12, complex_data), noise(rng, 12, complex_data)

    queries = {
        "apply": lambda log: log @ x,
        "diagonal": stx.diagonal,
        "quadratic_form": lambda log: stx.quadratic_form(log, x),
        "trace": stx.trace,
    }
    dense = {
        "apply": lambda log: log @ x,
        "diagonal": jnp.diagonal,
        "quadratic_form": lambda log: x.conj() @ log @ x,
        "trace": jnp.trace,
    }

    def seeded(value):
        return jnp.sum(weights[: value.size].conj() * value.reshape(-1)).real

    def value(first, second):
        log = stx.linalg.logm(stx.kron(definite(first), definite(second)))
        return seeded(stx.compute(queries[kind](log)))

    def reference(first, second):
        return seeded(dense[kind](spectral_log(jnp.kron(first, second))))

    np.testing.assert_allclose(value(a, b), reference(a, b), rtol=1e-12)
    directions = hermitian(rng, 4, complex_data), hermitian(rng, 3, complex_data)
    _, tangent = jax.jvp(value, (a, b), directions)
    _, expected = jax.jvp(reference, (a, b), directions)
    np.testing.assert_allclose(tangent, expected, rtol=1e-10)
    gradients = jax.grad(value, (0, 1))(a, b)
    paired = sum(np.sum(g * d).real for g, d in zip(gradients, directions, strict=True))
    np.testing.assert_allclose(paired, expected, rtol=1e-10)


def test_log_kronecker_distributes_over_three_factors():
    rng = np.random.default_rng(6)
    parts = [spd(rng, n) for n in (2, 3, 4)]
    x = rng.normal(size=24)
    query = stx.linalg.logm(stx.kron(*map(definite, parts))) @ x
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=16))
    assert log_kronecker in plan.rules_used
    assert plan.relied_on == ()
    assert {where for where, _ in plan.verified} == {f"K.operand.factors[{i}]" for i in range(3)}
    expected = scipy.linalg.logm(reduce(np.kron, parts)) @ x
    np.testing.assert_allclose(plan(query), expected, rtol=1e-11)


@pytest.mark.parametrize("columns", [1, 12])
@pytest.mark.parametrize("name", BAD)
def test_log_kronecker_refuses_a_factor_outside_the_definite_cone(name, columns):
    """One column selects the distributed logarithm and many select the product's
    eigenbasis. Neither may answer."""
    rng = np.random.default_rng(0)
    entries, statuses = outside_the_cone(rng)[name]
    operator = stx.linalg.logm(stx.kron(definite(spd(rng, 3)), definite(entries)))
    query = operator @ np.ones((12, columns))
    if columns == 1:
        assert log_kronecker in stx.plan(query).rules_used
    refused(stx.results(query), *statuses)
    refused(stx.results(stx.quadratic_form(operator, np.ones(12))), *statuses)


def test_two_negative_definite_factors_do_not_distribute():
    """A ⊗ B is positive definite, but log A + log B is not its logarithm."""
    rng = np.random.default_rng(7)
    a, b, x = -spd(rng, 3), -spd(rng, 2), rng.normal(size=6)
    product = stx.kron(stx.dense(a, stx.hermitian), stx.dense(b, stx.hermitian))
    query = stx.linalg.logm(stx.assume(product, PD)) @ x
    plan = stx.plan(query)
    assert log_kronecker not in plan.rules_used
    expected = scipy.linalg.logm(np.kron(a, b)) @ x
    np.testing.assert_allclose(plan(query), expected, rtol=1e-12)
    refused(stx.results(stx.linalg.logm(stx.kron(definite(a), definite(b))) @ x), VIOLATED)


@pytest.mark.parametrize("query", ["trace", "apply"])
@pytest.mark.parametrize("nested", [False, True])
def test_a_singular_block_inside_a_product_is_refused(nested, query):
    """The other block is small, so the zero eigenvalue is not the smallest by scale."""
    rng = np.random.default_rng(16)
    results = []
    for bad in (with_spectrum(rng, [1, 2, 3]), np.ones((3, 3))):
        operator = stx.block_diag(definite(1e-20 * spd(rng, 2)), 2 * definite(bad))
        if nested:
            operator = stx.kron(definite(spd(rng, 2)), operator)
        log = stx.linalg.logm(operator)
        ask = stx.trace(log) if query == "trace" else log @ np.ones(log.shape[0])
        results.append(stx.results(ask))
    good, bad = results
    assert good.ok
    refused(bad, UNRESOLVED, VIOLATED)


@pytest.mark.parametrize("structure", ["banded", "low-rank"])
@pytest.mark.parametrize("product", [False, True])
def test_a_singular_structured_factor_is_refused(structure, product):
    """A free path Laplacian and a projection both annihilate the constant vector."""
    n = 8
    if structure == "banded":
        off, main = -np.ones(n - 1), np.full(n, 2.0)
        main[[0, -1]] = 1

        def operator(shift):
            return stx.banded((off, main + shift, off), (-1, 0, 1), PD)

    else:
        ones = np.ones((n, 1)) / np.sqrt(n)

        def operator(shift):
            projection = stx.identity(n) - stx.dense(ones) @ stx.dense(ones.T)
            return stx.assume(projection + shift * stx.identity(n), PD)

    limits = stx.Limits(max_dense_entries=256)
    for shift, resolved in ((0.0, False), (0.1, True)):
        a = operator(shift)
        if product:
            a = stx.kron(a, stx.identity(2))
        log = stx.linalg.logm(a)
        result = stx.results(log @ np.arange(1.0, log.shape[0] + 1), limits=limits)
        if resolved:
            assert result.ok
        else:
            refused(result, UNRESOLVED, VIOLATED)


def test_wide_product_spectra_stay_resolved():
    """The product of two resolved spectra can be spread further than rounding allows one
    matrix to be, so the check is relative to each factor."""
    rng = np.random.default_rng(8)
    factor = with_spectrum(rng, [1e-9, 1, 2])
    operator = stx.linalg.logm(stx.kron(definite(factor), definite(factor)))
    result = stx.results(stx.quadratic_form(operator, np.eye(9)))
    log = scipy.linalg.logm(factor)
    expected = np.diag(np.kron(log, np.eye(3)) + np.kron(np.eye(3), log))
    assert np.all(np.asarray(result.status) == int(OK))
    np.testing.assert_allclose(result.value, expected, rtol=1e-5)


# Eigenpairs of a definite pencil.


def pencil(stiffness, metric):
    query = stx.eigenpairs(stx.dense(stiffness, stx.hermitian), metric=definite(metric))
    return stx.compute(query, errors="nan")


@pytest.mark.parametrize("complex_data", [False, True])
def test_metric_eigenpairs_differentiate_in_both_members(complex_data):
    rng = np.random.default_rng(9)
    stiffness, metric = hermitian(rng, 5, complex_data), spd(rng, 5, complex_data)
    directions = hermitian(rng, 5, complex_data), hermitian(rng, 5, complex_data)
    (values, vectors), tangents = jax.jvp(pencil, (stiffness, metric), directions)
    h = 1e-6
    above, below = (
        pencil(stiffness + s * directions[0], metric + s * directions[1]) for s in (h, -h)
    )
    for change, plus, minus in zip(tangents, above, below, strict=True):
        np.testing.assert_allclose(change, (plus - minus) / (2 * h), atol=2e-8)
    # Both defining equations hold to first order.
    dv = tangents[1]
    gram = dv.conj().T @ metric @ vectors + vectors.conj().T @ directions[1] @ vectors
    gram = gram + vectors.conj().T @ metric @ dv
    np.testing.assert_allclose(gram, 0, atol=1e-12)

    seeds = jnp.asarray(rng.normal(size=5)), jnp.asarray(noise(rng, (5, 5), complex_data))
    gradients = jax.vjp(pencil, stiffness, metric)[1](seeds)
    backward = sum(np.sum(g * d).real for g, d in zip(gradients, directions, strict=True))
    forward = sum(np.sum(s * d).real for s, d in zip(seeds, tangents, strict=True))
    np.testing.assert_allclose(backward, forward, rtol=1e-12)


def degenerate_pencils(rng):
    stiffness, metric = hermitian(rng, 4), spd(rng, 4)
    root = np.linalg.cholesky(metric)
    tilted = with_spectrum(rng, [1, 1e-13, 2, 3])
    return {
        "every eigenvalue repeated": (2 * metric, metric, True),
        "two eigenvalues repeated": (
            root @ with_spectrum(rng, [1, 1, 2, 3]) @ root.T,
            metric,
            True,
        ),
        "indefinite metric": (stiffness, with_spectrum(rng, [1, -1, 2, 3]), False),
        "singular metric": (stiffness, with_spectrum(rng, [1, 0, 2, 3]), False),
        "nearly singular metric": (stiffness, tilted, False),
        "nonsymmetric metric": (stiffness, metric + np.triu(np.ones((4, 4)), 1), False),
        "nonsymmetric stiffness": (stiffness + np.triu(np.ones((4, 4)), 1), metric, False),
    }


@pytest.mark.parametrize("name", list(degenerate_pencils(np.random.default_rng(0))))
def test_metric_eigenpair_derivatives_refuse_degenerate_pencils(name):
    rng = np.random.default_rng(10)
    stiffness, metric, answered = degenerate_pencils(rng)[name]
    directions = hermitian(rng, 4), hermitian(rng, 4)
    values, tangents = jax.jvp(pencil, (stiffness, metric), directions)
    assert np.isfinite(values[0]).all() == answered
    assert not any(np.isfinite(change).any() for change in tangents)
    gradients = jax.grad(lambda k, m: sum(x.sum() for x in pencil(k, m)), (0, 1))(stiffness, metric)
    assert not any(np.isfinite(g).any() for g in gradients)


def test_an_ill_conditioned_metric_widens_the_gap_that_eigenvalues_need():
    """Two eigenvalues of size one from stiffness and metric entries of size 1e-12. Their
    relative gap is 2e-5, and one unit of rounding in either member moves them by 1e-4."""
    small = 1e-12
    metric = np.diag([small, small, 1.0])
    for gap, separated in ((2e-5, False), (0.5, True)):
        stiffness = np.diag([small, small * (1 + gap), 2.0])
        directions = np.diag([0.0, 0.0, 1.0]), np.zeros((3, 3))
        (values, _), tangents = jax.jvp(pencil, (stiffness, metric), directions)
        assert np.isfinite(values).all()
        assert all(np.isfinite(change).all() == separated for change in tangents)


def test_second_and_partial_metric_derivatives_are_refused():
    rng = np.random.default_rng(11)
    stiffness, metric = hermitian(rng, 3), spd(rng, 3)
    for argument in (0, 1):
        with pytest.raises(stx.Unsupported, match="mixed variation"):
            jax.hessian(lambda *members: pencil(*members)[0][0], argument)(stiffness, metric)

    def largest(entries):
        query = stx.eigenpairs(stx.dense(entries, stx.hermitian), k=1, metric=definite(metric))
        return stx.compute(query)[0][0]

    with pytest.raises(stx.Unsupported, match="no derivative rule"):
        jax.grad(largest)(stiffness)

    def general(entries):
        query = stx.eigenpairs(stx.dense(entries))
        return stx.compute(query)[0].real.sum()

    with pytest.raises(stx.Unsupported, match="Hermitian spectrum"):
        jax.grad(general)(stiffness)

    # Without the Hermitian promise, the general pencil rules answer. The eigenvalues sum to
    # tr(M⁻¹ K), whose gradient in K is M⁻ᵀ.
    def general_pencil(entries):
        query = stx.eigenpairs(stx.dense(entries), metric=definite(metric))
        return stx.compute(query)[0].real.sum()

    np.testing.assert_allclose(jax.grad(general_pencil)(stiffness), np.linalg.inv(metric).T)


# The trace of the inverse of a nonnormal Kronecker sum.


def kron_sum_matrix(shift, *axes, xp=np):
    n = [len(axis) for axis in axes]
    total = shift * xp.eye(int(np.prod(n)))
    for i, axis in enumerate(axes):
        parts = [axis if i == j else xp.eye(size) for j, size in enumerate(n)]
        total = total + reduce(xp.kron, parts)
    return total


def inverse_trace(shift, *axes):
    operator = stx.kron_sum(*map(stx.dense, axes))
    return stx.trace(stx.inv(operator + shift * stx.identity(operator.shape[0])))


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("sizes", [(6, 4), (2, 3, 4)])
def test_kron_sum_inverse_trace_adds_reciprocal_schur_pivots(sizes, complex_data):
    rng = np.random.default_rng(12)
    axes = [noise(rng, (n, n), complex_data) + 3 * np.eye(n) for n in sizes]
    query = inverse_trace(0.3, *axes)
    # No matrix larger than the widest factor may be formed.
    limits = stx.Limits(max_dense_entries=max(sizes) ** 2)
    plan = stx.plan(query, limits=limits)
    assert trace_inverse_kron_multi in plan.rules_used
    assert plan.relied_on == ()
    answer = plan.results(query)
    assert answer.ok
    reference = np.trace(np.linalg.inv(kron_sum_matrix(0.3, *axes)))
    np.testing.assert_allclose(answer.value, reference, rtol=1e-12)

    def value(*members):
        return stx.compute(inverse_trace(0.3, *members)).real

    def dense(*members):
        return jnp.trace(jnp.linalg.inv(kron_sum_matrix(0.3, *members, xp=jnp))).real

    arguments = tuple(range(len(axes)))
    gradients = jax.grad(value, arguments)(*axes)
    for actual, expected in zip(gradients, jax.grad(dense, arguments)(*axes), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-13)
    directions = tuple(noise(rng, axis.shape, complex_data) for axis in axes)
    _, tangent = jax.jvp(value, tuple(axes), directions)
    _, expected = jax.jvp(dense, tuple(axes), directions)
    np.testing.assert_allclose(tangent, expected, rtol=1e-10)


def test_kron_sum_inverse_trace_cost_has_no_quadratic_grid():
    """The trace of an mn × mn inverse costs the factor cubes and a few tensor sweeps."""
    rng = np.random.default_rng(13)
    costs = []
    for n in (8, 16):
        axes = [rng.normal(size=(n, n)) + 4 * np.eye(n) for _ in range(2)]
        cost = stx.cost(inverse_trace(0.0, *axes))
        work = sum(cost.queries.values(), cost.factor)
        costs.append((float(work.flops), float(work.stored_entries)))
    flops, entries = (large / small for small, large in zip(*costs, strict=True))
    assert flops < 9 and entries < 5


def singular_sums(rng):
    triangular = np.triu(rng.normal(size=(4, 4)), 1) + np.diag([1.0, 2.0, 3.0, 4.0])
    chain = np.diag(np.full(6, 1e3), 1) + 0.5 * np.eye(7)
    return {
        "opposite eigenvalues": (triangular, -triangular.T),
        "pivot at rounding level": (triangular, -triangular.T + 4e-16 * np.eye(4)),
        # Every pivot is 1, and a perturbation of relative size 1e-27 makes the sum singular.
        "hidden by nonnormality": (chain, chain[:3, :3]),
        "nan": (np.full((2, 2), np.nan), triangular),
        "infinite": (np.array([[np.inf, 1.0], [0.0, 1.0]]), triangular),
    }


@pytest.mark.parametrize("name", list(singular_sums(np.random.default_rng(0))))
def test_kron_sum_inverse_trace_refuses_unresolved_sums(name):
    axes = singular_sums(np.random.default_rng(14))[name]
    query = inverse_trace(0.0, *axes)
    assert trace_inverse_kron_multi in stx.plan(query).rules_used
    refused(stx.results(query), UNRESOLVED)


def test_kron_sum_inverse_trace_checks_a_promised_definite_sum():
    rng = np.random.default_rng(15)
    first, second = np.triu(rng.normal(size=(3, 3)), 1), np.diag([1.0, -2.0])
    first = first + 0.5 * np.eye(3)
    operator = stx.assume(stx.kron_sum(stx.dense(first), stx.dense(second)), PD)
    query = stx.trace(stx.inv(operator))
    plan = stx.plan(query)
    assert trace_inverse_kron_multi in plan.rules_used
    assert plan.verified == (("K", stx.hermitian), ("K", PD))
    refused(plan.results(query), VIOLATED)
