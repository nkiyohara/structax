"""Three-backend checks for matrix-free builders, preconditioners and probe fusion."""

from dataclasses import dataclass
from itertools import permutations
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax import kernels as k
from structax import preconditioning as pc
from structax import randomized
from structax.backends import canonical_dtype
from structax.calculus import preconditioners as planned
from structax.methods import Method
from structax.operators import BlockDiagonal, Leaf, Orthonormal, Product
from structax.preconditioning import policy


@dataclass(frozen=True)
class LowRankFactory(Method):
    settings: Method

    def __call__(self, a):
        factory = (
            planned.nystrom
            if isinstance(self.settings, stx.preconditioning.Nystrom)
            else planned.pivoted_cholesky
        )
        return factory(a, self.settings, source_properties=frozenset((stx.positive_semidefinite,)))


def flops(plan):
    cost = plan.cost()
    return int(cost.factor.flops + cost.checks.flops + sum(w.flops for w in cost.queries.values()))


@dataclass(frozen=True, repr=False, eq=False)
class NarrowAction(Leaf):
    """Check the block width before any backend can map it into vector calls."""

    matrix: Any
    bounded: ClassVar[bool] = False

    @property
    def shape(self):
        return self._size(self.matrix.shape)

    @property
    def dtype(self):
        return canonical_dtype(self.matrix)

    def matvec(self, x):
        if len(x.shape) == 2 and x.shape[1] == self.shape[1]:
            pytest.fail("formed a full dense matrix through a coordinate/sketch block")
        return k.matmul(self.in_orientation(self.matrix), x)


def matrix_free(matrix, *, positive=False):
    properties = frozenset((stx.positive_definite,)) if positive else frozenset()
    return NarrowAction(matrix, properties=properties)


def test_block_jacobi_partitions(backend):
    array = backend.array
    first = np.array([[4.0, 1.0], [1.0, 3.0]])
    second = np.array([[2.0, 0.1], [0.1, 5.0]])
    a, b = (stx.dense(array(x), stx.positive_definite) for x in (first, second))
    for operator in (stx.block_diag(a, b), stx.block(((a, stx.identity(2)), (stx.identity(2), b)))):
        pre = pc.block_jacobi_preconditioner(stx.assume(operator, stx.positive_definite))
        assert isinstance(pre, BlockDiagonal)
        rhs = array(np.arange(1.0, 5.0))
        answer = stx.results(stx.solve(pre, rhs), limits=stx.Limits(max_dense_entries=0))
        np.testing.assert_allclose(
            to_host_array(answer.value),
            np.r_[np.linalg.solve(first, [1.0, 2.0]), np.linalg.solve(second, [3.0, 4.0])],
        )
        assert answer.ok


def test_block_jacobi_matrix_free_and_block_banded(backend):
    array = backend.array
    dense = np.diag(np.arange(2.0, 9.0)) + 0.1 * np.ones((7, 7))
    pre = pc.block_jacobi_preconditioner(matrix_free(array(dense)), block_size=3)
    expected = np.zeros_like(dense)
    for start in range(0, 7, 3):
        expected[start : start + 3, start : start + 3] = dense[start : start + 3, start : start + 3]
    np.testing.assert_allclose(to_host_array(pre.matvec(array(np.eye(7)))), expected)
    band = array(np.stack((np.eye(2) * 2, np.eye(2) * 3, np.eye(2) * 4)))
    operator = stx.structures.block_banded((band,), (0,), stx.positive_definite)
    block_pre = pc.block_jacobi_preconditioner(operator.H)
    np.testing.assert_allclose(
        to_host_array(block_pre.matvec(array(np.eye(6)))), np.diag([2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    )


def test_nearest_kronecker_matches_rearrangement_svd(backend):
    array = backend.array
    rng = np.random.default_rng(4)
    terms = []
    full = np.zeros((12, 12))
    for weight in (1.0, 0.5, 0.2):
        x, y = rng.normal(size=(3, 3)), rng.normal(size=(4, 4))
        x, y = x @ x.T + np.eye(3), y @ y.T + np.eye(4)
        terms.append(
            weight
            * stx.kron(
                stx.dense(array(x), stx.positive_definite),
                stx.dense(array(y), stx.positive_definite),
            )
        )
        full += weight * np.kron(x, y)
    pre = pc.kronecker_nearest_preconditioner(sum(terms[1:], terms[0]))
    rearranged = full.reshape(3, 4, 3, 4).transpose(0, 2, 1, 3).reshape(9, 16)
    u, s, vh = np.linalg.svd(rearranged, full_matrices=False)
    expected = s[0] * np.kron(u[:, 0].reshape(3, 3), vh[0].reshape(4, 4))
    actual = to_host_array(pre.matvec(array(np.eye(12))))
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)
    assert np.linalg.eigvalsh(actual).min() > 0
    assert all(stx.positive_definite in f.properties for f in pre.factors)


@pytest.mark.parametrize("storage", ["banded", "sparse"])
def test_ic0_exact_tridiagonal_without_fill(backend, storage):
    array = backend.array
    n = 7
    matrix = np.diag(np.arange(3.0, n + 3)) - np.eye(n, k=1) - np.eye(n, k=-1)
    if storage == "banded":
        a = stx.banded(
            (array(-np.ones(n - 1)), array(np.diag(matrix).copy()), array(-np.ones(n - 1))),
            (-1, 0, 1),
            stx.positive_definite,
        )
    else:
        rows, cols = np.nonzero(matrix)
        a = stx.sparsity.static_sparse(
            array(matrix[rows, cols]), tuple(rows), tuple(cols), (n, n), stx.positive_definite
        )
    pre = pc.incomplete_cholesky_preconditioner(a)
    lower = pre.factors[0]
    assert all(i - j in (0, 1) for i, j in zip(lower.rows, lower.cols))
    np.testing.assert_allclose(to_host_array(pre.matvec(array(np.eye(n)))), matrix, atol=1e-12)
    result = stx.results(stx.solve(pre, array(np.ones(n))), limits=stx.Limits(max_dense_entries=0))
    assert result.ok
    np.testing.assert_allclose(
        to_host_array(result.value), np.linalg.solve(matrix, np.ones(n)), rtol=1e-10
    )


def test_ic0_nonpositive_pivot_is_unresolved(backend):
    array = backend.array
    a = stx.banded((array(np.array([1.0, -1.0, 2.0])),), (0,))
    query = stx.solve(
        a,
        array(np.ones(3)),
        method=stx.methods.GMRES(preconditioner=pc.incomplete_cholesky_preconditioner),
    )
    result = stx.results(query, limits=stx.Limits(max_dense_entries=0))
    assert int(result.status) == stx.Status.UNRESOLVED


@pytest.mark.slow
@pytest.mark.parametrize("factory", [planned.nystrom, planned.pivoted_cholesky])
def test_gmres_lowrank_preconditioner_resolution(backend, factory):
    array, key = backend.array, backend.key
    rng = np.random.default_rng(8)
    u = array(rng.normal(size=(10, 2)))
    basis = stx.dense(u)
    a = stx.assume(basis @ basis.H + 0.5 * stx.identity(10), stx.positive_definite)
    settings = (
        stx.preconditioning.Nystrom(3, key=key(7), shift=0.5)
        if factory is planned.nystrom
        else stx.preconditioning.PivotedCholesky(3, shift=0.5)
    )

    # Lane 5 and coordinator own the two named-dispatch gates. Exercise the
    # identical resolution helper through the already supported callable route.
    preconditioner = LowRankFactory(settings)

    query = stx.solve(
        a,
        array(np.ones(10)),
        method=stx.methods.GMRES(
            preconditioner=preconditioner, rtol=1e-9, max_iterations=30, restart=10
        ),
    )
    result = stx.results(query, limits=stx.Limits(max_dense_entries=0))
    assert result.ok
    reference = np.linalg.solve(
        to_host_array(u) @ to_host_array(u).T + 0.5 * np.eye(10), np.ones(10)
    )
    np.testing.assert_allclose(to_host_array(result.value), reference, rtol=2e-8, atol=2e-8)


@pytest.mark.slow
@pytest.mark.parametrize(
    "builder",
    [
        randomized.randomized_svd_operator,
        randomized.nystrom_operator,
        randomized.interpolative_decomposition,
        randomized.cur_decomposition,
    ],
)
def test_randomized_builders_exact_lowrank(backend, builder):
    array, key = backend.array, backend.key
    rng = np.random.default_rng(12)
    u = rng.normal(size=(18, 3)) + 1j * rng.normal(size=(18, 3))
    full = u @ u.conj().T
    a = matrix_free(array(full))
    approximate = builder(a, 3, key=key(3), oversampling=2)
    rhs = rng.normal(size=(18, 2))
    np.testing.assert_allclose(
        to_host_array(approximate.matvec(array(rhs))), full @ rhs, rtol=2e-9, atol=2e-9
    )
    if builder is randomized.randomized_svd_operator:
        assert isinstance(approximate, Product)
        assert any(isinstance(f, Orthonormal) for f in approximate.factors)


@pytest.mark.slow
@pytest.mark.parametrize(
    "builder",
    [
        randomized.randomized_svd_operator,
        randomized.nystrom_operator,
        randomized.interpolative_decomposition,
        randomized.cur_decomposition,
    ],
)
def test_randomized_builders_decaying_spectrum(backend, builder):
    array, key = backend.array, backend.key
    q, _ = np.linalg.qr(np.random.default_rng(14).normal(size=(24, 24)))
    full = (q * 0.3 ** np.arange(24)) @ q.T
    approximate = builder(matrix_free(array(full)), 5, key=key(9), oversampling=4)
    # Evaluate in narrow batches, preserving the no-full-basis promise.
    actual = np.column_stack(
        [to_host_array(approximate.matvec(array(np.eye(24)[:, i]))) for i in range(24)]
    )
    assert np.linalg.norm(actual - full) / np.linalg.norm(full) < 0.025


@dataclass(frozen=True)
class FastFourier:
    name: str = "accelerated transforms"

    def price(self, cost):
        return cost.flops / (1e3 if "fft" in dict(cost.kernel_flops) else 1)


def _selected_factory(plan):
    (factory,) = (
        step.preconditioner.factory for step in plan._choice.values() if step.preconditioner
    )
    return factory


@pytest.mark.parametrize("model, expected", [(None, "jacobi"), (FastFourier(), "chan")])
def test_cost_aware_selection_and_term_order(backend, model, expected):
    value = backend.array(np.exp(-np.arange(8.0)))
    a = stx.toeplitz(value, stx.positive_definite)
    rhs = backend.array(np.ones(8))
    limits = stx.Limits(max_dense_entries=0, cost_model=model)
    query = stx.solve(a, rhs, method=stx.methods.CG(max_iterations=20))
    plan = stx.plan(query, limits=limits)

    assert f"({expected})" in plan.explain()
    assert _selected_factory(plan) == expected
    assert plan.results(query).ok
    distances = np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
    matrix = np.exp(-distances)
    reference = np.linalg.solve(matrix, np.ones(8))
    np.testing.assert_allclose(to_host_array(plan(query, errors="raise")), reference, rtol=1e-8)
    combined = matrix + np.diag(np.exp(-np.arange(8.0))) + np.eye(8)
    combined_reference = np.linalg.solve(combined, np.ones(8))
    terms = (stx.diag(value, stx.positive_definite), a, stx.identity(8))
    for order in permutations(terms):
        op = sum(order[1:], order[0])
        query = stx.solve(op, rhs, method=stx.methods.CG(max_iterations=20, rtol=1e-11))
        # The order of the terms leaves the choice alone, also once a circulant built from
        # the mean of the diagonal is offered. Cheap Fourier transforms make it the cheapest.
        proposals = stx.api.default_rules.without("jacobi")
        plan = stx.plan(query, limits=limits, rules=proposals.without("averaged_diagonal"))
        assert "(leading_terms)" in plan.explain()
        assert _selected_factory(plan) == "leading_terms"
        np.testing.assert_allclose(
            to_host_array(plan(query, errors="raise")), combined_reference, rtol=1e-8
        )
        plan = stx.plan(query, limits=limits, rules=proposals)
        assert _selected_factory(plan) == (
            "leading_terms" if model is None else "averaged_diagonal"
        )
        np.testing.assert_allclose(
            to_host_array(plan(query, errors="raise")), combined_reference, rtol=1e-8
        )


@pytest.mark.slow
@pytest.mark.parametrize("exchangeable", [False, True])
def test_shared_probes_preserve_estimates_and_save_actions(backend, exchangeable):
    array, key = backend.array, backend.key
    rng = np.random.default_rng(4)
    data = rng.normal(size=(12, 12))
    data = data @ data.T + np.eye(12)
    a = matrix_free(array(data), positive=True)
    methods = (
        (stx.methods.XTrace(8), stx.methods.XDiag(8))
        if exchangeable
        else (stx.methods.Hutchinson(8),) * 2
    )
    seed = key(8)
    queries = (
        stx.trace(a, method=methods[0], key=seed),
        stx.diagonal(a, method=methods[1], key=seed),
    )
    rules = stx.api.default_rules
    plan = stx.plan(queries, rules=rules, limits=stx.Limits(max_dense_entries=0))
    answers = plan.results(queries)
    separate = [stx.plan(q, limits=stx.Limits(max_dense_entries=0)) for q in queries]
    assert flops(plan) < sum(flops(p) for p in separate)
    for answer, q, p in zip(answers, queries, separate, strict=True):
        expected = p.results(q)
        np.testing.assert_allclose(
            to_host_array(answer.value), to_host_array(expected.value), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            to_host_array(answer.diagnostics.standard_error),
            to_host_array(expected.diagnostics.standard_error),
            rtol=1e-10,
            atol=1e-10,
        )


def test_slq_variants_share_krylov(backend):
    array, key = backend.array, backend.key
    a = matrix_free(array(np.diag(np.arange(1.0, 10.0))), positive=True)
    method = stx.methods.SLQ(4, num_steps=5)
    seed = key(10)
    queries = (stx.logdet(a, method=method, key=seed), stx.slogdet(a, method=method, key=seed))
    plan = stx.plan(queries, rules=stx.api.default_rules, limits=stx.Limits(max_dense_entries=0))
    answers = plan(queries)
    np.testing.assert_allclose(to_host_array(answers[0]), to_host_array(answers[1][1]))
    assert flops(plan) < sum(
        flops(stx.plan(q, limits=stx.Limits(max_dense_entries=0))) for q in queries
    )


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_slq_logdet_jax_derivative_matches_fixed_key_difference(mode):
    with jax.enable_x64():
        seed = jax.random.key(32)
        fixed = jnp.asarray(np.random.default_rng(3).normal(size=(7, 7)))
        fixed = fixed @ fixed.T + 3 * jnp.eye(7)
        direction = jnp.diag(jnp.arange(1.0, 8.0))

        def loss(t):
            a = stx.dense(fixed + t * direction, stx.positive_definite)
            return stx.compute(
                stx.logdet(a, method=stx.methods.SLQ(5, num_steps=4), key=seed),
                limits=stx.Limits(max_dense_entries=0),
            )

        actual = jax.grad(loss)(0.2) if mode == "reverse" else jax.jvp(loss, (0.2,), (1.0,))[1]
        finite = (loss(0.20001) - loss(0.19999)) / 0.00002
        np.testing.assert_allclose(actual, finite, rtol=3e-5, atol=3e-5)


@pytest.mark.torch
def test_slq_logdet_torch_derivative_matches_fixed_key_difference():
    torch = pytest.importorskip("torch")

    fixed = torch.diag(torch.arange(2.0, 9.0, dtype=torch.float64))
    direction = torch.diag(torch.arange(1.0, 8.0, dtype=torch.float64))

    def loss(t):
        a = stx.dense(fixed + t * direction, stx.positive_definite)
        return stx.compute(
            stx.logdet(a, method=stx.methods.SLQ(5, num_steps=4), key=torch.tensor(3)),
            limits=stx.Limits(max_dense_entries=0),
        )

    t = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    value = loss(t)
    (actual,) = torch.autograd.grad(value, (t,))
    finite = (loss(0.20001) - loss(0.19999)) / 0.00002
    np.testing.assert_allclose(to_host_array(actual), to_host_array(finite), rtol=3e-5, atol=3e-5)
    _, forward = torch.func.jvp(loss, (t.detach(),), (torch.ones_like(t),))
    np.testing.assert_allclose(to_host_array(forward), to_host_array(finite), rtol=3e-5, atol=3e-5)


def test_trace_log_and_logdet_share_projection(backend):
    array, key = backend.array, backend.key
    a = matrix_free(array(np.diag(np.linspace(1.0, 4.0, 11))), positive=True)
    settings, seed = stx.methods.SLQ(5, num_steps=4), key(17)
    queries = (
        stx.trace(stx.linalg.logm(a), method=settings, key=seed),
        stx.logdet(a, method=settings, key=seed),
    )
    rules = stx.api.default_rules
    plan = stx.plan(queries, rules=rules, limits=stx.Limits(max_dense_entries=0))
    trace, determinant = plan(queries)
    np.testing.assert_allclose(to_host_array(trace), to_host_array(determinant))
    assert flops(plan) < sum(
        flops(stx.plan(q, rules=rules, limits=stx.Limits(max_dense_entries=0))) for q in queries
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "builder",
    [
        randomized.randomized_svd_operator,
        randomized.nystrom_operator,
        randomized.interpolative_decomposition,
        randomized.cur_decomposition,
    ],
)
def test_zero_sketches_and_invalid_settings(backend, builder):
    array, key = backend.array, backend.key
    a = matrix_free(array(np.zeros((9, 9))))
    approximation = builder(a, 2, key=key(0), oversampling=1)
    np.testing.assert_allclose(
        to_host_array(approximation.matvec(array(np.ones(9)))), 0, atol=1e-14
    )
    for rank in (0, -1, 10, True):
        with pytest.raises(ValueError):
            builder(a, rank, key=key(0))
    with pytest.raises(ValueError, match="key"):
        builder(a, 2, key=None)


def test_ic0_dynamic_sparse_and_nonzero_incomplete_residual(backend):
    array = backend.array
    matrix = np.array(
        [[4.0, 1.0, 0.0, 1.0], [1.0, 4.0, 1.0, 0.0], [0.0, 1.0, 4.0, 1.0], [1.0, 0.0, 1.0, 4.0]]
    )
    rows, cols = np.nonzero(matrix)
    a = stx.sparse(
        array(matrix[rows, cols]), array(rows), array(cols), (4, 4), stx.positive_definite
    )
    pre = pc.incomplete_cholesky_preconditioner(a)
    lower = pre.factors[0]
    assert set(zip(lower.rows, lower.cols)) == {(i, j) for i, j in zip(rows, cols) if i >= j}
    approximation = to_host_array(pre.matvec(array(np.eye(4))))
    assert np.linalg.norm(approximation - matrix) > 0.01
    assert np.linalg.eigvalsh(approximation).min() > 0


def test_trace_log_slq_jax_derivative():
    rules = stx.api.default_rules
    with jax.enable_x64():

        def loss(t):
            a = stx.dense(jnp.diag(jnp.arange(1.0, 7.0)) + t * jnp.eye(6), stx.positive_definite)
            return stx.compute(
                stx.trace(
                    stx.linalg.logm(a),
                    method=stx.methods.SLQ(4, num_steps=3),
                    key=jax.random.key(4),
                ),
                rules=rules,
            )

        finite = (loss(0.10001) - loss(0.09999)) / 0.00002
        np.testing.assert_allclose(jax.grad(loss)(0.1), finite, rtol=2e-5)
        np.testing.assert_allclose(jax.jvp(loss, (0.1,), (1.0,))[1], finite, rtol=2e-5)


@pytest.mark.slow
@pytest.mark.parametrize("shape", [(15, 21), (21, 15)])
@pytest.mark.parametrize(
    "builder",
    [
        randomized.randomized_svd_operator,
        randomized.interpolative_decomposition,
        randomized.cur_decomposition,
    ],
)
def test_rectangular_lowrank_builders(backend, shape, builder):
    array, key = backend.array, backend.key
    rng = np.random.default_rng(17)
    left, right = rng.normal(size=(shape[0], 3)), rng.normal(size=(shape[1], 3))
    full = left @ right.T
    approximation = builder(matrix_free(array(full)), 3, key=key(2), oversampling=2)
    rhs = rng.normal(size=(shape[1], 2))
    np.testing.assert_allclose(
        to_host_array(approximation.matvec(array(rhs))), full @ rhs, atol=2e-9, rtol=2e-9
    )


def test_probe_fusion_does_not_merge_different_keys_or_counts(backend):
    array, key = backend.array, backend.key
    a = matrix_free(array(np.diag(np.arange(1.0, 10.0))), positive=True)
    queries = (
        stx.trace(a, method=stx.methods.Hutchinson(4), key=key(1)),
        stx.diagonal(a, method=stx.methods.Hutchinson(5), key=key(2)),
    )
    rules = stx.api.default_rules
    plan = stx.plan(queries, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert "shared_probes" not in plan.explain()
    for q, result in zip(queries, plan(queries), strict=True):
        np.testing.assert_allclose(to_host_array(result), to_host_array(stx.compute(q)))


def test_cost_ranks_all_prefix_candidates_and_forwards_target():
    from structax.planner.preconditioners import repeated_cost

    value = np.exp(-np.arange(8.0))
    a = (
        stx.diag(value, stx.positive_definite)
        + stx.toeplitz(value, stx.positive_definite)
        + stx.identity(8)
    )
    target = stx.api.HardwareProfile("bandwidth", flops_per_second=1e12, bytes_per_second=1.0)
    limits = stx.Limits(max_dense_entries=0, cost_model=target)
    rhs = np.ones(8)
    candidates = tuple(policy.prefixes(a))
    assert len(candidates) == 2
    prices = []
    for candidate in candidates:
        q = stx.solve(candidate, rhs)
        program = stx.plan(q, verify_residuals=False, limits=limits)._program
        price = repeated_cost((), program, program.inputs[-1], 20, target)
        assert price > 0
        prices.append(price)
    assert prices[0] > prices[1]
    plan = stx.plan(
        stx.solve(a, rhs, method=stx.methods.CG(max_iterations=20)),
        limits=limits,
        rules=stx.api.default_rules.without("jacobi"),
    )
    assert f"preconditioner: {type(candidates[1]).__name__} (leading_terms)" in plan.explain()


def test_joint_slq_logdet_derivatives_match_separate():
    rules = stx.api.default_rules
    with jax.enable_x64():

        def loss(t, joint):
            a = stx.dense(jnp.diag(jnp.arange(1.0, 8.0)) + t * jnp.eye(7), stx.positive_definite)
            seed, method = jax.random.key(4), stx.methods.SLQ(4, num_steps=4)
            queries = (
                stx.logdet(a, method=method, key=seed),
                stx.slogdet(a, method=method, key=seed),
            )
            values = (
                stx.compute(queries, rules=rules)
                if joint
                else tuple(stx.compute(q) for q in queries)
            )
            return values[0] + values[1][1]

        np.testing.assert_allclose(
            jax.grad(lambda t: loss(t, True))(0.2),
            jax.grad(lambda t: loss(t, False))(0.2),
            rtol=2e-9,
        )


def test_shared_hutchinson_reduces_actual_numpy_actions():
    with stx.use_backend("numpy"):
        calls = []

        def action(x, matrix):
            calls.append(1)
            return matrix @ x

        data = np.diag(np.arange(1.0, 13.0))
        a = stx.linear(action, data.shape, data.dtype, inputs=(data,))
        seed = np.asarray(3, dtype=np.int64)
        queries = (
            stx.trace(a, method=stx.methods.Hutchinson(6), key=seed),
            stx.diagonal(a, method=stx.methods.Hutchinson(6), key=seed),
        )
        joint = stx.plan(queries, rules=stx.api.default_rules)
        separate = tuple(stx.plan(q) for q in queries)
        calls.clear()
        joint(queries)
        shared_count = len(calls)
        calls.clear()
        for plan, q in zip(separate, queries, strict=True):
            plan(q)
        assert shared_count == 6 and len(calls) == 12


@pytest.mark.slow
@pytest.mark.parametrize("exchangeable", [False, True])
def test_joint_probe_gradients_match_separate(exchangeable):
    rules = stx.api.default_rules
    with jax.enable_x64():
        fixed = jnp.asarray(np.random.default_rng(6).normal(size=(9, 9)))
        fixed = fixed @ fixed.T + jnp.eye(9)

        def loss(t, joint):
            a = stx.dense(fixed + t * jnp.eye(9), stx.positive_definite)
            seed = jax.random.key(2)
            methods = (
                (stx.methods.XTrace(6), stx.methods.XDiag(6))
                if exchangeable
                else (stx.methods.Hutchinson(6),) * 2
            )
            queries = (
                stx.trace(a, method=methods[0], key=seed),
                stx.diagonal(a, method=methods[1], key=seed),
            )
            results = (
                stx.compute(queries, rules=rules)
                if joint
                else tuple(stx.compute(q) for q in queries)
            )
            return results[0] + jnp.sum(results[1])

        np.testing.assert_allclose(
            jax.grad(lambda t: loss(t, True))(0.1),
            jax.grad(lambda t: loss(t, False))(0.1),
            rtol=2e-8,
        )


def test_id_interpolates_selected_columns_even_when_rank_deficient(backend):
    array, key = backend.array, backend.key
    full = np.outer(np.arange(1.0, 13.0), np.arange(1.0, 15.0))
    approximation = randomized.interpolative_decomposition(
        matrix_free(array(full)), 3, key=key(0), oversampling=2
    )
    columns = to_host_array(approximation.factors[0].matrix)
    coefficients = approximation.factors[-1].matrix
    indices = np.argmin(np.linalg.norm(full[:, :, None] - columns[:, None, :], axis=0), axis=0)
    np.testing.assert_allclose(to_host_array(coefficients)[:, indices], np.eye(3), atol=2e-12)
    np.testing.assert_allclose(
        to_host_array(approximation.matvec(array(np.ones(14)))), full @ np.ones(14), rtol=1e-10
    )


def test_cost_ranked_auto_plan_obeys_target_and_limits(backend):
    array = backend.array
    target = stx.api.HardwareProfile("cpu-model", flops_per_second=1e9, bytes_per_second=1e10)
    limits = stx.Limits(max_dense_entries=0, cost_model=target)
    a = stx.toeplitz(array(np.exp(-np.arange(9.0))), stx.positive_definite)
    query = stx.solve(a, array(np.ones(9)), method=stx.methods.CG(rtol=1e-9, max_iterations=20))
    plan = stx.plan(query, limits=limits)
    assert "preconditioner: Diagonal (jacobi)" in plan.explain()
    assert plan.results(query).ok
    with pytest.raises(stx.PlanningError):
        stx.plan(
            query, limits=stx.Limits(max_dense_entries=0, max_stored_entries=0, cost_model=target)
        )


@pytest.mark.torch
def test_torch_factories_infer_backend_without_context():
    torch = pytest.importorskip("torch")

    data = torch.diag(torch.arange(1.0, 13.0, dtype=torch.float64))
    a = stx.dense(data, stx.positive_definite)
    for builder in (
        randomized.randomized_svd_operator,
        randomized.nystrom_operator,
        randomized.interpolative_decomposition,
        randomized.cur_decomposition,
    ):
        result = builder(a, 3, key=torch.tensor(2), oversampling=2)
        assert isinstance(result.matvec(torch.ones(12, dtype=torch.float64)), torch.Tensor)
    f = stx.dense(data[:3, :3], stx.positive_definite)
    g = stx.dense(data[:4, :4], stx.positive_definite)
    result = pc.kronecker_nearest_preconditioner(stx.kron(f, g) + stx.kron(f * 2, g * 3))
    assert isinstance(result.matvec(torch.ones(12, dtype=torch.float64)), torch.Tensor)


def test_eager_block_banded_explicit_partition(backend):
    array = backend.array
    bands = array(np.stack([np.eye(2) * i for i in (2.0, 3.0, 4.0)]))
    a = stx.structures.block_banded((bands,), (0,), stx.positive_definite)
    result = pc.block_jacobi_preconditioner(a, block_size=2)
    np.testing.assert_allclose(
        to_host_array(result.matvec(array(np.ones(6)))), [2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
    )


@pytest.mark.parametrize(
    *representative_cases(("factory", [planned.nystrom, planned.pivoted_cholesky]))
)
def test_gmres_lowrank_preconditioner_resolution_smoke(backend, factory):
    test_gmres_lowrank_preconditioner_resolution(backend, factory)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "builder",
            [
                randomized.randomized_svd_operator,
                randomized.nystrom_operator,
                randomized.interpolative_decomposition,
                randomized.cur_decomposition,
            ],
        )
    )
)
def test_randomized_builders_exact_lowrank_smoke(backend, builder):
    test_randomized_builders_exact_lowrank(backend, builder)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "builder",
            [
                randomized.randomized_svd_operator,
                randomized.nystrom_operator,
                randomized.interpolative_decomposition,
                randomized.cur_decomposition,
            ],
        )
    )
)
def test_randomized_builders_decaying_spectrum_smoke(backend, builder):
    test_randomized_builders_decaying_spectrum(backend, builder)


@pytest.mark.parametrize(*representative_cases(("exchangeable", [False, True])))
def test_shared_probes_preserve_estimates_and_save_actions_smoke(backend, exchangeable):
    test_shared_probes_preserve_estimates_and_save_actions(backend, exchangeable)


@pytest.mark.parametrize(*representative_cases(("mode", ["reverse", "forward"])))
def test_slq_logdet_jax_derivative_matches_fixed_key_difference_smoke(mode):
    test_slq_logdet_jax_derivative_matches_fixed_key_difference(mode)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "builder",
            [
                randomized.randomized_svd_operator,
                randomized.nystrom_operator,
                randomized.interpolative_decomposition,
                randomized.cur_decomposition,
            ],
        )
    )
)
def test_zero_sketches_and_invalid_settings_smoke(backend, builder):
    test_zero_sketches_and_invalid_settings(backend, builder)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "builder",
            [
                randomized.randomized_svd_operator,
                randomized.interpolative_decomposition,
                randomized.cur_decomposition,
            ],
        ),
        ("shape", [(15, 21), (21, 15)]),
    )
)
def test_rectangular_lowrank_builders_smoke(backend, shape, builder):
    test_rectangular_lowrank_builders(backend, shape, builder)


@pytest.mark.parametrize(*representative_cases(("exchangeable", [False, True])))
def test_joint_probe_gradients_match_separate_smoke(exchangeable):
    test_joint_probe_gradients_match_separate(exchangeable)
