"""Point kernels and FFT convolution stay matrix-free across backends."""

from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import ndimage, signal
from support.cases import representative_cases

import structax as stx
from structax import kernels
from structax.families import tiled
from structax.families.sparse.direct import StaticSparse
from structax.families.tiled import TiledKernel, convolution, tiled_kernel
from structax.operators import bounded

NO_FORM = stx.Limits(max_dense_entries=0)

RULES = stx.api.default_rules


def plan(query):
    return stx.plan(query, rules=RULES, limits=NO_FORM)


def value(query):
    answer = plan(query).results(query)
    assert answer.ok.all(), answer
    return answer.value


def _offsets(operator):
    return tuple(stx.diagonal(operator, offset) for offset in (-2, 0, 1, 20))


def _asymmetric(x, y, weight):
    return x[:, None] + weight * y[None, :]


@pytest.mark.slow
@pytest.mark.parametrize("tile_size", [1, 2, 4, 16])
@pytest.mark.parametrize("shape", [(5, 7), (5, 5)])
def test_tiled_actions_and_matched_diagonals(tile_size, shape):
    m, n = shape
    left = jnp.arange(m, dtype=jnp.float32)
    right = jnp.linspace(-1, 1, n)
    weight = jnp.asarray(2 + 0.5j, dtype=jnp.complex64)
    expected = np.asarray(_asymmetric(left, right, weight))
    operator = tiled_kernel(
        _asymmetric, left, right=right, parameters=(weight,), tile_size=tile_size
    )
    assert isinstance(operator, TiledKernel)
    assert not bounded(operator) and operator.norm_bound() is None
    for a, dense in (
        (operator, expected),
        (operator.T, expected.T),
        (operator.H, expected.conj().T),
        (operator.conj(), expected.conj()),
    ):
        assert a.shape == dense.shape and a.dtype == dense.dtype
        vector = jnp.linspace(-0.5, 0.5, a.shape[1])
        rhs = jnp.stack([vector, vector * 2, vector**2], axis=1)
        action = value(a @ rhs)
        np.testing.assert_allclose(action, dense @ rhs, atol=2e-6)
        np.testing.assert_allclose(a.matvec(vector), dense @ vector, atol=2e-6)
        for query in _offsets(a):
            p = plan(query)
            if query.span()[2]:
                assert any(r.name == "diagonal_tiled_kernel" for r in p.rules_used)
            answer = p.results(query)
            assert answer.ok
            np.testing.assert_array_equal(answer.value, np.diagonal(dense, query.offset))
        if m == n:
            q = stx.trace(a)
            assert {r.name for r in plan(q).rules_used} & {
                "trace_from_diagonal",
                "trace_tiled_kernel",
            }
            np.testing.assert_allclose(value(q), np.trace(dense), atol=2e-6)


def test_kernel_calls_stay_tiled_and_diagonal_uses_single_pairs():
    def block(x, y):
        assert x.shape[0] <= 3 and y.shape[0] <= 3
        return kernels.mul(x[:, None], y[None, :])

    def single_pair(x, y):
        assert x.shape == y.shape == (1,)
        return kernels.add(x[:, None], 1j * y[None, :])

    x = jnp.arange(8, dtype=jnp.float32)
    y = jnp.arange(5, dtype=jnp.float32)
    a = tiled_kernel(block, x, right=y, tile_size=3, bound=60)
    assert bounded(a) and a.norm_bound() == a.T.norm_bound() == 60
    q = a @ jnp.ones(5, dtype=x.dtype)
    p = plan(q)
    changed = tiled_kernel(block, x + 1, right=y + 2, tile_size=3, bound=60) @ q.vector
    assert p is plan(changed)
    assert p.cost() == plan(changed).cost()
    np.testing.assert_allclose(p(q), (x[:, None] * y) @ q.vector)
    apply = jax.jit(lambda op, b: stx.compute(op @ b, rules=RULES, limits=NO_FORM))
    np.testing.assert_allclose(apply(a, q.vector), p(q))

    a = tiled_kernel(single_pair, x, right=y, dtype=np.complex64, tile_size=3)
    np.testing.assert_array_equal(value(stx.diagonal(a, 1)), x[:4] + 1j * y[1:])


def test_paired_trace_fits_a_limit_that_cannot_store_the_diagonal():
    points = jnp.arange(1024, dtype=jnp.float32)

    def single_pair(x, y):
        assert x.shape == y.shape == (1,)
        return x[:, None] + y[None, :]

    operator = tiled_kernel(single_pair, points, tile_size=8)
    query = stx.trace(operator)
    limits = stx.Limits(max_dense_entries=0, max_stored_entries=200)
    with pytest.raises(stx.PlanningError):
        stx.plan(query, rules=RULES.without("trace_tiled_kernel"), limits=limits)
    plan = stx.plan(query, limits=limits)
    assert "trace_tiled_kernel" in {rule.name for rule in plan.rules_used}
    assert plan(query, errors="raise") == 1024 * 1023


@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (0, 0), (4, 5)])
def test_tiled_empty_axes_and_empty_rhs(shape):
    m, n = shape

    def unused(x, y):
        pytest.fail("an empty product must not evaluate the kernel")

    operator = tiled_kernel(unused, jnp.empty(m), right=jnp.empty(n), bound=0)
    assert bounded(operator) and operator.H.norm_bound() == 0
    for width in (0, 3) if 0 in shape else (0,):
        result = value(operator @ jnp.ones((n, width)))
        assert result.shape == (m, width)
        np.testing.assert_array_equal(result, 0)
    if 0 in shape:
        np.testing.assert_array_equal(value(stx.diagonal(operator)), jnp.empty(0))


def test_tiled_selected_points_and_sparse_entries_only():
    def restricted(x, y):
        return kernels.log(x[:, None]) + kernels.sqrt(y[None, :])

    x = jnp.asarray([-1.0, 1.0, -3.0, 4.0, -5.0, 6.0], dtype=jnp.float32)
    y = jnp.asarray([-2.0, 9.0, -1.0, 16.0, -8.0, 25.0, -3.0], dtype=jnp.float32)
    operator = tiled_kernel(restricted, x, right=y, tile_size=2, bound=100)
    rows, cols = [5, 3, 3], [3, 1, 5, 1]
    selected = operator[rows, cols]
    matrix = np.log(np.asarray(x)[rows, None]) + np.sqrt(np.asarray(y)[None, cols])
    query = selected @ jnp.arange(len(cols), dtype=x.dtype)
    p = plan(query)
    np.testing.assert_allclose(selected.matvec(query.vector), matrix @ query.vector, atol=3e-6)
    answer = p.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, matrix @ query.vector, atol=3e-6)
    np.testing.assert_allclose(value(stx.diagonal(selected.H, 1)), np.diagonal(matrix.T, 1))

    for part in (
        stx.selection(jnp.array(rows), len(x)) @ operator,
        operator @ stx.selection(jnp.array(cols), len(y)).H,
    ):
        assert plan(part @ jnp.ones(part.shape[1]))
    one_column = stx.structures.multi_dot(
        (operator, stx.identity(len(y)), stx.selection(jnp.array([1]), len(y)).H)
    )
    np.testing.assert_allclose(one_column.matvec(jnp.ones(1))[3], matrix[1, 1])
    repeated = operator[[3] * 7, [1] * 8]
    np.testing.assert_allclose(value(repeated @ jnp.ones(8)), 8 * matrix[1, 1])
    row_select = stx.selection(jnp.asarray(rows), len(x)).astype(np.complex64)
    col_select = stx.selection(jnp.asarray(cols), len(y)).astype(np.complex64)
    typed = row_select @ operator @ col_select.H
    answer = value(typed @ jnp.ones(len(cols), dtype=x.dtype))
    assert answer.dtype == typed.dtype == np.complex64
    np.testing.assert_allclose(answer, matrix @ np.ones(len(cols)))

    # The unchecked entries on both point grids are outside the callable's domain.
    sparse_rows = jnp.array([1, 1, 3, 5, 5])
    sparse_cols = jnp.array([1, 1, 3, 5, 1])
    weights = jnp.array([2.0, -0.5, 0.25, -3.0, 1.0])
    sparse = stx.sparse(weights, sparse_rows, sparse_cols, operator.shape)
    expected = np.zeros(operator.shape)
    entries = np.log(x[sparse_rows]) + np.sqrt(y[sparse_cols])
    np.add.at(expected, (sparse_rows, sparse_cols), entries * weights)
    for a, ref in (
        (stx.tensor_ops.multiply(operator, sparse), expected),
        (stx.tensor_ops.multiply(sparse.H, operator.H), expected.T),
    ):
        query = a @ jnp.arange(a.shape[1], dtype=x.dtype)
        p = plan(query)
        np.testing.assert_allclose(a.matvec(query.vector), ref @ query.vector, atol=2e-6)
        answer = p.results(query)
        assert answer.ok
        np.testing.assert_allclose(answer.value, ref @ query.vector, atol=2e-6)
        np.testing.assert_allclose(value(stx.diagonal(a)), np.diagonal(ref), atol=2e-6)


def test_principal_point_restriction_preserves_facts_and_obeys_formation_limits():
    points = jnp.array([-1.0, 4.0, 9.0])

    def gram(x, y):
        return kernels.sqrt(x[:, None]) * kernels.sqrt(y[None, :])

    base = tiled_kernel(gram, points, stx.positive_semidefinite, right=None)
    rows = stx.selection(jnp.array([1, 2, 1, 2]), 3)
    selected = rows @ base @ rows.H
    assert stx.positive_semidefinite in stx.rules.infer(selected, RULES)
    other = stx.selection(jnp.array([1, 2, 2, 1]), 3)
    assert stx.positive_semidefinite not in stx.rules.infer(rows @ base @ other.H, RULES)
    with pytest.raises(ValueError, match="incompatible product"):
        stx.selection(jnp.array([1]), 4) @ base
    with pytest.raises(ValueError, match="incompatible product"):
        base @ stx.selection(jnp.array([1]), 4).H

    with pytest.raises(stx.PlanningError):
        stx.plan(stx.linalg.dense_entries(selected), limits=NO_FORM)
    formed = stx.compute(
        stx.linalg.dense_entries(selected), limits=stx.Limits(max_dense_entries=16), errors="raise"
    )
    kept = np.array([2.0, 3.0, 2.0, 3.0])
    np.testing.assert_allclose(formed, np.outer(kept, kept))
    query = stx.solve(selected + stx.identity(4), jnp.ones(4), method=stx.methods.CG())
    np.testing.assert_allclose(
        value(query), np.linalg.solve(formed + np.eye(4), np.ones(4)), atol=2e-5
    )


def test_typed_identity_on_either_side_of_a_pick_preserves_the_restricted_domain():
    points = jnp.array([-1.0, 4.0], dtype=jnp.float32)
    kernel = tiled_kernel(lambda x, y: kernels.sqrt(x[:, None]) * kernels.sqrt(y[None, :]), points)
    identity = stx.identity(2, dtype=np.complex64)
    pick = stx.selection(jnp.array([1]), 2)
    for op in (
        stx.structures.multi_dot((pick, identity, kernel, pick.H)),
        stx.structures.multi_dot((pick, kernel, identity, pick.H)),
    ):
        result = stx.compute(op @ jnp.ones(1, dtype=jnp.float32), limits=NO_FORM, errors="raise")
        assert result.dtype == op.dtype == np.complex64
        np.testing.assert_array_equal(result, [4.0])


def test_typed_identity_preserves_index_map_promises_and_accumulates_at_product_precision():
    with jax.enable_x64():
        indices = jnp.array([0, 0, 0])
        pick = stx.assume(stx.selection(indices, 1), stx.properties.full_column_rank)
        identity = stx.identity(3, dtype=np.float64)
        promoted = identity @ pick
        assert promoted.properties == pick.properties
        vector = jnp.array([2**24, 1, -(2**24)], dtype=jnp.float32)
        for op in (promoted.H, stx.identity(1, dtype=np.float64) @ pick.H):
            result = stx.compute(op @ vector, limits=NO_FORM, errors="raise")
            assert result.dtype == np.float64
            np.testing.assert_array_equal(result, [1.0])

        perm = stx.permutation(jnp.array([1, 0]))
        exact = stx.identity(2, dtype=np.int64) @ perm
        data = jnp.array([2**54 + 1, 2**54 + 3], dtype=np.int64)
        np.testing.assert_array_equal(stx.compute(exact @ data, errors="raise"), data[::-1])


def test_restricted_kernel_repr_uses_the_original_operations_in_both_orientations():
    from structax.operators import Product
    from structax.tensor_ops import TensorNetwork

    def entrywise(a, b):
        return TensorNetwork.from_array(a).multiply(TensorNetwork.from_array(b))

    kernel = tiled_kernel(_gram, jnp.ones((3, 2)), right=jnp.ones((4, 2)))
    mask = stx.sparse(jnp.ones(2), jnp.array([1, 2]), jnp.array([2, 3]), (3, 4))
    pick = stx.selection(jnp.array([0, 2]), 3)
    weighted = stx.tensor_ops.multiply(kernel, mask)
    for restricted, reference in (
        (weighted, entrywise(kernel, mask)),
        (weighted.H, entrywise(kernel.H, mask.H)),
        (pick @ weighted, Product((pick, entrywise(kernel, mask)))),
        ((pick @ weighted).H, Product((entrywise(kernel.H, mask.H), pick.H))),
    ):
        assert repr(restricted) == repr(reference)
        assert "_SelectedKernel" not in str(restricted)
        assert "_MaskedKernel" not in str(restricted)


def test_kernel_restrictions_differentiate_on_their_domains():
    picks = stx.selection(jnp.array([1, 2, 1]), 3)
    mask = stx.sparse(
        jnp.array([2.0, -1.0, 3.0]), jnp.array([1, 2, 1]), jnp.array([2, 1, 2]), (3, 3)
    )
    points = jnp.array([-1.0, 4.0, 9.0])

    def outputs(p):
        kernel = tiled_kernel(lambda x, y: kernels.sqrt(x[:, None]) * kernels.sqrt(y[None, :]), p)
        return (
            stx.compute((picks @ kernel @ picks.H) @ jnp.ones(3), limits=NO_FORM, errors="raise"),
            stx.compute(
                stx.tensor_ops.multiply(mask, kernel) @ jnp.ones(3), limits=NO_FORM, errors="raise"
            ),
        )

    def reference(p):
        a, b = jnp.sqrt(p[1:])
        return jnp.array([a, b, a]) * (2 * a + b), jnp.array([0.0, 5 * a * b, -a * b])

    for f in (
        lambda f: jax.jvp(jax.jit(f), (points,), (jnp.ones(3),)),
        lambda f: jax.grad(lambda p: sum(map(jnp.sum, f(p))))(points),
    ):
        for observed, expected in zip(
            jax.tree.leaves(f(outputs)), jax.tree.leaves(f(reference)), strict=True
        ):
            np.testing.assert_allclose(observed, expected, atol=1e-5)


def test_nested_coordinate_support_keeps_only_common_entries_and_their_derivatives():
    r = stx.selection(jnp.array([1, 1]), 3)
    outer = stx.sparse(jnp.array([2.0, 3.0]), jnp.array([1, 0]), jnp.array([1, 0]), (3, 3))

    def evaluate(points, weights):
        base = tiled_kernel(
            lambda x, y: kernels.sqrt(x[:, None]) * kernels.sqrt(y[None, :]), points
        )
        mask = stx.sparse(weights, jnp.array([1, 1, 1]), jnp.array([0, 1, 1]), (3, 3))
        masked = stx.tensor_ops.multiply(base, mask)
        return stx.results(
            (
                stx.tensor_ops.multiply(masked, outer) @ jnp.ones(3),
                (r @ masked @ r.H) @ jnp.ones(2),
            ),
            limits=NO_FORM,
        )

    def values(points, weights):
        a, b = evaluate(points, weights)
        return jnp.sum(a.value) + jnp.sum(b.value)

    points, weights = jnp.array([-1.0, 4.0, 9.0]), jnp.array([1.0, 3.0, -3.0])
    a, b = evaluate(points, weights)
    assert a.ok and b.ok
    np.testing.assert_array_equal(a.value, [0, 0, 0])
    np.testing.assert_array_equal(b.value, [0, 0])
    gradients = jax.jit(jax.grad(values, argnums=(0, 1)))(points, weights)
    np.testing.assert_array_equal(gradients[0], [0, 0, 0])
    np.testing.assert_array_equal(gradients[1], [0, 24, 24])
    _, tangent = jax.jvp(values, (points, weights), (jnp.ones(3), jnp.ones(3)))
    assert tangent == 48


@pytest.mark.parametrize("backend", ["jax", "torch", "numpy"])
def test_disjoint_empty_and_invalid_sparse_supports(backend):
    xp = {"jax": jnp, "numpy": np}.get(backend)
    if xp is None:
        xp = pytest.importorskip("torch")
    make = xp.asarray
    with stx.use_backend(backend):
        kernel = tiled_kernel(
            lambda x, y: kernels.sqrt(x[:, None]) * kernels.sqrt(y[None, :]), make([-1.0, 4.0, 9.0])
        )

        def masked(rows, cols):
            weights = xp.ones(len(rows))
            return stx.sparse(
                weights, make(rows, dtype=xp.int32), make(cols, dtype=xp.int32), (3, 3)
            )

        first = stx.tensor_ops.multiply(kernel, masked([1], [0]))

        def query(rows):
            return stx.tensor_ops.multiply(first, masked(rows, [2] * len(rows))) @ xp.ones(3)

        q = query([0])
        plan = stx.plan(q, limits=NO_FORM)
        for result in (
            plan.results(q),
            stx.results(query([]), limits=NO_FORM),
        ):
            np.testing.assert_array_equal(result.unwrap(), [0, 0, 0])
        invalid = plan.results(query([3]))
        assert invalid.status == stx.Status.VIOLATED
        assert np.isnan(np.asarray(invalid.value)).all()


def test_sparse_coordinate_intersection_does_not_pack_indices_into_an_int32_key():
    rows, cols = 65537, 65536
    kernel = tiled_kernel(
        lambda x, y: x[:, None] + y[None, :], jnp.ones(rows), right=jnp.ones(cols)
    )

    def mask(i):
        return stx.sparse(jnp.ones(1), jnp.array([i]), jnp.array([3]), (rows, cols))

    # Both flattened addresses are 3 modulo 2**32.
    masked = stx.tensor_ops.multiply(stx.tensor_ops.multiply(kernel, mask(0)), mask(65536))
    result = stx.results(masked @ jnp.ones(cols), limits=NO_FORM)
    np.testing.assert_array_equal(result.unwrap(), np.zeros(rows))


def test_tiled_coordinate_checks_and_plan_reuse():
    x, y = jnp.arange(5.0), jnp.arange(7.0)
    operator = tiled_kernel(_asymmetric, x, right=y, parameters=(jnp.array(2.0),), tile_size=2)
    rhs = jnp.ones(7)

    def query(picks):
        return (stx.selection(jnp.asarray(picks), 5) @ operator) @ rhs

    original = query([0, 4])
    p = plan(original)
    changed = query([1, 3])
    assert p is plan(changed)
    np.testing.assert_allclose(p(changed), [49, 63])
    invalid = p.results(query([0, 5]))
    assert invalid.status == stx.Status.VIOLATED
    assert np.isnan(invalid.value).all()

    sparse = stx.sparse(jnp.ones(2), jnp.array([1, 7]), jnp.array([2, 1]), operator.shape)
    query = stx.tensor_ops.multiply(operator, sparse) @ rhs
    assert plan(query).results(query).status == stx.Status.VIOLATED


def _gram(x, y):
    return x @ y.T


# Full composition sweep; individual families and AD have default representatives.
@pytest.mark.slow
def test_tiled_cg_nystrom_and_randomized_svd():
    rng = np.random.default_rng(4)
    with jax.enable_x64():
        points = jnp.asarray(rng.normal(size=(11, 3)))
        kernel = tiled_kernel(_gram, points, stx.positive_semidefinite, right=None, tile_size=3)
        assert kernel.left is kernel.right
        a = stx.assume(kernel + 0.75 * stx.identity(11), stx.positive_definite)
        rhs = jnp.linspace(-1.0, 1.0, 11)
        expected = np.linalg.solve(points @ points.T + 0.75 * np.eye(11), rhs)
        for preconditioner in (None, stx.preconditioning.Nystrom(4, key=jax.random.key(2))):
            method = stx.methods.CG(rtol=1e-10, max_iterations=40, preconditioner=preconditioner)
            query = stx.solve(a, rhs, method=method)
            p = plan(query)
            if preconditioner is not None:
                assert "Nystrom" in p.explain()
            answer = p.results(query)
            assert answer.ok
            np.testing.assert_allclose(answer.value, expected, atol=1e-9)

        others = jnp.asarray(rng.normal(size=(9, 3)))
        rectangular = tiled_kernel(_gram, points, right=others, tile_size=3)
        query = stx.svdvals(
            rectangular,
            k=3,
            method=stx.methods.RandomizedSVD(oversampling=2),
            key=jax.random.key(3),
        )
        p = plan(query)
        assert p.methods == (stx.methods.RandomizedSVD,)
        answer = p.results(query)
        assert answer.ok
        np.testing.assert_allclose(
            answer.value, np.linalg.svdvals(points @ others.T)[:3], rtol=1e-9
        )


def _convolution_reference(weights, shape, boundary):
    def action(vector):
        data = vector.reshape(shape)
        if boundary == "periodic":
            return ndimage.convolve(data, weights, mode="wrap").ravel()
        return signal.convolve(data, weights, mode=boundary, method="direct").ravel()

    return np.column_stack([action(e) for e in np.eye(prod(shape), dtype=weights.dtype)])


@pytest.mark.slow
@pytest.mark.parametrize(
    "shape,taps",
    [((6,), (4,)), ((3, 4), (2, 3)), pytest.param((3, 2, 3), (2, 2, 2), marks=pytest.mark.slow)],
)
@pytest.mark.parametrize("boundary", ["periodic", "full", "same", "valid"])
@pytest.mark.parametrize("complex_weights", [False, True])
def test_convolution_actions_adjoint_transpose_and_diagonals(
    shape, taps, boundary, complex_weights
):
    rng = np.random.default_rng(3)
    weights = rng.normal(size=taps)
    if complex_weights:
        weights = weights + 0.25j * rng.normal(size=taps)
    matrix = _convolution_reference(weights, shape, boundary)
    with jax.enable_x64():
        operator = convolution(jnp.asarray(weights), shape, boundary=boundary)
        assert operator.shape == matrix.shape
        for a, dense in ((operator, matrix), (operator.H, matrix.conj().T), (operator.T, matrix.T)):
            rhs = jnp.asarray(rng.normal(size=(a.shape[1], 2)) + 0.5j)
            q = a @ rhs
            p = plan(q)
            assert p is plan(a @ (rhs + 1))
            answer = p.results(q)
            assert answer.ok
            np.testing.assert_allclose(answer.value, dense @ rhs, atol=3e-14)
            for query in _offsets(a)[:3]:
                np.testing.assert_allclose(
                    value(query), np.diagonal(dense, query.offset), atol=3e-14
                )
        if matrix.shape[0] == matrix.shape[1]:
            np.testing.assert_allclose(value(stx.trace(operator)), np.trace(matrix), atol=3e-14)


@pytest.mark.parametrize("boundary", ["periodic", "valid"])
def test_convolution_kernel_larger_than_input(boundary):
    kernel = np.arange(12, dtype=np.float32).reshape(4, 3)
    shape = (2, 1)
    a = convolution(jnp.asarray(kernel), shape, boundary=boundary)
    matrix = _convolution_reference(kernel, shape, boundary)
    assert a.shape == matrix.shape
    np.testing.assert_allclose(value(a @ jnp.arange(2.0)), matrix @ [0, 1], atol=8e-6)


@pytest.mark.slow
@pytest.mark.parametrize("complex_weights", [False, True])
def test_periodic_convolution_exact_solve_and_logdet(complex_weights):
    if complex_weights:
        rng = np.random.default_rng(0)
        weights = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        weights = (weights + weights[::-1, ::-1].conj()) / 2
        weights[1, 1] += abs(weights).sum() + 1
        shape = (7, 9)
    else:
        weights = np.array([[0.0, 0.2, 0.0], [0.3, 3.0, 0.3], [0.0, 0.2, 0.0]])
        shape = (4, 5)
    matrix = _convolution_reference(weights, shape, "periodic")
    with jax.enable_x64():
        operator = stx.assume(convolution(jnp.asarray(weights), shape), stx.positive_definite)
        rhs = jnp.linspace(-1, 1, prod(shape))
        query = (stx.solve(operator, rhs), stx.logdet(operator))
        p = plan(query)
        assert {"solve_diagonal", "logdet_periodic_convolution", "apply_kron"} <= {
            rule.name for rule in p.rules_used
        }
        solve, logdet = p.results(query)
        assert solve.ok and logdet.ok
        np.testing.assert_allclose(solve.value, np.linalg.solve(matrix, rhs), atol=2e-14)
        np.testing.assert_allclose(logdet.value, np.linalg.slogdet(matrix)[1], atol=2e-14)
        bad = convolution(-jnp.asarray(weights), shape, stx.positive_definite)
        query = stx.logdet(bad)
        answer = plan(query).results(query)
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value)


def test_finite_convolution_lsmr_and_cg():
    with jax.enable_x64():
        weights = jnp.array([0.15, 2.0, 0.15])
        x = jnp.linspace(-1, 1, 9)
        full = convolution(weights, (9,), boundary="full")
        y = value(full @ x)
        method = stx.methods.LSMR(rtol=1e-11, max_iterations=30)
        np.testing.assert_allclose(value(stx.lstsq(full, y, method=method)), x, atol=2e-10)

        same = convolution(weights, (9,), stx.positive_definite, boundary="same")
        method = stx.methods.CG(rtol=1e-11, max_iterations=30, preconditioner=None)
        np.testing.assert_allclose(
            value(stx.solve(same, value(same @ x), method=method)), x, atol=2e-10
        )


@pytest.mark.slow
@pytest.mark.parametrize("boundary", ["periodic", "same", "full", "valid"])
def test_jax_kernel_weights_and_points_jit_grad_and_jvp(boundary):
    x = jnp.linspace(0, 1, 5)
    y = jnp.linspace(-1, 1, 7)
    rhs = jnp.arange(7.0) / 7
    w = jnp.array([0.5, 0.25, -1.0])
    weight = jnp.asarray(0.8)
    basis = jnp.asarray(
        np.stack(
            [
                _convolution_reference(np.eye(3, dtype=np.float32)[i], (5,), boundary)
                for i in range(3)
            ]
        )
    )

    def actual(left, scale, weights):
        a = tiled_kernel(_asymmetric, left, right=y, parameters=(scale,), tile_size=2)
        result = stx.compute(a @ rhs, rules=RULES, limits=NO_FORM)
        operator = convolution(weights, (5,), boundary=boundary)
        return kernels.real(stx.compute(operator @ result, rules=RULES, limits=NO_FORM))

    def reference(left, scale, weights):
        return (weights @ basis.reshape(3, -1)).reshape(basis.shape[1:]) @ (
            _asymmetric(left, y, scale) @ rhs
        )

    primals = (x, weight, w)
    directions = (jnp.ones_like(x), jnp.asarray(0.25), jnp.arange(3.0))
    expected, expected_tangent = jax.jvp(reference, primals, directions)
    observed, tangent = jax.jvp(jax.jit(actual), primals, directions)
    np.testing.assert_allclose(observed, expected, atol=3e-6)
    np.testing.assert_allclose(tangent, expected_tangent, atol=5e-6)

    def squared(function):
        return lambda *args: jnp.sum(function(*args) ** 2)

    gradients = jax.grad(squared(jax.jit(actual)), argnums=(0, 1, 2))(*primals)
    expected_gradients = jax.grad(squared(reference), argnums=(0, 1, 2))(*primals)
    for observed, expected in zip(gradients, expected_gradients, strict=True):
        np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.torch
def test_torch_cpu_actions_and_autograd():
    torch = pytest.importorskip("torch")
    left = torch.linspace(-1, 1, 5, dtype=torch.float64).requires_grad_()
    right = torch.linspace(-2, 2, 7, dtype=torch.float64).requires_grad_()
    scale = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([0.5, 0.25, -1.0], dtype=torch.float64, requires_grad=True)
    rhs = torch.arange(15, dtype=torch.float64).reshape(5, 3) / 12
    operator = tiled_kernel(_asymmetric, left, right=right, parameters=(scale,), tile_size=2)
    forward = value(operator.H @ rhs)
    torch.testing.assert_close(operator.H.matvec(rhs), forward)
    conv = convolution(weights, (7,), boundary="same")
    output = value(conv @ forward).real
    basis = torch.as_tensor(
        np.stack([_convolution_reference(np.eye(3)[i], (7,), "same") for i in range(3)])
    )
    kernel_matrix = _asymmetric(left, right, scale)
    expected = (weights @ basis.reshape(3, -1)).reshape(7, 7) @ (kernel_matrix.T @ rhs)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(value(stx.diagonal(operator, 1)), kernel_matrix.diagonal(1))
    arguments = (left, right, scale, weights)
    gradients = torch.autograd.grad(output.square().sum(), arguments)
    expected_gradients = torch.autograd.grad(expected.square().sum(), arguments)
    for observed, reference in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(observed, reference)


def test_tiled_and_convolution_input_validation():
    for tile_size in (0, -1, 1.5, True):
        with pytest.raises((TypeError, ValueError), match="tile_size"):
            tiled_kernel(_gram, np.ones((3, 2)), tile_size=tile_size)
    with pytest.raises(ValueError, match="matching trailing shapes"):
        tiled_kernel(_gram, np.ones((3, 2)), right=np.ones((3, 1)))
    with pytest.raises(ValueError, match="finite nonnegative real scalar"):
        tiled_kernel(_gram, np.ones((3, 2)), bound=np.inf)
    with pytest.raises(ValueError, match="at least as large|contain"):
        convolution(np.ones((3, 1)), (2, 2), boundary="valid")
    with pytest.raises(ValueError, match="boundary"):
        convolution(np.ones(3), (2,), boundary="unknown")


@jax.enable_x64()
# Full composition sweep; individual families and AD have default representatives.
@pytest.mark.slow
def test_cross_lane_default_rules_and_scipy_static_pattern():
    from scipy.sparse import csc_matrix

    from structax.interop.scipy import from_scipy_sparse

    # 1. from_scipy_sparse(..., static_pattern=True) plans sparse direct Cholesky + SelInv at form=0
    n = 6
    tri = 4.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    op = from_scipy_sparse(csc_matrix(tri), stx.positive_definite, static_pattern=True)
    assert isinstance(op, StaticSparse)
    rhs = jnp.ones(n, dtype=jnp.float64)
    sol, ld, inv_diag = stx.results(
        (stx.solve(op, rhs), stx.logdet(op), stx.diagonal(stx.inv(op))),
        limits=NO_FORM,
    )
    assert sol.ok and ld.ok and inv_diag.ok
    np.testing.assert_allclose(sol.value, np.linalg.solve(tri, np.ones(n)), atol=1e-12)
    np.testing.assert_allclose(ld.value, np.linalg.slogdet(tri)[1], atol=1e-12)
    np.testing.assert_allclose(inv_diag.value, np.diag(np.linalg.inv(tri)), atol=1e-12)

    # 2. TiledKernel + PivotedCholesky CG at Limits(max_dense_entries=0)
    pts = jnp.linspace(-1.0, 1.0, 10, dtype=jnp.float64)

    def rbf(x, y):
        diff = x[:, None] - y[None, :]
        return jnp.exp(-0.5 * diff * diff)

    k_tiled = stx.assume(
        stx.structures.tiled_kernel(rbf, pts, tile_size=4)
        + 0.2 * stx.identity(10, dtype=np.float64),
        stx.positive_definite,
    )
    b = jnp.linspace(0.5, 1.5, 10, dtype=jnp.float64)
    ans = stx.results(
        stx.solve(
            k_tiled,
            b,
            method=stx.methods.CG(
                rtol=1e-10, preconditioner=stx.preconditioning.PivotedCholesky(rank=5)
            ),
        ),
        limits=NO_FORM,
    )
    assert ans.ok
    expected = np.linalg.solve(np.asarray(rbf(pts, pts)) + 0.2 * np.eye(10), np.asarray(b))
    np.testing.assert_allclose(ans.value, expected, rtol=1e-8)

    # 3. Block-tridiagonal & semiseparable both compose through default rules + forms.sqrt_factor
    d_blocks = jnp.broadcast_to(4.0 * jnp.eye(2, dtype=jnp.float64), (4, 2, 2))
    l_blocks = jnp.broadcast_to(-0.4 * jnp.eye(2, dtype=jnp.float64), (3, 2, 2))
    bt = stx.structures.block_tridiagonal(d_blocks, l_blocks, stx.positive_definite, upper=None)
    ss = stx.state_space.semiseparable(
        jnp.full((8,), 3.0, dtype=jnp.float64),
        jnp.full((8, 1), 0.2, dtype=jnp.float64),
        jnp.full((8, 1), 0.2, dtype=jnp.float64),
        stx.positive_definite,
        transitions=jnp.full((7, 1), 0.7, dtype=jnp.float64),
        chunk_size=4,
    )
    key = jax.random.key(11)
    for structured in (bt, ss):
        s_res, l_res, d_res, z_res = stx.results(
            (
                stx.solve(structured, jnp.ones(8, dtype=jnp.float64)),
                stx.logdet(structured),
                stx.diagonal(stx.inv(structured)),
                stx.sample(structured, key),
            ),
            limits=NO_FORM,
        )
        assert s_res.ok and l_res.ok and d_res.ok and z_res.ok


def test_periodic_convolution_accepts_rounding_and_checks_genuine_asymmetry():
    with jax.enable_x64():
        original = np.random.default_rng(12).normal(size=(5, 5)) * 0.1
        weights = signal.convolve(original, original[::-1, ::-1], method="direct")
        weights[4, 4] += 2.0
        # Exercise a one-ulp discrepancy on SciPy versions whose direct sum is symmetric.
        weights[0, 0] = np.nextafter(weights[0, 0], np.inf)
        assert 0 < np.max(np.abs(weights - weights[::-1, ::-1])) < 1e-15
        shape = (11, 12)
        symmetric = convolution(jnp.asarray(weights), shape, stx.positive_definite)
        query = stx.logdet(symmetric)
        answer = plan(query).results(query)
        assert answer.ok
        expected = np.linalg.slogdet(_convolution_reference(weights, shape, "periodic"))[1]
        np.testing.assert_allclose(answer.value, expected, rtol=2e-14, atol=2e-14)
        weights[0, 0] += 0.01
        asymmetric = convolution(jnp.asarray(weights), shape, stx.positive_definite)
        query = stx.logdet(asymmetric)
        answer = plan(query).results(query)
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value)


def test_circulant_logdet_rounding_tolerance_preserves_its_action():
    with jax.enable_x64():
        column = np.array([3.0, 0.2, 0.5, np.nextafter(0.2, np.inf)])
        circulant = stx.circulant(jnp.asarray(column), stx.positive_definite)
        expected = np.stack([np.roll(column, i) for i in range(4)], axis=1)
        np.testing.assert_allclose(value(stx.logdet(circulant)), np.linalg.slogdet(expected)[1])
        np.testing.assert_allclose(value(circulant @ jnp.arange(4.0)), expected @ np.arange(4.0))
        query = stx.logdet(
            stx.circulant(jnp.asarray(column + [0, 0.01, 0, 0]), stx.positive_definite)
        )
        assert plan(query).results(query).status == stx.Status.VIOLATED


def test_tiled_kernel_apply_and_diagonal():
    points = np.arange(5, dtype=np.float64)

    def block(x, y):
        assert len(x) <= 2 and len(y) <= 2
        return 1 + x[:, None] * y[None, :]

    operator = tiled.tiled_kernel(block, points, tile_size=2)
    assert type(operator).__module__ == "structax.families.tiled.tiled"
    matrix = 1 + points[:, None] * points[None, :]
    queries = (operator @ points, stx.diagonal(operator))
    answers = stx.results(queries, limits=stx.Limits(max_dense_entries=0))
    assert all(answer.ok for answer in answers)
    np.testing.assert_allclose(answers[0].value, matrix @ points)
    np.testing.assert_allclose(answers[1].value, np.diag(matrix))


@pytest.mark.parametrize(
    *representative_cases(("shape", [(5, 7), (5, 5)]), ("tile_size", [1, 2, 4, 16]))
)
def test_tiled_actions_and_matched_diagonals_smoke(tile_size, shape):
    test_tiled_actions_and_matched_diagonals(tile_size, shape)


@pytest.mark.parametrize(
    *representative_cases(
        ("complex_weights", [False, True]),
        ("boundary", ["periodic", "full", "same", "valid"]),
        (
            "shape,taps",
            [
                ((6,), (4,)),
                ((3, 4), (2, 3)),
                pytest.param((3, 2, 3), (2, 2, 2), marks=pytest.mark.slow),
            ],
        ),
    )
)
def test_convolution_actions_adjoint_transpose_and_diagonals_smoke(
    shape, taps, boundary, complex_weights
):
    test_convolution_actions_adjoint_transpose_and_diagonals(shape, taps, boundary, complex_weights)


@pytest.mark.parametrize(*representative_cases(("complex_weights", [False, True])))
def test_periodic_convolution_exact_solve_and_logdet_smoke(complex_weights):
    test_periodic_convolution_exact_solve_and_logdet(complex_weights)


@pytest.mark.parametrize(*representative_cases(("boundary", ["periodic", "same", "full", "valid"])))
def test_jax_kernel_weights_and_points_jit_grad_and_jvp_smoke(boundary):
    test_jax_kernel_weights_and_points_jit_grad_and_jvp(boundary)
