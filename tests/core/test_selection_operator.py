"""The selection leaf, x ↦ x[indices], and its scatter-add adjoint."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

rng = np.random.default_rng(12)

n = 7

indices = jnp.asarray([4, 0, 4, 6, 2])  # 4 is picked twice

dense = jnp.zeros((5, n)).at[jnp.arange(5), indices].set(1.0)


def test_it_picks_and_its_adjoint_adds_back():
    R = stx.selection(indices, n)
    x, y = jnp.asarray(rng.standard_normal(n)), jnp.asarray(rng.standard_normal(5))
    assert R.shape == (5, n)
    np.testing.assert_allclose(stx.compute(R @ x), dense @ x)
    np.testing.assert_allclose(stx.compute(R.H @ y), dense.T @ y)


def test_several_right_hand_sides():
    R = stx.selection(indices, n)
    X = jnp.asarray(rng.standard_normal((n, 3)))
    np.testing.assert_allclose(stx.compute(R @ X), dense @ X)


def test_one_plan_serves_new_indices_of_the_same_length():
    x = jnp.arange(n, dtype=float)
    plan = stx.plan(stx.selection(indices, n) @ x)
    for positions in (indices, jnp.asarray([1, 1, 3, 5, 0])):
        query = stx.selection(positions, n) @ x
        assert stx.plan(query) is plan
        np.testing.assert_array_equal(plan(query), x[positions])


def test_the_norm_bound_is_the_root_of_the_largest_multiplicity():
    bound = stx.selection(indices, n).norm_bound()
    assert np.isclose(bound, np.sqrt(2.0))
    assert np.isclose(bound, np.linalg.norm(np.asarray(dense), 2))


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_multiplicities_can_exceed_the_index_dtype(backend):
    array = jnp.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor
    repeated = stx.selection(array(np.ones(300, dtype=np.int8)), 3)
    np.testing.assert_allclose(repeated.H.norm_bound(), np.sqrt(300), rtol=1e-6)


@pytest.mark.usefixtures("jax_x64_disabled")
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_small_diagonals_check_indices_against_large_logical_dimensions(backend):
    array = jnp.asarray if backend == "jax" else pytest.importorskip("torch").as_tensor

    def diagonal(positions, n):
        return stx.results(
            stx.diagonal(stx.selection(positions, n)), limits=stx.Limits(max_dense_entries=0)
        )

    if backend == "jax":
        diagonal = jax.jit(diagonal, static_argnums=1)
    result = diagonal(array(np.array([0, 1, 1], dtype=np.int16)), 2**33 + 2)
    assert result.ok
    np.testing.assert_array_equal(result.value, [1, 1, 0])

    n = 2**31 + 4
    raw = np.array([0, n - 1, 2], dtype=np.uint32)
    positions = array(raw)
    np.testing.assert_array_equal(stx.selection(positions, n).checked_indices(), raw)
    good = diagonal(positions, n)
    assert good.ok
    np.testing.assert_array_equal(good.value, [1, 0, 1])
    raw[1] = n
    bad = diagonal(array(raw), n)
    assert bad.status == stx.Status.VIOLATED and np.isnan(np.asarray(bad.value)).all()


@pytest.mark.usefixtures("jax_x64_disabled")
@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_wide_numpy_indices_cannot_alias_a_valid_jax_index(dtype):
    vector = jnp.array([11.0, 22.0])
    positions = np.array([2**32 + 1], dtype=dtype)
    bad = stx.selection(positions, 2)
    good = stx.selection(np.array([1], dtype=dtype), 2)
    plan = stx.plan(good @ vector)
    assert plan(good @ vector)[0] == 22
    np.testing.assert_array_equal(bad.checked_indices(), [0])
    for result in (
        plan.results(bad @ vector),
        jax.jit(lambda x: plan.results(bad @ x))(vector),
    ):
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()
    with pytest.raises(ValueError, match="jax_enable_x64"):
        stx.compute(stx.diagonal(stx.selection(positions, 2**33)))


@pytest.mark.parametrize("picks,width", [([0, 4, 2], 5), ([0, 2, 2, 1, 0], 3)])
def test_selection_diagonal_uses_the_shorter_side_in_each_orientation(picks, width):
    r = stx.selection(jnp.array(picks), width)
    queries = tuple(stx.diagonal(operator) for operator in (r, r.T, r.H))
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
    expected = np.diag(np.eye(width)[picks])
    for answer in plan.results(queries):
        assert answer.ok
        np.testing.assert_array_equal(answer.value, expected)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_square_selection_and_permutation_use_the_fixed_indices_for_diagonal_and_trace(backend):
    picks = np.array([0, 3, 2, 1], dtype=np.uint16)
    array = jnp.asarray if backend == "jax" else pytest.importorskip("torch").from_numpy
    indices = array(picks)
    for operator in (stx.selection(indices, 4), stx.permutation(indices)):
        queries = stx.diagonal(operator), stx.trace(operator.H)
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
        tree = plan.explain().split("\n\nRules")[0]
        assert "diagonal_selection" in tree and "diagonal_by_columns" not in tree
        diagonal, trace = plan.results(queries)
        assert diagonal.ok and trace.ok
        assert np.asarray(diagonal.value).dtype.kind == "f"
        np.testing.assert_array_equal(diagonal.value, [1, 0, 1, 0])
        assert trace.value == 2


def test_an_invalid_index_beyond_the_diagonal_violates_the_answer():
    def queries(tail):
        r = stx.selection(jnp.array([0, 1, tail]), 2)
        return stx.diagonal(r), stx.diagonal(r.H)

    plan = stx.plan(queries(0), limits=stx.Limits(max_dense_entries=0))
    for answer in plan.results(queries(2)):
        assert answer.status == stx.Status.VIOLATED and np.isnan(answer.value).all()


def test_empty_selection_has_an_empty_diagonal():
    r = stx.selection(jnp.array([], dtype=jnp.int32), 0)
    query = stx.diagonal(r)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    answer = plan.results(query)
    assert answer.ok and answer.value.shape == (0,)
    assert all(step.op != "map" for step in plan._program.body)


@pytest.mark.parametrize("adjoint_first", [False, True])
def test_the_gram_trace_propagates_an_invalid_selection_index(adjoint_first):
    def query(last):
        r = stx.selection(jnp.array([1, 1, last]), 2)
        return stx.trace(r.H @ r if adjoint_first else r @ r.H)

    valid = query(0)
    plan = stx.plan(valid, limits=stx.Limits(max_dense_entries=0))
    answer = plan.results(valid)
    assert answer.ok and answer.value == 3
    failed = plan.results(query(-1))
    assert failed.status == stx.Status.VIOLATED and np.isnan(failed.value)


def test_repeated_indices_give_a_semidefinite_gram_and_damped_cg_uses_its_action():
    picks = np.array([2, 2, 0, 0])
    r = stx.selection(jnp.asarray(picks), 4)
    facts = stx.rules.infer(r, stx.api.default_rules)
    rank_properties = {
        stx.properties.unitary,
        stx.properties.isometric,
        stx.invertible,
        stx.properties.full_row_rank,
        stx.properties.full_column_rank,
    }
    assert facts.isdisjoint(rank_properties)
    for gram in (r.H @ r, r @ r.H):
        facts = stx.rules.infer(gram, stx.api.default_rules)
        assert stx.positive_semidefinite in facts and stx.positive_definite not in facts

    matrix = np.random.default_rng(91).standard_normal((4, 3))
    selected = r @ stx.dense(jnp.asarray(matrix))
    damped = selected.H @ selected + stx.identity(3)
    assert stx.positive_definite in stx.rules.infer(damped, stx.api.default_rules)
    rhs = jnp.array([2.0, 0.5, -1.0])
    query = stx.solve(damped, rhs, method=stx.methods.CG(rtol=1e-12, preconditioner=None))
    answer = stx.results(query, limits=stx.Limits(max_dense_entries=0))
    reference = matrix[picks].T @ matrix[picks] + np.eye(3)
    assert answer.ok
    expected = np.linalg.solve(reference, rhs)
    np.testing.assert_allclose(answer.value, expected, rtol=1e-12, atol=1e-12)


def test_composes_with_a_dense_matrix_and_a_solve():
    """A Gram matrix of selected rows, Rᴴ R + λ I, solved without forming R."""
    R = stx.selection(indices, n)
    G = stx.assume(R.H @ R + 0.5 * stx.identity(n), stx.positive_definite)
    b = jnp.asarray(rng.standard_normal(n))
    answer = stx.results(stx.solve(G, b, method=stx.methods.CG(rtol=1e-12)))
    expected = jnp.linalg.solve(dense.T @ dense + 0.5 * jnp.eye(n), b)
    assert answer.ok
    np.testing.assert_allclose(answer.value, expected, rtol=1e-10)


def test_derivatives_with_respect_to_the_values_and_not_the_indices():
    def picked(x):
        return stx.compute(stx.selection(indices, n) @ x).sum()

    x = jnp.asarray(rng.standard_normal(n))
    np.testing.assert_allclose(jax.grad(picked)(x), dense.sum(axis=0))
    v = jnp.asarray(rng.standard_normal(n))
    np.testing.assert_allclose(jax.jvp(picked, (x,), (v,))[1], (dense @ v).sum())
    np.testing.assert_allclose(jax.jit(jax.grad(picked))(x), dense.sum(axis=0))


def test_indices_must_be_integers_in_range():
    with pytest.raises(TypeError):
        stx.selection(jnp.asarray([0.0, 1.0]), n)
    with pytest.raises(ValueError):
        stx.selection(jnp.asarray([[0, 1]]), n)


def test_selection_requires_a_static_nonnegative_size():
    for size in (True, 2.5, jnp.array(2)):
        with pytest.raises(TypeError, match="static nonnegative integer"):
            stx.selection(indices, size)
    with pytest.raises(ValueError, match="nonnegative"):
        stx.selection(indices, -1)
    with pytest.raises(ValueError, match="empty indices"):
        stx.selection(indices, 0)
    with pytest.raises(TypeError, match="integer array"):
        stx.selection(jnp.array([False, True]), 3)


@pytest.mark.parametrize("size", [0, 4])
def test_empty_selection_and_its_adjoint(size):
    r = stx.selection([], size)
    assert r.shape == (0, size) and r.H.shape == (size, 0)
    assert r.norm_bound() == 0
    picked, added = stx.results((r @ np.ones((size, 2)), r.H @ np.empty((0, 2))))
    assert picked.ok and added.ok
    assert picked.value.shape == (0, 2)
    np.testing.assert_array_equal(added.value, np.zeros((size, 2)))


@pytest.mark.parametrize("adjoint", [False, True])
def test_selection_indices_have_no_tangent_or_cotangent(adjoint):
    def query(i, values):
        r = stx.selection(i, n)
        return (r.H if adjoint else r) @ values

    matrix = dense.T if adjoint else dense
    values = jnp.arange(matrix.shape[1], dtype=float)
    plan = stx.plan(query(indices, values))
    assert plan._forward.floating == (1,)
    ((_, _, varied, _),) = plan._reverse._contributions
    assert varied == {1}

    def action(i, values):
        return plan(query(i, values))

    direction = 1 + values
    weights = jnp.arange(matrix.shape[0], dtype=float) + 0.5
    di = np.zeros(indices.shape, dtype=jax.dtypes.float0)
    value, tangent = jax.jvp(action, (indices, values), (di, direction))
    bar_i, bar_values = jax.vjp(action, indices, values)[1](weights)
    assert bar_i.dtype == jax.dtypes.float0 and bar_i.shape == indices.shape
    np.testing.assert_allclose(value, matrix @ values)
    np.testing.assert_allclose(tangent, matrix @ direction)
    np.testing.assert_allclose(bar_values, matrix.T @ weights)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.int64])
def test_selection_bounds_are_checked_at_runtime(adjoint, dtype):
    large = 2**53 + 1
    values = jnp.array([large, 2] if adjoint else [0, large, 2], dtype=dtype)

    @jax.jit
    def action(positions, x):
        r = stx.selection(positions, 3)
        return stx.results((r.H if adjoint else r) @ x)

    valid = action(jnp.array([1, 2]), values)
    assert valid.ok and valid.value.dtype == dtype
    np.testing.assert_array_equal(
        valid.value, jnp.array([0, large, 2] if adjoint else [large, 2], dtype=dtype)
    )
    for indices in ([-1, 2], [1, 3]):
        failed = action(jnp.array(indices), values)
        assert failed.status == stx.Status.VIOLATED and failed.value.dtype == dtype
        if dtype == jnp.int64:
            assert (failed.value == 0).all()
        else:
            assert np.isnan(failed.value).all()


def test_failed_exact_selection_does_not_affect_a_floating_selections_derivatives():
    def selected(x):
        valid = stx.selection(jnp.array([2, 0, 2]), 3) @ x
        invalid = stx.selection(jnp.array([-1]), 3) @ x.astype(jnp.int32)
        return stx.results((valid, invalid))

    x = jnp.array([1.5, 2.5, 3.5])
    tangents = jnp.array([0.25, 0.5, 1.0])
    (floating, exact), (dy, di) = jax.jit(lambda v, dv: jax.jvp(selected, (v,), (dv,)))(x, tangents)
    assert floating.ok and exact.status == stx.Status.VIOLATED
    np.testing.assert_array_equal(exact.value, [0])
    assert di.value.dtype == jax.dtypes.float0
    np.testing.assert_allclose(dy.value, tangents[jnp.array([2, 0, 2])])
    grad = jax.jit(jax.grad(lambda v: selected(v)[0].value.sum()))(x)
    np.testing.assert_allclose(grad, [1.0, 0.0, 2.0])


@pytest.mark.torch
def test_torch_selection_and_its_gradient():
    torch = pytest.importorskip("torch")
    idx = torch.tensor(np.asarray(indices))
    x = torch.tensor(rng.standard_normal(n), requires_grad=True)
    value = stx.compute(stx.selection(idx, n) @ x).sum()
    value.backward()
    np.testing.assert_allclose(x.grad.numpy(), np.asarray(dense.sum(axis=0)))


@pytest.mark.usefixtures("jax_x64_disabled")
def test_numpy_index_sharing_is_independent_of_values_when_jax_narrows_indices():

    def query(i):
        gram = stx.selection(i, 2).H @ stx.selection(i, 2)
        return stx.solve(gram + stx.identity(2), jnp.ones(2))

    good = query(np.array([1, 1, 0], dtype=np.int64))
    bad = query(np.array([1, 2**32 + 1, 0], dtype=np.int64))
    limits = stx.Limits(max_dense_entries=0)
    plan = stx.plan(good, limits=limits)
    assert stx.plan(bad, limits=limits) is plan
    np.testing.assert_allclose(plan(good), [1 / 2, 1 / 3])
    assert plan.results(bad).status == stx.Status.VIOLATED


def test_selection_reference_preserves_coordinate_identity_and_interval(backend):
    x = backend.array(np.arange(5.0))
    positions = backend.array(np.array([4, 1], dtype=np.int32))
    selected = stx.selection(positions, 5, like=x)
    assert selected.indices is positions
    np.testing.assert_array_equal(stx.compute(selected @ x), [4, 1])
    for interval in (stx.selection(slice(1, 4), 5, like=x), stx.selection(range(1, 4), 5)):
        assert interval.interval == (1, 4)
        np.testing.assert_array_equal(stx.compute(interval @ x), [1, 2, 3])
    with pytest.raises(TypeError, match="integer"):
        stx.selection([1.5], 5, like=x)


@pytest.mark.usefixtures("jax_x64_disabled")
def test_selection_reference_does_not_truncate_host_indices():
    x = jnp.array([11.0, 22.0])
    selected = stx.selection(np.array([2**32 + 1]), 2, like=x)
    result = stx.results(selected @ x)
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(result.value).all()
