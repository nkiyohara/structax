"""Forms whose arrays coincide when a matrix occurs in several orientations."""

from itertools import product

import jax
import numpy as np
import pytest
import scipy.linalg as sla
from support.arrays import to_host_array

import structax as stx
from structax.ir import Value, layout
from structax.rules import forms
from structax.serialization import load_plan, save_plan

VIEWS = ("plain", "T", "H", "conj")
COMBINATIONS = {
    "kron": (stx.kron, np.kron),
    "block_diag": (stx.block_diag, sla.block_diag),
}


def view(a, name):
    if name == "conj":
        return a.conj()
    if name == "H" and isinstance(a, np.ndarray):
        return a.conj().T
    return a if name == "plain" else getattr(a, name)


def matrix(shape, complex_, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=shape)
    return a + 1j * rng.normal(size=shape) if complex_ else a


@pytest.fixture(params=sorted(COMBINATIONS))
def combination(request):
    return COMBINATIONS[request.param]


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("shape", [(3, 3), (3, 2)])
def test_singular_values_of_every_pair_of_views(backend, combination, shape, complex_):
    combine, reference = combination
    entries = matrix(shape, complex_)
    array = backend.array(entries)
    x = stx.dense(array)
    for left, right in product(VIEWS, repeat=2):
        dense = reference(view(entries, left), view(entries, right))
        expected = np.linalg.svd(dense, compute_uv=False)
        copy = stx.dense(backend.array(view(entries, right).copy()))
        for other, inputs in ((view(x, right), 1), (copy, 2)):
            query = stx.svdvals(combine(view(x, left), other))
            plan = stx.plan(query)
            assert len(plan._program.inputs) == inputs, (left, right)
            np.testing.assert_allclose(
                to_host_array(plan(query)),
                expected,
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"{left}, {right}",
            )


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("shape", [(2, 2), (3, 2)])
def test_singular_values_of_three_shared_factors(backend, shape, complex_):
    entries = matrix(shape, complex_)
    x = stx.dense(backend.array(entries))
    query = stx.svdvals(stx.kron(x, x.T, x))
    plan = stx.plan(query)
    assert len(plan._program.inputs) == 1
    dense = np.kron(np.kron(entries, entries.T), entries)
    expected = np.linalg.svd(dense, compute_uv=False)
    np.testing.assert_allclose(to_host_array(plan(query)), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("orientation", ["T", "H"])
@pytest.mark.parametrize("shape", [(3, 3), (3, 2)])
def test_least_squares_keeps_the_singular_subspaces_apart(
    backend, combination, shape, orientation, complex_
):
    # A swap of U and V keeps every singular value, so compare the whole pseudoinverse.
    # For a square matrix their shapes agree, and only the entries reveal a swap.
    combine, reference = combination
    entries = matrix(shape, complex_)
    x = stx.dense(backend.array(entries))
    dense = reference(entries, view(entries, orientation))
    rhs = backend.array(np.eye(len(dense), dtype=entries.dtype))
    query = stx.lstsq(combine(x, getattr(x, orientation)), rhs, rtol=1e-8)
    plan = stx.plan(query)
    assert len(plan._program.inputs) == 2
    answer = plan.results(query)
    assert np.all(to_host_array(answer.ok))
    np.testing.assert_allclose(
        to_host_array(answer.value), np.linalg.pinv(dense, rcond=1e-8), rtol=1e-11, atol=1e-11
    )


def retained_arrays(plan):
    (positions,) = (
        positions
        for form, (_, positions) in plan._assembled.forms.items()
        if form.shape == forms.isometric
    )
    return len(positions)


@pytest.mark.parametrize("complex_", [False, True])
def test_mapped_blocks_keep_one_copy_of_a_shared_form(backend, combination, complex_):
    combine, reference = combination
    entries = matrix((2, 3, 2), complex_)
    adjoints = entries.conj().swapaxes(-1, -2)
    stack = stx.structures.mapped_direct_sum
    array = backend.array(entries)
    shared = stack(lambda s: combine(stx.dense(s), stx.dense(s).H), array)
    copied = stack(
        lambda s, t: combine(stx.dense(s), stx.dense(t)), array, backend.array(adjoints.copy())
    )
    dense = sla.block_diag(*(reference(a, a.conj().T) for a in entries))
    rhs = backend.array(np.eye(len(dense), dtype=entries.dtype))
    counts = []
    for operator in (shared, copied):
        query = stx.lstsq(operator, rhs, rtol=1e-8)
        plan = stx.plan(query)
        counts.append(retained_arrays(plan))
        np.testing.assert_allclose(
            to_host_array(plan(query)), np.linalg.pinv(dense, rcond=1e-8), rtol=1e-11, atol=1e-11
        )
    assert 2 * counts[0] == counts[1]


def test_saved_plan_replays_a_shared_form(backend, combination, tmp_path):
    combine, reference = combination

    def queries(entries):
        x = stx.dense(backend.array(entries))
        a = combine(x, x.T)
        return stx.svdvals(a), stx.lstsq(a, backend.array(np.ones(a.shape[0])), rtol=1e-8)

    plan = stx.plan(queries(matrix((3, 2), False)))
    save_plan(plan, tmp_path / "plan.json")
    restored = load_plan(tmp_path / "plan.json")
    assert restored.rules_used == plan.rules_used
    entries = matrix((3, 2), False, seed=1)
    dense = reference(entries, entries.T)
    values, solution = map(to_host_array, restored(queries(entries)))
    np.testing.assert_allclose(
        values, np.linalg.svd(dense, compute_uv=False), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        solution, np.linalg.pinv(dense, rcond=1e-8).sum(1), rtol=1e-11, atol=1e-11
    )


def differentiate(backend, loss, entries):
    array = backend.array(entries)
    if backend.name == "torch":
        array.requires_grad_()
        loss(array).backward()
        return to_host_array(array.grad)
    return np.asarray(jax.grad(loss)(array))


def central_difference(loss, entries, step=1e-6):
    result = np.zeros_like(entries)
    for index in np.ndindex(entries.shape):
        shift = np.zeros_like(entries)
        shift[index] = step
        result[index] = (loss(entries + shift) - loss(entries - shift)) / (2 * step)
    return result


def well_conditioned():
    return matrix((3, 3), False) + 3 * np.eye(3)


def test_least_squares_gradient_accumulates_over_shared_occurrences(autodiff_backend, combination):
    combine, reference = combination
    entries = well_conditioned()
    size = len(reference(entries, entries))
    weights, rhs = np.linspace(1, 2, size), np.linspace(-1, 1, size)

    def loss(array):
        x = stx.dense(array)
        query = stx.lstsq(combine(x, x.T), autodiff_backend.array(rhs), rtol=1e-8)
        return (autodiff_backend.array(weights) * stx.compute(query)).sum()

    def dense_loss(entries):
        return weights @ np.linalg.solve(reference(entries, entries.T), rhs)

    np.testing.assert_allclose(
        differentiate(autodiff_backend, loss, entries),
        central_difference(dense_loss, entries),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("nested", [False, True])
def test_simple_singular_value_gradient_accumulates_over_shared_occurrences(
    autodiff_backend, nested
):
    # σᵢσⱼ occurs twice for i ≠ j. The largest and smallest products are simple.
    entries = well_conditioned()

    def loss(array):
        x = stx.dense(array)
        a = stx.kron(x, x.T)
        values = stx.compute(stx.svdvals(stx.block_diag(x, a) if nested else a))
        return values[0] ** 2 + (0 if nested else values[-1])

    def dense_loss(entries):
        dense = np.kron(entries, entries.T)
        if nested:
            dense = sla.block_diag(entries, dense)
        values = np.linalg.svd(dense, compute_uv=False)
        return values[0] ** 2 + (0 if nested else values[-1])

    np.testing.assert_allclose(
        differentiate(autodiff_backend, loss, entries),
        central_difference(dense_loss, entries),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("shared", [False, True])
def test_coinciding_singular_values_have_no_individual_derivatives(autodiff_backend, shared):
    # Each singular value of X ⊕ Xᵀ is repeated, with shared or with copied storage.
    def loss(array):
        other = stx.dense(array).T if shared else stx.dense(array.T * 1.0)
        return stx.compute(stx.svdvals(stx.block_diag(stx.dense(array), other)))[0]

    assert np.all(np.isnan(differentiate(autodiff_backend, loss, well_conditioned())))


def symbols(count, shape=(2, 2), dtype=np.float64):
    return tuple(Value(shape, np.dtype(dtype)) for _ in range(count))


def test_distinct_formal_values_may_share_one_actual_value():
    (a, b), (x,) = symbols(2), symbols(1)
    template = stx.kron(stx.dense(a), stx.dense(b).T)
    actual = stx.kron(stx.dense(x), stx.dense(x).T)
    assert layout.bind_tree_occurrences(template, actual) == {a: x, b: x}


def test_a_repeated_formal_value_needs_one_actual_value():
    (a,), (x, y) = symbols(1), symbols(2)
    template = stx.kron(stx.dense(a), stx.dense(a).T)
    assert layout.bind_tree_occurrences(template, stx.kron(stx.dense(x), stx.dense(x).T)) == {a: x}
    with pytest.raises(ValueError, match="two bindings"):
        layout.bind_tree_occurrences(template, stx.kron(stx.dense(x), stx.dense(y).T))


@pytest.mark.parametrize(
    "actual",
    [
        lambda x, y: stx.block_diag(stx.dense(x), stx.dense(y)),
        lambda x, y: stx.kron(stx.dense(x), stx.dense(y).T),
        lambda x, y: stx.kron(stx.dense(x), stx.dense(y), stx.dense(y)),
        lambda x, y: stx.kron(stx.dense(x), stx.dense(y, stx.positive_definite)),
        lambda x, y: stx.kron(stx.dense(x), stx.dense(*symbols(1, (2, 3)))),
        lambda x, y: stx.kron(stx.dense(x), stx.dense(*symbols(1, dtype=np.float32))),
        lambda x, y: stx.kron(stx.dense(x), stx.identity(2)),
    ],
    ids=["node", "orientation", "arity", "property", "shape", "dtype", "missing"],
)
def test_a_form_of_another_structure_is_rejected(actual):
    template = stx.kron(*map(stx.dense, symbols(2)))
    with pytest.raises(ValueError, match="differs from the structure"):
        layout.bind_tree_occurrences(template, actual(*symbols(2)))


@pytest.mark.parametrize("aliased_first", [False, True])
def test_shared_template_binds_either_producer_order(aliased_first):
    from types import SimpleNamespace

    from structax.planner.search import _shared_template

    a, b = symbols(2)
    separate = stx.kron(stx.dense(a), stx.dense(b).T)
    shared = stx.kron(stx.dense(a), stx.dense(a).T)
    results = (shared, separate) if aliased_first else (separate, shared)
    candidates = [SimpleNamespace(result=result) for result in results]
    template = _shared_template(candidates, "numpy")
    assert tuple(layout.bind_tree_occurrences(template, shared).values()) == (a, a)
    assert tuple(layout.bind_tree_occurrences(template, separate).values()) == (a, b)
    with pytest.raises(ValueError, match="two bindings"):
        layout.bind_tree_occurrences(shared, separate)


def test_factor_shared_transposed_operand_reuses_one_input():
    x = well_conditioned()
    matrix = stx.kron(stx.dense(x), stx.dense(x).T)
    rhs = np.arange(1.0, matrix.shape[0] + 1)
    saved = stx.factor(matrix, for_queries=stx.solve)
    assert len(layout.separate_storage(saved.operator)[1]) == 1
    expected = np.linalg.solve(np.kron(x, x.T), rhs)
    np.testing.assert_allclose(stx.compute(stx.solve(saved, rhs)), expected, rtol=1e-12)


@pytest.mark.parametrize(
    ("shape", "dtype", "transpose"),
    [((3, 2), np.float64, True), ((2, 2), np.float32, True), ((2, 2), np.float64, False)],
    ids=["shape", "dtype", "orientation"],
)
def test_occurrence_binding_validates_each_aliased_slot(shape, dtype, transpose):
    a, b = symbols(2)
    (x,) = symbols(1, shape, dtype)
    template = stx.kron(stx.dense(a), stx.dense(b).T)
    actual = stx.kron(stx.dense(x), stx.dense(x).T if transpose else stx.dense(x))
    with pytest.raises(ValueError, match="differs from the structure"):
        layout.bind_tree_occurrences(template, actual)


def test_typed_scalar_metadata_is_checked_without_consuming_an_array_slot():
    class Scalar(float):
        pass

    a, b, x = symbols(3)
    template = (a, Scalar(2), b)
    assert layout.bind_tree_occurrences(template, (x, Scalar(2), x)) == {a: x, b: x}
    with pytest.raises(ValueError, match="differs from the structure"):
        layout.bind_tree_occurrences(template, (x, Scalar(3), x))
