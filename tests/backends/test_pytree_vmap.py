"""Transformed PyTrees keep logical array slots, and actions live with their operators."""

import gc
import weakref
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.distributions import Gaussian, StudentT
from structax.fields import map_leaves
from structax.interop import jax as sxj
from structax.state_space import LinearGaussianStateSpace


@pytest.mark.parametrize("axes", [(0, None, 0, None), (None, 0, None, 0), (None, None, 0, None)])
def test_jax_factored_vmap_with_partially_mapped_saved_forms(axes):
    eye = jnp.eye(2)
    operator = stx.factor(stx.dense(eye, stx.positive_definite))
    other = stx.dense(2 * eye)
    operator = replace(
        operator,
        cached_factorizations=((operator.operator, operator.factorization), (other, other)),
    )
    leaves, tree = jax.tree.flatten(operator)
    original, factor, status, saved_matrix = leaves
    second = (original, factor, status, 3 * saved_matrix)
    batch = [
        jnp.stack((x, y)) if axis == 0 else x
        for x, y, axis in zip(leaves, second, axes, strict=True)
    ]
    vectors = jnp.array([[1.0, 1.0], [2.0, 3.0]])

    def apply(op, vector):
        assert op.operator.matrix is op.cached_factorizations[0][0].matrix
        assert op.cached_factorizations[1][0].matrix is op.cached_factorizations[1][1].matrix
        return stx.compute(op @ vector), jax.tree.leaves(op)

    values, saved = jax.vmap(apply, in_axes=(tree.unflatten(axes), 0))(
        tree.unflatten(batch), vectors
    )
    np.testing.assert_allclose(values, vectors)
    for value, x, axis in zip(saved, batch, axes, strict=True):
        np.testing.assert_allclose(value, x if axis == 0 else jnp.stack((x, x)))


def test_jax_factored_vmap_with_unmapped_operator():
    operator = stx.factor(stx.dense(jnp.eye(2), stx.positive_definite))
    vectors = jnp.arange(6.0).reshape((3, 2))
    values = jax.vmap(lambda a, v: stx.compute(a @ v), in_axes=(None, 0))(operator, vectors)
    np.testing.assert_allclose(values, vectors)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_factored_leaf_replacements_and_edits_preserve_their_own_sharing(backend):
    if backend == "jax":
        matrix, status = jnp.eye(2), jnp.int32(0)
        flatten = jax.tree.flatten
    else:
        torch = pytest.importorskip("torch")
        matrix, status = torch.eye(2), torch.tensor(0)
        flatten = torch.utils._pytree.tree_flatten
    with stx.use_backend(backend):
        dense = stx.dense(matrix)
        operator = stx.operators.Factored(
            dense, dense, status, cached_factorizations=((dense, dense),)
        )
        leaves, tree = flatten(operator)
        assert len(leaves) == 2
        marker = {"axes": (0, None)}
        for replacements in ((0, None), (None, 0), (0, 0), (None, None), (marker, marker)):
            replaced = tree.unflatten(replacements)
            slots = tree.flatten_up_to(replaced)
            assert all(slot is expected for slot, expected in zip(slots, replacements, strict=True))
            assert replaced.factorization.matrix is replaced.cached_factorizations[0][1].matrix

        rebuilt = tree.unflatten(leaves)
        edited = map_leaves(rebuilt, lambda path, x: 2 * x if path == ".operator.matrix" else x)
        values, definition = flatten(edited)
        assert len(values) == 3
        result = definition.unflatten(values)
        np.testing.assert_array_equal(result.operator.matrix, 2 * matrix)
        assert result.factorization.matrix is result.cached_factorizations[0][1].matrix


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["dense", "factored", "gaussian", "student_t", "ssm"])
def test_torch_vmap_outputs_match_eager_model_roundtrips(kind):
    torch = pytest.importorskip("torch")
    pt = torch.utils._pytree
    eye = torch.eye(2)

    def build(t):
        matrix = t * eye
        dense = stx.dense(matrix, stx.positive_definite)
        if kind == "dense":
            return dense
        if kind == "factored":
            return stx.factor(dense)
        if kind == "gaussian":
            return Gaussian.from_covariance(dense)
        if kind == "student_t":
            return StudentT.from_scale(5 * t, dense)
        return LinearGaussianStateSpace(matrix, eye, eye, eye, initial_covariance=eye)

    batch = torch.tensor([1.0, 2.0])
    with stx.use_backend("torch"):
        models = [build(t) for t in batch]
        expected, spec = pt.tree_flatten(models[0])
        rebuilt = spec.unflatten(expected)
        leaves, rebuilt_spec = pt.tree_flatten(rebuilt)
        assert rebuilt_spec == spec
        assert all(x is y for x, y in zip(leaves, expected, strict=True))

        result = torch.vmap(build)(batch)
        values, result_spec = pt.tree_flatten(result)
        assert result_spec == spec and type(result) is type(models[0])
        for value, x, y in zip(values, expected, spec.flatten_up_to(models[1]), strict=True):
            torch.testing.assert_close(value, torch.stack((x, y)))


def _squared_norm(x):
    return jnp.sum(x**2)


def _flax_squared_norm(model):
    return _squared_norm(model.kernel[...])


def _double(x):
    return 2 * x


@pytest.mark.parametrize("kind", ["jax", "flax", "equinox", "linear"])
def test_interop_reuses_live_actions_and_releases_trace_local_closures(kind):
    point = jnp.ones(2)
    function = _squared_norm
    if kind == "flax":
        nnx = pytest.importorskip("flax.nnx")
        from structax.interop import flax

        build = flax.module_coordinates(nnx.Linear(2, 1, rngs=nnx.Rngs(1))).hessian
        function = _flax_squared_norm
    elif kind == "equinox":
        pytest.importorskip("equinox")
        from structax.interop import equinox

        build = equinox.module_coordinates(point).hessian
    elif kind == "linear":

        def build(fn):
            return sxj.linear(fn, point)

        function = _double
    else:
        build = sxj.pytree_coordinates(point).hessian

    first, second = build(function), build(function)
    if kind == "linear":
        assert first.function is second.function
    else:
        assert first.function.function is second.function.function

    refs = []

    @jax.jit
    def trace(scale):
        def local(x):
            return scale * function(x)

        refs.extend((weakref.ref(scale), weakref.ref(local)))
        build(local)
        return scale

    trace(jnp.float32(1)).block_until_ready()
    jax.clear_caches()
    gc.collect()
    assert refs and all(reference() is None for reference in refs)


@pytest.mark.torch
@pytest.mark.parametrize("source", ["jax", "torch"])
def test_shared_slots_survive_cross_registry_placeholder_roundtrips(source):
    torch = pytest.importorskip("torch")
    from structax.backends import by_name

    by_name("torch")
    first, second = jax.tree.flatten, torch.utils._pytree.tree_flatten
    if source == "torch":
        first, second = second, first

    dense = stx.dense(np.eye(2))
    factor = stx.operators.Factored(
        dense, dense, np.asarray(0), cached_factorizations=((dense, dense),)
    )
    original, start = first(factor)
    _, destination = second(factor)
    marker = {"axes": (0, None)}
    for slots in ((0, None), (None, 0), (0, 0), (None, None), (marker, marker)):
        substituted = start.unflatten(slots)
        passed = destination.flatten_up_to(substituted)
        assert len(passed) == 2
        assert all(x is y for x, y in zip(passed, slots, strict=True))
        restored = destination.unflatten(passed)
        back = start.flatten_up_to(restored)
        assert all(x is y for x, y in zip(back, slots, strict=True))
        assert restored.operator.matrix is restored.factorization.matrix
        assert restored.factorization.matrix is restored.cached_factorizations[0][1].matrix
        assert restored.status is slots[1]

    # Returning to arrays must give the original structure in both registries.
    roundtrip = destination.unflatten(destination.flatten_up_to(start.unflatten(original)))
    assert first(roundtrip)[1] == start
    assert second(roundtrip)[1] == destination
    assert first(roundtrip)[1] != first(replace(factor, factorization=stx.dense(np.eye(2))))[1]


@pytest.mark.torch
def test_registry_order_preserves_mapping_keys_and_independent_slots():
    torch = pytest.importorskip("torch")
    from structax.backends import by_name

    by_name("torch")
    x, y = np.arange(3.0), np.arange(3.0) + 2
    fields = {"z": x, "a": y, "y": x}
    operator = stx.operators.Linear((fields,), lambda v, d: d["z"] * v, (3, 3), x.dtype)
    saved = stx.operators.Factored(operator, operator, np.asarray(0))
    for flatten in (
        torch.utils._pytree.tree_flatten,
        jax.tree.flatten,
        torch.utils._pytree.tree_flatten,
    ):
        leaves, spec = flatten(saved)
        assert len(leaves) == 3
        saved = spec.unflatten(leaves)
        restored = saved.operator.inputs[0]
        assert restored["z"] is restored["y"] is x
        assert restored["a"] is y
        assert saved.factorization.inputs[0]["z"] is x


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_static_fields_stay_out_of_children_and_literal_keys_are_exact(backend):
    from structax.backends import by_name

    if backend == "torch":
        torch = pytest.importorskip("torch")
        by_name(backend)
        flatten = torch.utils._pytree.tree_flatten
    else:
        flatten = jax.tree.flatten
    data = np.ones(2)
    operator = stx.diag(data)
    children, _ = flatten(operator, is_leaf=lambda x: not isinstance(x, stx.Operator))
    assert len(children) == 1
    assert children[0] is data

    def definition(weight):
        return flatten(stx.operators.Sum((weight,), (operator,)))[1]

    assert definition(float("nan")) == definition(float("nan"))
    assert definition(0.0) != definition(-0.0)
    assert definition(1) != definition(1.0)
    assert definition(1.0) != definition(1.0 + 0j)


def test_shared_array_paths_start_at_the_first_dynamic_slot():
    dense = stx.dense(jnp.eye(2))
    saved = stx.operators.Factored(dense, dense, jnp.int32(0))
    pairs, _ = jax.tree_util.tree_flatten_with_path(saved)
    assert [path for path, _ in pairs] == [(jax.tree_util.FlattenedIndexKey(i),) for i in range(2)]
    assert pairs[0][1] is dense.matrix
    assert pairs[1][1] is saved.status


@pytest.mark.torch
def test_registry_translation_rejects_a_missing_foreign_node():
    torch = pytest.importorskip("torch")
    from structax.backends import by_name

    by_name("torch")

    @jax.tree_util.register_pytree_node_class
    class Foreign:
        def __init__(self, value):
            self.value = value

        def tree_flatten(self):
            return (self.value,), None

        @classmethod
        def tree_unflatten(cls, metadata, children):
            return cls(*children)

    data = np.arange(3.0)
    operator = stx.operators.Linear(
        (Foreign(data),), lambda v, field: v * field.value, (3, 3), data.dtype
    )
    saved = stx.operators.Factored(operator, operator, np.asarray(0))
    leaves, tree = jax.tree.flatten(saved)
    rebuilt = tree.unflatten(leaves)
    assert rebuilt.operator.inputs[0].value is data
    with pytest.raises(ValueError, match="PyTree registries disagree"):
        torch.utils._pytree.tree_flatten(rebuilt)
