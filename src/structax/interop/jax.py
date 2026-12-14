"""Flat parameter coordinates and linear maps for ordinary JAX PyTrees."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from typing import Any
from weakref import WeakValueDictionary, ref

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from ..operators import Operator, hessian, jacobian
from ..operators import linear as _linear


def _array(value):
    return isinstance(value, (jax.Array, jax.core.Tracer, np.ndarray, np.generic))


def _inexact(value):
    return _array(value) and jnp.issubdtype(value.dtype, jnp.inexact)


@dataclass(frozen=True)
class _Inputs:
    tree: jax.tree_util.PyTreeDef
    static: tuple[tuple[int, Any], ...]

    def __hash__(self):
        return hash(self.tree)

    def __call__(self, arrays):
        leaves = list(arrays)
        for index, value in self.static:
            leaves.insert(index, value)
        return self.tree.unflatten(leaves)


def _split(tree):
    leaves, definition = jax.tree.flatten(tree)
    arrays, static = [], []
    for index, value in enumerate(leaves):
        if _array(value):
            arrays.append(jnp.asarray(value))
        else:
            static.append((index, value))
    return _Inputs(definition, tuple(static)), tuple(arrays)


@dataclass(frozen=True)
class _Coordinates:
    tree: jax.tree_util.PyTreeDef
    selected: tuple[int, ...]
    unravel: Callable

    def restore(self, vector, frozen):
        leaves = list(frozen)
        for index, value in zip(self.selected, self.unravel(vector), strict=True):
            leaves[index] = value
        return self.tree.unflatten(leaves)


def _cache_action(factory):
    """Reuse actions held by operators or plans without keeping their closures alive."""
    actions = WeakValueDictionary()

    @wraps(factory)
    def get(function, *metadata):
        try:
            function_key = ref(function)
        except TypeError:
            function_key = function  # Some built-in callables cannot be weakly referenced.
        key = (function_key, *metadata)
        try:
            action = actions.get(key)
        except TypeError:  # Unhashable callable or static metadata.
            return factory(function, *metadata)
        if action is None:
            action = actions.setdefault(key, factory(function, *metadata))
        return action

    return get


@_cache_action
def _differential_action(f, coordinates, restore):
    def evaluate(vector, *arrays):
        frozen, args = restore(arrays)
        return f(coordinates.restore(vector, frozen), *args)

    return evaluate


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PyTreeCoordinates:
    """Selected inexact leaves in flat coordinates, with other leaves frozen.

    `unravel` restores frozen leaves, so its result can be passed straight to the
    original function. Unlike Equinox's update trees, it does not replace them by None.
    Dataclasses must be registered with JAX, as for any other JAX transformation.
    """

    vector: jax.Array
    _coordinates: _Coordinates = field(init=False, repr=False)
    _frozen: tuple[Any, ...] = field(init=False, repr=False)

    @classmethod
    def _create(cls, vector, coordinates, frozen):
        result = object.__new__(cls)
        object.__setattr__(result, "vector", vector)
        object.__setattr__(result, "_coordinates", coordinates)
        object.__setattr__(result, "_frozen", frozen)
        return result

    @property
    def size(self) -> int:
        """The number of scalar coordinates."""
        return self.vector.size

    def ravel(self, tree: Any) -> jax.Array:
        """Flatten selected leaves, checking tree structure, shapes and dtypes."""
        leaves, definition = jax.tree.flatten(tree)
        if definition != self._coordinates.tree:
            raise ValueError("Expected a matching PyTree structure")
        selected = tuple(leaves[i] for i in self._coordinates.selected)
        if any(not _inexact(value) for value in selected):
            raise TypeError("Expected inexact array parameters")
        vector, unravel = ravel_pytree(selected)
        if unravel != self._coordinates.unravel or vector.dtype != self.vector.dtype:
            raise ValueError("Expected leaves matching the parameter shapes and dtypes")
        return vector

    def unravel(self, vector: jax.Array) -> Any:
        """Rebuild the original tree with these coordinates and its frozen leaves."""
        if vector.shape != self.vector.shape:
            raise ValueError(f"Expected a parameter vector of shape {self.vector.shape}")
        return self._coordinates.restore(vector.astype(self.vector.dtype), self._frozen)

    def _differential(self, derivative, f, args):
        restore, arrays = _split((self._frozen, args))
        evaluate = _differential_action(f, self._coordinates, restore)
        return derivative(evaluate, self.vector, *arrays)

    def jacobian(self, f: Callable, *args: Any) -> Operator:
        """The Jacobian of the vector-valued function f(tree, *args)."""
        return self._differential(jacobian, f, args)

    def hessian(self, f: Callable, *args: Any) -> Operator:
        """The Hessian of the scalar-valued function f(tree, *args)."""
        return self._differential(hessian, f, args)

    def tree_flatten(self):
        restore, arrays = _split(self._frozen)
        return (self.vector, arrays), (self._coordinates, restore)

    @classmethod
    def tree_unflatten(cls, metadata, children):
        coordinates, restore = metadata
        vector, arrays = children
        return cls._create(vector, coordinates, restore(arrays))


def pytree_coordinates(tree: Any, filter_spec: Any = None) -> PyTreeCoordinates:
    """Select inexact JAX/NumPy array leaves with a predicate or Boolean PyTree mask.

    The default selects every inexact array. All other leaves remain frozen.
    A mask must have exactly the input tree's structure and select only inexact arrays.

    Examples:
        The coordinates follow JAX's key order, here ``b`` before ``w``:

        >>> import jax.numpy as jnp
        >>> from structax.interop.jax import pytree_coordinates
        >>> params = {"w": np.array([1.0, 2.0]), "b": np.array(3.0), "name": "fixed"}
        >>> coords = pytree_coordinates(params)
        >>> print(coords.vector, coords.unravel(2 * coords.vector)["w"])
        [3. 1. 2.] [2. 4.]
        >>> H = coords.hessian(lambda p: jnp.sum(p["w"] ** 2) + p["b"] ** 2)
        >>> limits = stx.Limits(max_dense_entries=9)
        >>> print(stx.compute(stx.solve(H, np.array([2.0, 2.0, 4.0])), limits=limits))
        [1. 1. 2.]
    """
    leaves, definition = jax.tree.flatten(tree)
    if filter_spec is None or callable(filter_spec):
        predicate = _inexact if filter_spec is None else filter_spec
        mask = tuple(predicate(value) for value in leaves)
    else:
        mask, mask_tree = jax.tree.flatten(filter_spec)
        if mask_tree != definition:
            raise ValueError("filter_spec must match the PyTree structure")
    if any(not isinstance(flag, (bool, np.bool_)) for flag in mask):
        raise TypeError("filter_spec must select leaves with Boolean values")
    selected = tuple(i for i, flag in enumerate(mask) if flag)
    parameters = tuple(leaves[i] for i in selected)
    if any(not _inexact(value) for value in parameters):
        raise TypeError("Select only inexact array parameters with filter_spec")
    vector, unravel = ravel_pytree(parameters)
    frozen = tuple(None if flag else value for flag, value in zip(mask, leaves, strict=True))
    return PyTreeCoordinates._create(vector, _Coordinates(definition, selected, unravel), frozen)


@dataclass(frozen=True)
class _LinearAction:
    function: Callable
    restore: _Inputs
    unravel: Callable
    size: int
    input_dtype: np.dtype
    dtype: np.dtype

    def __call__(self, vector, *arrays):
        args = self.restore(arrays)

        def apply(seed):
            tree = self.unravel(seed.astype(self.input_dtype))
            return ravel_pytree(self.function(tree, *args))[0]

        if self.input_dtype.kind != "c" and vector.dtype.kind == "c":
            result = apply(vector.real) + 1j * apply(vector.imag)
        else:
            result = apply(vector)
        return result.astype(jnp.result_type(self.dtype, vector.dtype))

    def adjoint(self, vector, *arrays):
        seed = jax.ShapeDtypeStruct((self.size,), jnp.result_type(self.dtype, vector.dtype))
        transpose = jax.linear_transpose(lambda x: self(x, *arrays), seed)
        return jnp.conj(transpose(jnp.conj(vector).astype(seed.dtype))[0])


_linear_action = _cache_action(_LinearAction)


def linear(fn: Callable, in_example: Any, *args: Any) -> Operator:
    """Wrap a linear PyTree action fn(x, *args) with its exact JAX transpose.

    Input and output leaves must be inexact arrays, all real or all complex.
    Pass variable arrays in `args` rather than closing over them, so plans can reuse
    the callable and derivatives reach those arrays. The adjoint conjugates the
    result of `jax.linear_transpose` for complex coordinates.
    """
    inputs = jax.tree.leaves(in_example)
    if not inputs or any(not _inexact(value) for value in inputs):
        raise TypeError("linear needs inexact array leaves in its input and output")
    domain, unravel = ravel_pytree(in_example)
    restore, arrays = _split(args)
    output = jax.eval_shape(lambda x, *a: fn(x, *restore(a)), in_example, *arrays)
    outputs = jax.tree.leaves(output)
    if not outputs or any(
        not isinstance(value, jax.ShapeDtypeStruct) or not jnp.issubdtype(value.dtype, jnp.inexact)
        for value in outputs
    ):
        raise TypeError("linear needs inexact array leaves in its input and output")
    if len({value.dtype.kind == "c" for value in (*inputs, *outputs)}) > 1:
        raise TypeError("linear needs wholly real or wholly complex coordinates")
    codomain = jax.eval_shape(lambda x: ravel_pytree(x)[0], output)
    dtype = jnp.result_type(domain.dtype, codomain.dtype)
    action = _linear_action(fn, restore, unravel, domain.size, domain.dtype, dtype)
    return _linear(
        action, (codomain.size, domain.size), dtype, inputs=arrays, adjoint=action.adjoint
    )


__all__ = ["PyTreeCoordinates", "pytree_coordinates", "linear"]
