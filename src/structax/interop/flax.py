"""Flat parameter coordinates and linear maps for Flax NNX modules."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import jax
from flax import nnx
from jax.flatten_util import ravel_pytree

from ..operators import Operator, hessian, jacobian
from . import jax as _jax


def _require_module(model, fallback):
    if not isinstance(model, nnx.Module):
        target = (
            "plain PyTrees or Linen parameters" if fallback == "space" else "plain PyTree callables"
        )
        raise TypeError(
            f"Expected a Flax NNX Module; use structax.interop.jax.{fallback} for {target}"
        )


def _differential_action(f, graphdef, unravel, restore):
    def evaluate(vector, *arrays):
        frozen, args = restore(arrays)
        return f(nnx.merge(graphdef, unravel(vector), frozen), *args)

    return evaluate


_cached_differential = lru_cache(maxsize=128)(_differential_action)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Space:
    """Selected NNX state in flat coordinates, with the remaining state frozen."""

    vector: jax.Array
    _graphdef: Any = field(init=False, repr=False)
    _unravel: Callable = field(init=False, repr=False)
    _frozen: nnx.State = field(init=False, repr=False)
    _filter: Any = field(init=False, repr=False)

    @classmethod
    def _create(cls, vector, graphdef, unravel, frozen, filter):
        result = object.__new__(cls)
        object.__setattr__(result, "vector", vector)
        object.__setattr__(result, "_graphdef", graphdef)
        object.__setattr__(result, "_unravel", unravel)
        object.__setattr__(result, "_frozen", frozen)
        object.__setattr__(result, "_filter", filter)
        return result

    @property
    def size(self) -> int:
        """The number of scalar coordinates."""
        return self.vector.size

    def ravel(self, target: nnx.Module | nnx.State) -> jax.Array:
        """Flatten a matching module or selected state, checking shapes and dtypes."""
        if isinstance(target, nnx.Module):
            graphdef, target, _ = nnx.split(target, self._filter, ...)
            if graphdef != self._graphdef:
                raise ValueError("Expected a matching NNX module structure")
        elif not isinstance(target, nnx.State):
            raise TypeError("Expected a Flax NNX Module or selected State")
        leaves = jax.tree.leaves(target)
        if any(not _jax._inexact(value) for value in leaves):
            raise TypeError("Expected inexact array parameters")
        expected = self.state(self.vector)
        if jax.tree.structure(target) != jax.tree.structure(expected):
            raise ValueError("Expected state matching the parameter structure, shapes and dtypes")
        if any(
            value.shape != reference.shape or value.dtype != reference.dtype
            for value, reference in zip(leaves, jax.tree.leaves(expected), strict=True)
        ):
            raise ValueError("Expected state matching the parameter structure, shapes and dtypes")
        return ravel_pytree(target)[0]

    def state(self, vector: jax.Array) -> nnx.State:
        """Rebuild selected state for nnx.update(model, state)."""
        if vector.shape != self.vector.shape:
            raise ValueError(f"Expected a parameter vector of shape {self.vector.shape}")
        return self._unravel(vector.astype(self.vector.dtype))

    def unravel(self, vector: jax.Array) -> nnx.Module:
        """Rebuild a complete module with these coordinates and its frozen state."""
        # Copy variable containers so mutating the rebuilt module cannot change self._frozen.
        frozen = jax.tree.map(lambda value: value, self._frozen)
        return nnx.merge(self._graphdef, self.state(vector), frozen)

    def _differential(self, derivative, f, args):
        restore, arrays = _jax._split((self._frozen, args))
        key = f, self._graphdef, self._unravel, restore
        try:
            hash(key)
        except TypeError:
            evaluate = _differential_action(*key)
        else:
            evaluate = _cached_differential(*key)
        return derivative(evaluate, self.vector, *arrays)

    def jacobian(self, f: Callable, *args: Any) -> Operator:
        """The Jacobian of the vector-valued function f(model, *args)."""
        return self._differential(jacobian, f, args)

    def hessian(self, f: Callable, *args: Any) -> Operator:
        """The Hessian of the scalar-valued function f(model, *args)."""
        return self._differential(hessian, f, args)

    def tree_flatten(self):
        restore, arrays = _jax._split(self._frozen)
        return (self.vector, arrays), (self._graphdef, self._unravel, restore, self._filter)

    @classmethod
    def tree_unflatten(cls, metadata, children):
        graphdef, unravel, restore, filter_spec = metadata
        vector, arrays = children
        return cls._create(vector, graphdef, unravel, restore(arrays), filter_spec)


def space(model: nnx.Module, filter_spec: Any = nnx.Param) -> Space:
    """Select inexact parameters with an NNX filter; an empty selection is allowed."""
    _require_module(model, "space")
    graphdef, selected, frozen = nnx.split(model, filter_spec, ...)
    if any(not _jax._inexact(value) for value in jax.tree.leaves(selected)):
        raise TypeError("Select only inexact array parameters with filter_spec")
    vector, unravel = ravel_pytree(selected)
    # Copy variable containers so later model updates do not change this space.
    frozen = jax.tree.map(lambda value: value, frozen)
    return Space._create(vector, graphdef, unravel, frozen, filter_spec)


@dataclass(frozen=True)
class _LinearAction:
    graphdef: Any

    def __call__(self, tree, state, *args):
        return nnx.merge(self.graphdef, state)(tree, *args)


def linear(module: nnx.Module, in_example: Any, *args: Any) -> Operator:
    """Wrap a linear NNX module with its exact adjoint in flat coordinates.

    Input and output leaves must be nonempty inexact arrays, wholly real or complex.
    The caller supplies a linear action; for nnx.Linear, set use_bias=False.
    Module state and array arguments remain dynamic inputs of the operator.
    """
    _require_module(module, "linear")
    graphdef, state = nnx.split(module)
    return _jax.linear(_LinearAction(graphdef), in_example, state, *args)


__all__ = ["Space", "linear", "space"]
