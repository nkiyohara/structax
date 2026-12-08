"""Use Equinox models as parameter spaces and linear operators."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from ..operators import Operator, hessian, jacobian
from ..operators import linear as _linear


@dataclass(frozen=True)
class _Inputs:
    """Rebuild a PyTree with the arrays supplied at execution."""

    tree: jax.tree_util.PyTreeDef
    static: tuple[tuple[int, Any], ...]

    def __hash__(self):
        # Static leaves can be unhashable. Equality still compares their values.
        return hash(self.tree)

    def __call__(self, arrays):
        leaves = list(arrays)
        for i, leaf in self.static:
            leaves.insert(i, leaf)
        return self.tree.unflatten(leaves)


def _split(tree):
    leaves, definition = jax.tree.flatten(tree)
    arrays, static = [], []
    for i, leaf in enumerate(leaves):
        if eqx.is_array(leaf):
            arrays.append(leaf)
        else:
            static.append((i, leaf))
    return _Inputs(definition, tuple(static)), tuple(arrays)


def _differential_action(f, unravel, restore):
    def evaluate(vector, *arrays):
        frozen, args = restore(arrays)
        return f(eqx.combine(unravel(vector), frozen), *args)

    return evaluate


# The core identifies differential actions by callable identity.
_cached_differential = lru_cache(maxsize=128)(_differential_action)


class Space(eqx.Module):
    """The selected array parameters of an Equinox model in flat coordinates."""

    vector: jax.Array
    _frozen: Any = eqx.field(init=False)
    _mask: Any = eqx.field(static=True, init=False)
    _unravel: Callable = eqx.field(static=True, init=False)

    @classmethod
    def _create(cls, vector, frozen, mask, unravel):
        result = object.__new__(cls)
        object.__setattr__(result, "vector", vector)
        object.__setattr__(result, "_frozen", frozen)
        object.__setattr__(result, "_mask", mask)
        object.__setattr__(result, "_unravel", unravel)
        return result

    @property
    def size(self) -> int:
        """The number of scalar coordinates."""
        return self.vector.size

    def ravel(self, tree: Any) -> jax.Array:
        """Flatten the selected leaves of a matching model, gradient or update."""
        vector, unravel = ravel_pytree(eqx.filter(tree, self._mask))
        if unravel != self._unravel or vector.dtype != self.vector.dtype:
            raise ValueError("Expected leaves matching the parameter shapes and dtypes")
        return vector

    def unravel(self, vector: jax.Array) -> Any:
        """Rebuild an update tree, with None outside the parameter space."""
        if vector.shape != self.vector.shape:
            raise ValueError(f"Expected a parameter vector of shape {self.vector.shape}")
        return self._unravel(vector.astype(self.vector.dtype))

    def _differential(self, derivative, f, args):
        restore, arrays = _split((self._frozen, args))
        key = (f, self._unravel, restore)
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


def space(model: Any, filter_spec: Any = eqx.is_inexact_array) -> Space:
    """Select parameters with an Equinox filter and give them flat coordinates."""
    parameters, frozen = eqx.partition(model, filter_spec)
    if any(not eqx.is_inexact_array(x) for x in jax.tree.leaves(parameters)):
        raise TypeError("Select only inexact array parameters with filter_spec")
    mask = jax.tree.map(lambda _, parameter: parameter is not None, model, parameters)
    vector, unravel = ravel_pytree(parameters)
    return Space._create(vector, frozen, mask, unravel)


@dataclass(frozen=True)
class _LinearAction:
    restore: _Inputs
    unravel: Callable
    input_dtype: jnp.dtype
    dtype: jnp.dtype

    def __call__(self, vector, *arrays):
        module = self.restore(arrays)

        def apply(seed):
            return ravel_pytree(module(self.unravel(seed.astype(self.input_dtype))))[0]

        if self.input_dtype.kind != "c" and vector.dtype.kind == "c":
            result = apply(vector.real) + 1j * apply(vector.imag)
        else:
            result = apply(vector)
        return result.astype(jnp.result_type(self.dtype, vector.dtype))


def linear(module: eqx.Module, in_example: Any) -> Operator:
    """Wrap a linear module acting on an array PyTree, using flat coordinates.

    The caller supplies a linear action with inexact array leaves, all real or all
    complex across the input and output. For an Equinox Linear, set use_bias=False.
    """
    out_example = eqx.filter_eval_shape(lambda m, x: m(x), module, in_example)
    leaves = jax.tree.leaves((in_example, out_example))
    if any(not eqx.is_array(x) and not isinstance(x, jax.ShapeDtypeStruct) for x in leaves):
        raise TypeError("linear needs array leaves in its input and output")
    if any(not jnp.issubdtype(x.dtype, jnp.inexact) for x in leaves):
        raise TypeError("linear needs inexact array leaves in its input and output")
    if len({x.dtype.kind == "c" for x in leaves}) > 1:
        raise TypeError("linear needs wholly real or wholly complex coordinates")
    domain, unravel = eqx.filter_eval_shape(ravel_pytree, in_example)
    codomain, _ = eqx.filter_eval_shape(ravel_pytree, out_example)
    dtype = jnp.result_type(domain.dtype, codomain.dtype)
    restore, arrays = _split(module)
    action = _LinearAction(restore, unravel, domain.dtype, dtype)
    return _linear(action, (codomain.size, domain.size), dtype, inputs=arrays)


__all__ = ["Space", "linear", "space"]
