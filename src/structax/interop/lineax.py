"""Conversion between Structax operators and Lineax operators, in both directions.

Lineax (https://github.com/patrick-kidger/lineax) describes linear operators and solves
systems with them in JAX. A Lineax operator becomes a Structax operator that keeps its
structure where Structax has the same kind, and a Structax operator becomes a Lineax
operator applied by its plan. Tested with Lineax 0.1.1.

Tags and promises are read as written and mapped only to what they exactly imply:

    Lineax                          Structax
    symmetric_tag               ->  symmetric, and hermitian for real entries
    positive_semidefinite_tag   ->  positive_semidefinite, never positive_definite
    symmetric_tag               <-  symmetric, or hermitian with real entries
    positive_semidefinite_tag   <-  positive_semidefinite or positive_definite

A complex Hermitian operator alone gets no tag, since Lineax has none for it.
"""

from collections.abc import Callable
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jax.flatten_util import ravel_pytree

from ..api import compute
from ..api import results as execute_results
from ..api.defaults import default_rules
from ..backends import by_name
from ..kernels import resolve_dtype
from ..limits import Limits, strict_bool
from ..operators import Operator, banded, dense, diag, identity, linear
from ..planner.structure import InputLayout, bind_inputs, separate_inputs, strong_arrays
from ..properties import assume, hermitian, positive_semidefinite, symmetric
from ..queries import dense_entries, working_precision
from ..rules import Rules, infer


def _real_entries(operator):
    dtype = operator.dtype
    return dtype != "complex" and getattr(dtype, "kind", None) != "c"


def _lineax_tags(operator):
    properties = infer(operator, default_rules)
    tags = set()
    if symmetric in properties or (hermitian in properties and _real_entries(operator)):
        tags.add(lx.symmetric_tag)
    if positive_semidefinite in properties:
        tags.add(lx.positive_semidefinite_tag)
    return frozenset(tags)


@dataclass(frozen=True)
class _LineaxAction:
    tree: jax.tree_util.PyTreeDef
    static_leaves: tuple
    unravel: Callable
    input_dtype: jnp.dtype
    entry_dtype: jnp.dtype
    adjoint: bool

    def __call__(self, vector, *arrays):
        leaves = list(arrays)
        for position, value in self.static_leaves:
            leaves.insert(position, value)
        operator = self.tree.unflatten(leaves)
        if self.adjoint:
            try:
                action = operator.transpose().mv
            except NotImplementedError:
                transpose = jax.linear_transpose(operator.mv, operator.in_structure())

                def action(x):
                    return transpose(x)[0]

            vector = vector.conj()
        else:
            action = operator.mv

        def apply(seed):
            value = action(self.unravel(seed.astype(self.input_dtype)))
            return ravel_pytree(value)[0]

        if self.input_dtype.kind != "c" and vector.dtype.kind == "c":
            result = apply(vector.real) + 1j * apply(vector.imag)
        else:
            result = apply(vector)
        if self.adjoint:
            result = result.conj()
        return result.astype(jnp.result_type(self.entry_dtype, vector.dtype))


def _by_action(operator, input_structure, output_structure):
    leaves, tree = jax.tree.flatten(operator)
    arrays = tuple(x for x in leaves if eqx.is_array(x))
    static_leaves = tuple((i, x) for i, x in enumerate(leaves) if not eqx.is_array(x))
    domain, unravel_in = eqx.filter_eval_shape(ravel_pytree, input_structure)
    codomain, unravel_out = eqx.filter_eval_shape(ravel_pytree, output_structure)
    dtype = jnp.result_type(domain.dtype, codomain.dtype)
    return linear(
        _LineaxAction(tree, static_leaves, unravel_in, domain.dtype, dtype, False),
        (codomain.size, domain.size),
        dtype,
        adjoint=_LineaxAction(tree, static_leaves, unravel_out, codomain.dtype, dtype, True),
        inputs=arrays,
    )


def from_lineax(operator: lx.AbstractLinearOperator) -> Operator:
    """The Structax operator for a Lineax one. Matrices, homogeneous diagonals and
    tridiagonals, identities between equal spaces, and sums, products, scalings and
    negations keep their structure. Other operators, including mixed-dtype diagonals
    and tridiagonals, are imported by their action and transpose.
    Inputs and outputs must all be real or all be complex. For maps between real and
    complex spaces, use real coordinates with real and imaginary parts as separate leaves."""
    if not isinstance(operator, lx.AbstractLinearOperator):
        raise TypeError("from_lineax expects a Lineax operator")
    spaces = (operator.in_structure(), operator.out_structure())
    dtypes = {leaf.dtype for leaf in jax.tree.leaves(spaces)}
    if len({dtype.kind == "c" for dtype in dtypes}) > 1:
        names = ", ".join(sorted(dtype.name for dtype in dtypes))
        raise TypeError(
            f"Lineax input and output leaves must all be real or all be complex, got {names}. "
            "Express the map wholly in real coordinates, with real and imaginary parts "
            "as separate real leaves."
        )
    if isinstance(operator, _PlannedOperator):
        return operator.operator()
    if isinstance(operator, lx.TaggedLinearOperator):
        result = from_lineax(operator.operator)
    elif isinstance(operator, lx.MatrixLinearOperator):
        result = dense(operator.matrix)
    elif isinstance(operator, lx.DiagonalLinearOperator):
        result = diag(lx.diagonal(operator)) if len(dtypes) == 1 else _by_action(operator, *spaces)
    elif isinstance(operator, lx.IdentityLinearOperator):
        size = operator.in_size()
        if size == operator.out_size() and len(dtypes) == 1:
            (dtype,) = dtypes
            result = identity(size, dtype=dtype)
        else:
            result = _by_action(operator, *spaces)
    elif isinstance(operator, lx.TridiagonalLinearOperator):
        bands = [operator.diagonal]
        offsets = [0]
        if operator.diagonal.size > 1:
            bands.extend((operator.lower_diagonal, operator.upper_diagonal))
            offsets.extend((-1, 1))
        if all(band.dtype == operator.diagonal.dtype for band in bands):
            result = banded(bands, offsets)
        else:
            result = _by_action(operator, *spaces)
    elif isinstance(operator, lx.AddLinearOperator):
        result = from_lineax(operator.operator1) + from_lineax(operator.operator2)
    elif isinstance(operator, lx.ComposedLinearOperator):
        result = from_lineax(operator.operator1) @ from_lineax(operator.operator2)
    elif isinstance(operator, lx.MulLinearOperator):
        result = from_lineax(operator.operator) * operator.scalar
    elif isinstance(operator, lx.DivLinearOperator):
        result = from_lineax(operator.operator) / operator.scalar
    elif isinstance(operator, lx.NegLinearOperator):
        result = -from_lineax(operator.operator)
    else:
        result = _by_action(operator, *spaces)
    tags = getattr(operator, "tags", ())
    properties = []
    if lx.symmetric_tag in tags:
        properties.append(symmetric)
        if _real_entries(result):
            properties.append(hermitian)
    if lx.positive_semidefinite_tag in tags:
        properties.append(positive_semidefinite)
    return assume(result, *properties) if properties else result


class _Action(eqx.Module):
    structure: InputLayout = eqx.field(static=True)
    arrays: tuple
    limits: Limits = eqx.field(static=True)
    rules: Rules | None = eqx.field(static=True)
    verify_residuals: bool = eqx.field(static=True)

    def __call__(self, vector):
        operator = bind_inputs(self.structure, self.arrays)
        return compute(
            operator @ vector,
            limits=self.limits,
            rules=self.rules,
            verify_residuals=self.verify_residuals,
        )


class _PlannedOperator(lx.FunctionLinearOperator):
    def operator(self):
        return bind_inputs(self.fn.structure, self.fn.arrays)

    def out_structure(self):
        return jax.ShapeDtypeStruct((self.operator().shape[0],), self.in_structure().dtype)

    def transpose(self):
        return to_lineax(
            self.operator().T,
            limits=self.fn.limits,
            rules=self.fn.rules,
            verify_residuals=self.fn.verify_residuals,
        )

    def as_matrix(self):
        operator = self.operator()
        limits = self.fn.limits._with_formation_budget(
            self.fn.arrays, dimension=max(operator.shape, key=int)
        )
        result = execute_results(
            dense_entries(operator),
            limits=limits,
            rules=self.fn.rules,
            verify_residuals=self.fn.verify_residuals,
        )
        return jnp.where(result.ok, result.value.astype(self.in_structure().dtype), jnp.nan)


@lx.materialise.register(_PlannedOperator)
def _materialise(operator):
    return lx.MatrixLinearOperator(operator.as_matrix(), operator.tags)


@lx.conj.register(_PlannedOperator)
def _conj(operator):
    return to_lineax(
        operator.operator().H.T,
        limits=operator.fn.limits,
        rules=operator.fn.rules,
        verify_residuals=operator.fn.verify_residuals,
    )


def to_lineax(
    operator: Operator,
    *,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
) -> lx.AbstractLinearOperator:
    """A Lineax operator whose action is the Structax plan for `operator @ x`, and whose
    transpose is the plan for `operator.T @ x`, tagged from the promises on `operator`.
    Its arrays are leaves, so it works under `jax.jit` and `jax.grad`, and one plan
    serves new values. A Lineax solver that asks for the matrix gets it formed through its
    shorter side, within `limits`, or a `PlanningError`; a stored matrix is returned as
    it is."""
    if not isinstance(operator, Operator):
        raise TypeError("to_lineax expects a Structax operator")
    structure, arrays = separate_inputs(operator)
    if structure.backend != "jax":
        raise TypeError("Lineax requires an operator with JAX or NumPy arrays")
    arrays = tuple(jnp.asarray(a) for a in strong_arrays(arrays, by_name("jax"), structure))
    action = _Action(
        structure,
        arrays,
        Limits() if limits is None else limits,
        rules,
        strict_bool(verify_residuals),
    )
    current = bind_inputs(structure, arrays)
    dtype = resolve_dtype(working_precision(current), (), jnp.asarray(0.0).dtype)
    input_structure = jax.ShapeDtypeStruct((current.shape[1],), dtype)
    return _PlannedOperator(action, input_structure, _lineax_tags(current), closure_convert=False)


__all__ = ["from_lineax", "to_lineax"]
