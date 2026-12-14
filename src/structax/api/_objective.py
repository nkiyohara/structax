"""Bind parameter positions before building queries and retain every shared array path."""

from dataclasses import replace
from inspect import BoundArguments, signature

from ..backends import backend_of
from ..fields import map_leaves
from ..ir.layout import bind_inputs
from ..planner.differentiate import FORWARD, argument_indices, builder_inputs, builder_objective
from ..planner.structure import Batch, separate_inputs


def parameter_numbers(function, argnums):
    if argnums is None:
        return None
    request = argnums if isinstance(argnums, tuple) else (argnums,)
    return tuple(sorted(argument_indices(request, len(signature(function).parameters), "argnums")))


def build_request(function, args, kwargs, optimize, argnums):
    """Bind the actual call, including defaults supplied by a graph compiler."""
    if optimize == "forward":
        query = function(*args, **kwargs)
        layout, arrays = separate_inputs(query)
        return query, layout, arrays, FORWARD

    bound = signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    names = tuple(bound.arguments)
    arguments = tuple(bound.arguments.values())
    inputs, paths, selected = builder_inputs(arguments, names, argnums)

    def build(*values):
        replacements = {id(x): y for x, y in zip(inputs, values, strict=True)}
        supplied = {
            name: map_leaves(value, lambda _, x: replacements.get(id(x), x))
            for name, value in bound.arguments.items()
        }
        call = BoundArguments(bound.signature, supplied)
        query = function(*call.args, **call.kwargs)
        layout, arrays = separate_inputs(query)
        batch = replace(query, arrays=()) if isinstance(query, Batch) else None
        return (layout, batch), arrays

    (layout, batch), arrays, deps = backend_of(*inputs).trace_inputs(build, inputs)
    query = bind_inputs(layout, arrays) if batch is None else replace(batch, arrays=arrays)
    target = builder_objective(layout, names, selected, paths, deps)
    return query, layout, arrays, target
