"""Bind parameter names before building queries and retain every shared array path."""

from dataclasses import replace
from inspect import BoundArguments, signature

from ..backends import backend_of
from ..fields import map_leaves
from ..ir.layout import bind_inputs
from ..planner.differentiate import FORWARD, builder_inputs, builder_objective
from ..planner.structure import Batch, separate_inputs


def parameter_names(signature, wrt):
    if wrt is None:
        return None
    if not isinstance(wrt, (tuple, list)) or not all(isinstance(k, str) for k in wrt):
        raise ValueError('On @compute use parameter names, for example wrt=("theta",)')
    for name in wrt:
        if name not in signature.parameters:
            raise ValueError(f"Unknown wrt parameter {name!r} for {signature}")
    return tuple(name for name in signature.parameters if name in wrt)


def build_request(function, args, kwargs, optimize, wrt):
    """Bind the actual call, including defaults supplied by a graph compiler."""
    if optimize == "forward":
        query = function(*args, **kwargs)
        layout, arrays = separate_inputs(query)
        return query, layout, arrays, FORWARD

    bound = signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    names = tuple(bound.arguments)
    arguments = tuple(bound.arguments.values())
    inputs, paths, selected = builder_inputs(arguments, names, wrt)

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
