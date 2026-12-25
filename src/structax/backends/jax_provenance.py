"""Stage a pure query builder once and evaluate its JAX equations on the original inputs."""

import jax
import jax.numpy as jnp
from jax.extend import core
from jax.lax import stop_gradient_p

from .provenance import UNKNOWN, Sources, combine, direct_inputs, parameters


def _dependencies(program, arguments, known):
    graph = program.jaxpr
    nodes = dict(zip(graph.invars, arguments, strict=True))
    for var, value in zip(graph.constvars, program.consts, strict=True):
        nodes[var] = known.get(id(value), UNKNOWN)

    def read(var):
        return Sources() if isinstance(var, core.Literal) else nodes[var]

    for equation in graph.eqns:
        operands = tuple(read(x) for x in equation.invars)
        if equation.primitive is getattr(core.primitives, "jit_p", None):
            # A compiled helper can return several independent arrays.
            groups = _dependencies(equation.params["jaxpr"], operands, known)
        elif equation.primitive is stop_gradient_p:
            # The program states that no derivative passes. The values still vary.
            groups = (Sources(),)
        else:
            # Other primitives may couple any of their inputs, including
            # the predicate of an array-valued conditional.
            groups = (combine(operands),) * len(equation.outvars)
        nodes.update(zip(equation.outvars, groups, strict=True))
    return tuple(read(var) for var in graph.outvars)


def _distinct(variables, outputs):
    """Give each traced value its own array.

    A stopped concrete array is the original object, and slots are matched by
    identity. Without a copy, the stopped and the live use would become one input.
    """
    owners: dict[int, object] = {}
    return tuple(
        x if owners.setdefault(id(x), var) is var else jnp.array(x, copy=True)
        for var, x in zip(variables, outputs, strict=True)
    )


def trace_inputs(build, inputs):
    """Trace array dataflow without asking AD which inputs have nonzero tangents."""
    if not inputs or not all(isinstance(x, (jax.Array, jax.ShapeDtypeStruct)) for x in inputs):
        return direct_inputs(build, inputs)

    layouts = []

    def flatten(*values):
        template, outputs = build(*values)
        layouts.append(template)
        return outputs

    try:
        program, shapes = jax.make_jaxpr(flatten, return_shape=True)(*inputs)
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        # Concrete-only host logic has no trace. The original inputs still work
        # in eager mode, and opaque results must widen the active set.
        template, outputs, sources = direct_inputs(build, inputs)
        return template, outputs, tuple(combine((s, UNKNOWN)) for s in sources)
    variables = program.jaxpr.outvars
    if any(isinstance(x, jax.ShapeDtypeStruct) for x in inputs):
        # Preserve repeated uses of one variable, but keep a stopped use distinct
        # from its live source even when their shapes and dtypes coincide.
        specs = {id(v): s for v, s in zip(variables, shapes, strict=True)}
        forwarded = {id(v): x for v, x in zip(program.jaxpr.invars, inputs, strict=True)}
        for eqn in program.jaxpr.eqns:
            if eqn.primitive is stop_gradient_p and id(eqn.invars[0]) in forwarded:
                forwarded[id(eqn.outvars[0])] = forwarded[id(eqn.invars[0])]
        owners: dict[int, object] = {}
        for v in variables:
            x = forwarded.get(id(v))
            if x is not None and owners.setdefault(id(x), v) is v:
                specs[id(v)] = x
        outputs = tuple(specs[id(v)] for v in variables)
    else:
        outputs = _distinct(variables, core.jaxpr_as_fun(program)(*inputs))
    known = parameters(inputs)
    arguments = tuple(known[id(x)] for x in inputs)
    return layouts[0], outputs, _dependencies(program, arguments, known)
