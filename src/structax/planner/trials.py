"""Trial compilation across expansion, selection and assembly.

Expansion is supplied by the caller: this driver never imports search. Search can
request an exact preconditioner trial, and diagnostics can verify alternatives,
without selection or assembly depending on either caller.
"""

from dataclasses import replace

from .. import operators
from ..errors import PlanningError, SearchBudgetExceeded, Unsupported
from ..ir import Value
from ..ir.trace import live
from ..queries import solve
from .assemble import Fragments, components
from .extract import assemble_feasible, select
from .preconditioners import PreconditionerChoice, choose, leading_terms
from .structure import bind_inputs, separate_inputs


def automatic_preconditioner(engine, a, method, builder, *, expand):
    """Choose and bind the first admissible exact inverse, using the search context."""
    # Exact solve probes cannot recursively request another named iteration.
    limits = replace(engine.limits, max_dense_entries=engine.dense_entry_limit)
    restricted = engine.rules.without("diagonal_by_columns")
    factory = engine.builder(builder.inputs)
    chosen = None

    def plans(matrix):
        nonlocal chosen
        rhs = Value((matrix.shape[0],), matrix.dtype or engine.default_dtype)
        needed = tuple(q for q, *_ in factory.holes)
        structure, leaves = separate_inputs((*needed, solve(matrix, rhs)), backend=engine.backend)
        rules = restricted if needed else engine.rules
        graph = expand(
            structure, rules, limits, verify_residuals=False, default_dtype=engine.default_dtype
        )
        choice = select(graph)
        if choice is None:
            return False
        if limits.max_stored_entries is not None or limits.max_flops is not None:
            try:
                choice = assemble_feasible(graph, choice).choice
            except SearchBudgetExceeded:
                raise
            except PlanningError:
                return False
        chosen = graph, choice, leaves
        return True

    skipped = []
    requirement = method.preconditioner_requirement

    def accept(fn, matrix):
        if requirement not in engine.properties(matrix):
            reason = f"{type(method).__name__} requires {requirement.name}, which is unproven"
        elif plans(matrix):
            return True
        else:
            reason = "its inverse has no exact plan within the limits"
        name = fn.__name__
        if fn is leading_terms and isinstance(matrix, operators.Sum):
            name += f" (prefix length {len(matrix.terms)})"
        skipped.append(f"skipped {name}: {reason}")
        return False

    with factory:
        result = choose(
            a,
            accept,
            source_properties=engine.properties(a),
            limits=limits,
            iterations=method.max_iterations or 10 * int(a.shape[0]),
            providers=engine.rules.of_kind("preconditioner"),
        )
    if result is None:
        return None, PreconditionerChoice(None, tuple(skipped))
    fn, matrix = result
    graph, choice, leaves = chosen
    fragments = Fragments(builder, graph, choice)
    source = dict(zip(graph.inputs, leaves, strict=True))
    structure, arrays = separate_inputs(matrix, backend=engine.backend)
    calls = tuple(
        (goal, tuple(source[v] for v in inputs), output, columns, times)
        for (goal, inputs), (_, output, columns, times) in zip(
            graph.roots[:-1], factory.holes, strict=True
        )
    )
    # Factory queries may read values computed earlier in the factory trace.
    # Replay their arguments and the factory instructions in dependency order.
    arguments = tuple(v for _, actuals, *_ in calls for v in actuals)
    outputs = tuple(v for _, _, output, *_ in calls for v in components(output))
    _, captures = live(factory.body, (*arrays, *arguments), outputs)
    resolve = fragments.resolver(factory.body, {v: v for v in captures}, calls)
    matrix = bind_inputs(structure, tuple(resolve(v) for v in arrays))
    return matrix, PreconditionerChoice(fn.__name__, tuple(skipped))


def failed_trial(graph, structure, limits, *, expand, default_dtype=None, compile_program=None):
    """Return the failed trial graph, or None after a complete feasible compilation."""
    trial = expand(
        structure,
        graph.rules,
        limits,
        verify_residuals=graph.verify_residuals,
        default_dtype=graph.default_dtype if default_dtype is None else default_dtype,
    )
    try:
        choice = select(trial)
        if choice is not None:
            assembled = assemble_feasible(trial, choice)
            if compile_program is not None:
                compile_program(assembled)
            return None
    except (PlanningError, Unsupported):
        pass
    return trial
