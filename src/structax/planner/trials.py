"""Trial compilation across expansion, selection and assembly.

Expansion is supplied by the caller: this driver never imports search. Search can
request an exact preconditioner trial, and diagnostics can verify alternatives,
without selection or assembly depending on either caller.
"""

from dataclasses import replace

from ..errors import PlanningError, SearchBudgetExceeded, Unsupported
from ..ir import Value
from ..ir.trace import live
from ..queries import solve
from .assemble import Fragments, components
from .extract import assemble_feasible, select
from .preconditioners import PreconditionerChoice, proposals, repeated_cost
from .structure import bind_inputs, separate_inputs


def _inverse_trial(engine, matrix, factory, iterations, limits, expand):
    rhs = Value((matrix.shape[0],), matrix.dtype or engine.default_dtype)
    needed = tuple(q for q, *_ in factory.holes)
    structure, leaves = separate_inputs((*needed, solve(matrix, rhs)), backend=engine.backend)
    # As before, a factory with subqueries plans setup and inverse together.
    # Only generic diagonal extraction is excluded, never other column loops.
    rules = engine.rules
    if needed:
        rules = rules.excluding(lambda rule: rule.columnwise_diagonal)
    graph = expand(
        structure, rules, limits, verify_residuals=False, default_dtype=engine.default_dtype
    )
    choice = select(graph)
    if choice is None:
        return None
    try:
        assembled = assemble_feasible(graph, choice)
    except SearchBudgetExceeded:
        raise
    except PlanningError:
        return None
    index = next(i for i, leaf in enumerate(leaves) if leaf is rhs)
    program = assembled.program
    price = repeated_cost(
        factory.body, program, program.inputs[index], iterations, limits.cost_model
    )
    return price, assembled, leaves


def automatic_preconditioner(engine, a, method, builder, *, expand):
    """Choose the cheapest feasible exact inverse under the requested cost model."""
    limits = replace(engine.limits, max_dense_entries=engine.dense_entry_limit)
    iterations = method.max_iterations or 10 * int(a.shape[0])
    requirement = method.preconditioner_requirement
    skipped = []
    best = None
    for rule, matrix, factory in proposals(engine, a, builder.inputs):
        if requirement not in engine.properties(matrix):
            reason = f"{type(method).__name__} requires {requirement.name}, which is unproven"
        else:
            trial = _inverse_trial(engine, matrix, factory, iterations, limits, expand)
            if trial is not None:
                price, assembled, leaves = trial
                rank = (price, rule.id)
                if best is None or rank < best[0]:
                    best = rank, rule, matrix, factory, assembled, leaves
                continue
            reason = "its inverse has no exact plan within the limits"
        skipped.append(f"skipped {rule.name}: {reason}")

    if best is None:
        return None, PreconditionerChoice(None, tuple(skipped))
    _, rule, matrix, factory, assembled, leaves = best
    graph, choice = assembled.graph, assembled.choice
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
    return matrix, PreconditionerChoice(rule.name, tuple(skipped), reference=rule.reference)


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
