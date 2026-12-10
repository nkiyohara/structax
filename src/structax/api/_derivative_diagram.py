"""Draw the analytical derivative and its dependencies on the primal program."""

import numpy as np

from ..ir import Instruction, Output, Program, Region, Value
from ..ir.pretty import program_view
from ..kernels.cost import Work
from ..planner import report
from ..planner.assemble import components
from ..planner.differential import differentiable


def _fresh(value):
    return Value(value.shape, value.dtype)


def _values(records):
    return tuple(dict.fromkeys(v for r in records for v in components(r.value)))


def _scope(program, bindings):
    """Show which enclosing values supply the inputs of a stage's program."""
    setup = tuple(
        Instruction(label, () if value is None else (value,), (), (parameter,), Work())
        for parameter, (label, value) in zip(program.inputs, bindings, strict=True)
        if parameter is not value
    )
    return Region(
        (),
        tuple(dict.fromkeys(value for _, value in bindings if value is not None)),
        (*setup, *program.body),
        _values(program.results),
        program.results[0].status,
    )


def _analytical_scope(plan, program, args, records, directions, body, reverse):
    # The execution boundary may retain unrounded answers after the forms.
    working = plan._forward.assembled
    roots, held = records[: plan._root_count], records[plan._root_count :]
    count = len(working.program.results) - len(roots)
    answers = tuple(v for r in roots for v in components(r.value))
    primals = answers if len(held) == count else tuple(r.value for r in held[count:])
    retained = {
        index: f"retained primal factor: {form.shape.name}"
        for form, (_, positions) in working.forms.items()
        for index in positions
    }
    for group in working.held:
        for _, residuals in group.values():
            for name, index in residuals.items():
                retained.setdefault(index, f"retained primal contraction: {name}")
    bindings = [
        *(("primal argument", v) for v in args),
        *((retained[i], r.value) for i, r in enumerate(held[:count], len(roots))),
        *(("primal answer", v) for v in primals),
    ]
    if reverse:
        weights, masks = [], []
        for record in roots:
            seeds = tuple(directions.get(v) for v in components(record.value))
            weights.extend(seeds)
            mask = Value(record.status.shape, np.dtype(bool))
            inputs = (record.status, *(v for v in seeds if v is not None))
            body.append(Instruction("cotangent mask", inputs, (), (mask,), Work()))
            masks.append(mask)
        bindings.extend(
            ("cotangent seed" if v is not None else "zero cotangent", v) for v in weights
        )
        bindings.extend(("active cotangent", v) for v in masks)
        bindings.extend(("varied input", args[i]) for i in plan._reverse.floating)
    else:
        bindings.extend(("tangent seed", directions.get(v)) for v in args if differentiable(v))
    return _scope(program, bindings)


def derivative_graph(plan, mode, names, input_names):
    if mode not in ("forward", "reverse"):
        raise ValueError('derivative must be "reverse", "forward", or None')
    reverse = mode == "reverse"
    primal = plan._program
    inputs = primal.inputs
    records = tuple(
        Output(
            tuple(map(_fresh, r.value)) if isinstance(r.value, tuple) else _fresh(r.value),
            _fresh(r.status),
        )
        for r in primal.results
    )
    outputs = records[: plan._root_count]
    names = [
        key if key is not None else name
        for key, name in zip(report.output_keys(plan._layout.tree), names, strict=True)
    ]
    primals = [(v, n) for v, n in zip(inputs, input_names, strict=True) if differentiable(v)]
    answers = [
        (v, name if not isinstance(r.value, tuple) else f"{name}[{i}]")
        for name, r in zip(names, outputs, strict=True)
        for i, v in enumerate(components(r.value))
        if differentiable(v)
    ]
    domain, images = (answers, primals) if reverse else (primals, answers)
    seeds = tuple(_fresh(v) for v, _ in domain)
    directions = dict(zip((v for v, _ in domain), seeds, strict=True))
    body = []
    if records:
        retained = tuple(v for r in records for v in r.leaves())
        view = program_view(primal, show_checks=False)
        checks = tuple(
            dict.fromkeys(
                label
                for output in primal.results[: plan._root_count]
                for label in view.checks(output.status)
            )
        )
        body.append(Instruction("primal", inputs, (("checks", checks),), retained, primal.work))
    derivative = plan._derivative_program(mode)
    result = ()
    if derivative.results:
        scope = _analytical_scope(plan, derivative, inputs, records, directions, body, reverse)
        operation = f"{mode}-mode derivative"
        work = plan._reverse.work if reverse else derivative.work
        deltas = tuple(_fresh(v) for v, _ in images)
        code = Value((), np.dtype("int32"))
        # Both derivative paths mask their results using the primal statuses.
        arguments = (scope, *(r.status for r in outputs))
        body.append(Instruction(operation, arguments, (), (*deltas, code), work))
        result = tuple(Output(delta, code) for delta in deltas)
    seed_role = "seed for" if reverse else "tangent for"
    return (
        Program((*inputs, *seeds), tuple(body), result),
        [*input_names, *(f"{seed_role} {n}" for _, n in domain)],
        [f"∂L/∂{n}" if reverse else f"tangent {n}" for _, n in images] if result else [],
    )
