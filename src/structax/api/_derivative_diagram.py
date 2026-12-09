"""Draw the chain rule across native network and analytical rule boundaries."""

import numpy as np

from ..ir import Instruction, Output, Program, Region, Value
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
    working = plan.forward.assembled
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
        bindings.extend(("varied input", v) for v in args)
    else:
        bindings.extend(("tangent seed", directions.get(v)) for v in args if differentiable(v))
    return _scope(program, bindings)


def derivative_graph(plan, mode, names):
    if mode not in ("forward", "reverse"):
        raise ValueError('derivative must be "reverse", "forward", or None')
    reverse = mode == "reverse"
    stages, body = [], []
    inputs = plan._program.inputs

    def primal(label, program, args):
        records = tuple(
            Output(
                tuple(map(_fresh, r.value)) if isinstance(r.value, tuple) else _fresh(r.value),
                _fresh(r.status),
            )
            for r in program.results
        )
        if records:
            # Keep the primal stage compact; its detailed graph is available on its own.
            retained = tuple(v for r in records for v in r.leaves())
            body.append(Instruction(label + " primal", args, (), retained, program.work))
        return records

    network = getattr(plan, "_network", None)
    if network is not None:
        network_records = primal("network", network, inputs)
        stages.append((None, network, inputs, network_records))
        args = plan._arguments(inputs, tuple((r.value, r.status) for r in network_records))
        rules = plan.stage
    else:
        args, rules = inputs, plan

    if rules is not None:
        records = primal("rule", rules._program, args)
        stages.append((rules, rules._derivative_program(mode), args, records))
        results = records[: rules._root_count]
    else:
        results = ()

    outputs = plan._select(network_records, results) if network is not None else results
    names = [
        key if key is not None else name
        for key, name in zip(report.output_keys(plan.structure.tree), names, strict=True)
    ]
    primals = [(v, f"input {i}") for i, v in enumerate(inputs) if differentiable(v)]
    answers = [
        (v, name if not isinstance(r.value, tuple) else f"{name}[{i}]")
        for name, r in zip(names, outputs, strict=True)
        for i, v in enumerate(components(r.value))
        if differentiable(v)
    ]
    domain, images = (answers, primals) if reverse else (primals, answers)
    seeds = tuple(_fresh(v) for v, _ in domain)
    directions = dict(zip((v for v, _ in domain), seeds, strict=True))
    statuses = {}

    for rules, program, args, records in reversed(stages) if reverse else stages:
        if not program.results:
            continue
        roots = records if rules is None else records[: rules._root_count]
        active = tuple(v for v in args if differentiable(v))
        values = tuple(v for r in roots for v in components(r.value) if differentiable(v))
        points, targets = (values, active) if reverse else (active, values)
        deltas = tuple(map(_fresh, targets))
        if rules is None:
            scope = Region(
                program.inputs,
                (),
                program.body,
                _values(program.results),
                program.results[0].status,
            )
            retained = tuple(v for r in records for v in r.leaves())
            carried = tuple(directions[v] for v in points if v in directions)
            operation = "backend_vjp" if reverse else "backend_jvp"
            arguments = (scope, *args, *retained, *carried)
            work = Work()
        else:
            scope = _analytical_scope(rules, program, args, records, directions, body, reverse)
            operation = "analytical_vjp" if reverse else "analytical_jvp"
            arguments = (scope,)
            work = rules.reverse.work if reverse else program.work
        code = Value((), np.dtype("int32"))
        body.append(Instruction(operation, arguments, (), (*deltas, code), work))
        for v, delta in zip(targets, deltas, strict=True):
            status = code
            if v in directions:
                total = _fresh(v)
                body.append(Instruction("add", (directions[v], delta), (), (total,), Work()))
                delta = total
                if v in statuses:
                    status = _fresh(code)
                    body.append(Instruction("maximum", (statuses[v], code), (), (status,), Work()))
            directions[v] = delta
            statuses[v] = status

    result = tuple(Output(directions[v], statuses[v]) for v, _ in images if v in statuses)
    role = "cotangent" if reverse else "tangent"
    return (
        Program((*inputs, *seeds), tuple(body), result),
        [*(f"primal input {i}" for i in range(len(inputs))), *(f"{role} {n}" for _, n in domain)],
        [f"{role} {n}" for v, n in images if v in statuses],
    )
