"""Draw the chain rule across native network and analytical rule boundaries."""

import numpy as np

from ..ir import Instruction, Output, Program, Region, Value
from ..kernels.cost import Work


def _parts(value):
    return value if isinstance(value, tuple) else (value,)


def _active(value):
    return value.dtype != "key" and np.dtype(value.dtype).kind in "fc"


def _fresh(value):
    return Value(value.shape, value.dtype)


def derivative_graph(plan, mode, names):
    if mode not in ("forward", "reverse"):
        raise ValueError('derivative must be "reverse", "forward", or None')
    # Primal nodes retain independent statuses and the rule program's saved factors.
    stages, body = [], []
    inputs = plan._program.inputs

    def stage(label, primal, derivative, args, count, work):
        def record(r):
            parts = tuple(map(_fresh, _parts(r.value)))
            return Output(parts if isinstance(r.value, tuple) else parts[0], _fresh(r.status))

        records = tuple(map(record, primal.results))
        retained = tuple(v for r in records for v in r.leaves())
        body.append(Instruction(label + " primal", args, (), retained, primal.work))
        values = tuple(v for r in records[:count] for v in _parts(r.value) if _active(v))
        stages.append((label, derivative, args, retained, values, work))
        return records[:count]

    if hasattr(plan, "_network"):
        network = plan._network
        records = stage("network", network, network, inputs, len(network.results), Work())
        args = plan._arguments(inputs, tuple((r.value, r.status) for r in records))
        rules = plan.stage
    else:
        records, args, rules = (), inputs, plan

    if rules:
        program = rules._derivative_program(mode)
        work = rules.reverse.work if mode == "reverse" else program.work
        results = stage("rule", rules._program, program, args, rules._root_count, work)
    else:
        results = ()
    outputs = plan._select(records, results) if hasattr(plan, "_network") else results
    primals = [(v, f"input {i}") for i, v in enumerate(inputs) if _active(v)]
    answers = [
        (v, name if not isinstance(r.value, tuple) else f"{name}[{i}]")
        for name, r in zip(names, outputs, strict=True)
        for i, v in enumerate(_parts(r.value))
        if _active(v)
    ]
    reverse = mode == "reverse"
    domain, images = (answers, primals) if reverse else (primals, answers)
    seeds = tuple(_fresh(v) for v, _ in domain)
    directions = dict(zip((v for v, _ in domain), seeds, strict=True))

    def accumulate(v, dv):
        if v in directions:
            total = _fresh(v)
            body.append(Instruction("add", (directions[v], dv), (), (total,), Work()))
            dv = total
        directions[v] = dv

    for label, program, args, retained, values, work in reversed(stages) if reverse else stages:
        if not program.results:
            continue
        active = tuple(v for v in args if _active(v))
        points, targets = (values, active) if reverse else (active, values)
        deltas = tuple(_fresh(v) for v in targets)
        carried = tuple(directions[v] for v in points if v in directions)
        # A native derivative encloses its primal. A rule VJP differentiates
        # the analytical scalar contributions with its retained factors fixed.
        scope = Region(
            program.inputs,
            (),
            program.body,
            tuple(v for r in program.results for v in (*_parts(r.value), r.status)),
            program.results[0].status,
        )
        operation = ("backend_" if label == "network" else "analytical_") + (
            "vjp" if reverse else "jvp"
        )
        code = Value((), np.dtype("int32"))
        body.append(
            Instruction(operation, (scope, *args, *retained, *carried), (), (*deltas, code), work)
        )
        for v, dv in zip(targets, deltas, strict=True):
            accumulate(v, dv)

    result = tuple(Output(directions[v], code) for v, _ in images if v in directions)
    role = "cotangent" if reverse else "tangent"
    return (
        Program((*inputs, *seeds), tuple(body), result),
        [*(f"primal input {i}" for i in range(len(inputs))), *(f"{role} {n}" for _, n in domain)],
        [f"{role} {n}" for v, n in images if v in directions],
    )
