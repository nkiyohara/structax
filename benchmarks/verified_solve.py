"""Compare ordinary and Lean-constrained diagonal solves and products.

Run `python -m benchmarks.verified_solve` after building the Lean project.
"""

from statistics import median
from time import perf_counter

import numpy as np

import structax as stx
from structax.interop import lean
from structax.serialization.plans import program_fingerprint


def timed(call):
    start = perf_counter()
    result = call()
    return result, perf_counter() - start


def compare():
    """Measure cold plan-cache calls, then interleave warm executions."""
    d = np.linspace(1.0, 2.0, 64)
    b = np.random.default_rng(12).normal(size=(len(d), 8))
    query = stx.solve(stx.diag(d), b)
    stx.plan(query).results(query)
    stx.api.clear_plan_caches()
    baseline, ordinary_seconds = timed(lambda: stx.plan(query))
    stx.api.clear_plan_caches()
    checked, checked_seconds = timed(lambda: lean.plan(query, lean_root="lean"))

    program = checked.program()
    assert program_fingerprint(program) == program_fingerprint(baseline._program)
    assert [i.op for i in program.body] == [i.op for i in baseline._program.body]
    assert checked.report.attempts[-1].forward_flops == int(baseline._program.work.flops)
    assert checked.rational_entries == b.size
    assert checked.report.optimal
    for plan in (baseline, checked):
        result = plan.results(query)
        np.testing.assert_array_equal(result.status, np.zeros(b.shape[1], dtype=int))
        np.testing.assert_array_equal(result.value, b / d[:, None])

    ordinary, verified = [], []
    for _ in range(20):
        ordinary.append(timed(lambda: baseline.results(query))[1])
        verified.append(timed(lambda: checked.results(query))[1])

    print("### NumPy float64 diagonal solve, 64 rows and 8 RHS columns")
    print("Both plans have the same SSA and kernel sequence.")
    print(f"Each executes {len(program.body)} instructions and {int(program.work.flops)} FLOPs.")
    print("Times below are milliseconds. Planning includes offline checking.")
    print("Each plan starts with an empty plan cache. Execution is the median of 20 warm calls.")
    print()
    print("| Mode | Planning | Offline checking | Execution | Rational entries |")
    print("| --- | ---: | ---: | ---: | ---: |")
    print(f"| Ordinary | {ordinary_seconds * 1000:.3f} | 0 | {median(ordinary) * 1000:.3f} | 0 |")
    print(
        f"| Verified | {checked_seconds * 1000:.3f} | {checked.report.check_seconds * 1000:.3f} "
        f"| {median(verified) * 1000:.3f} | {checked.rational_entries} |"
    )


def sharing():
    """Vary output reuse while keeping all factor and RHS values fixed."""
    d = stx.diag(np.linspace(1.0, 2.0, 64))
    e = stx.diag(np.linspace(2.0, 3.0, 64))
    a = d @ e @ d
    b = np.random.default_rng(12).normal(size=(64, 8))
    print("\n### Three diagonal factors, 64 rows and 8 RHS columns")
    print("Input edges count every instruction operand. Source sizes are UTF-8 bytes.")
    print("| Outputs | RHS slots | Instructions | Input edges | Source | Rational entries |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for outputs, shared in ((1, True), (8, True), (8, False)):
        queries = tuple(stx.solve(a, b if shared else b.copy()) for _ in range(outputs))
        selected = lean.plan(queries, lean_root="lean")
        run = selected.run(queries)
        program = selected.program()
        edges = sum(len(ins.inputs) for ins in program.body)
        slots = 1 if shared else outputs
        assert all(np.all(result.ok) for result in run.results)
        rhs_slots = set()
        for bounds in run.bounds:
            assert bounds and isinstance(bounds[0], lean.ColumnBounds)
            assert all(col is not None for col in bounds)
            rhs_slots.add(bounds[0].rhs_slot)
        assert len(rhs_slots) == slots
        assert selected.rational_entries == slots * b.size
        print(
            f"| {outputs} | {slots} | {len(program.body)} | {edges} | "
            f"{len(selected.source.encode('utf-8'))} | {selected.rational_entries} |"
        )


def products():
    """Measure the additional passes for two distinct reciprocals and a shared square."""
    d = np.linspace(3.0, 7.0, 64)
    e = np.linspace(5.0, 9.0, 64)
    print("\n### Product of rounded reciprocals, 64 rows")
    print("Timings are medians of 20 warm executions in milliseconds.")
    print("| Distinct inputs | Witnesses | Rational entries | Ordinary | Checked |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for other in (d, e):
        query = stx.diagonal(stx.inv(stx.diag(d) @ stx.diag(other)))
        plan = stx.plan(query)
        checked = lean.check(plan, lean_root="lean")
        first = checked.run(query)
        assert first.bounds[0] is not None
        (bound,) = first.bounds[0]
        assert isinstance(bound, lean.ProductBound)
        assert bound.local_error > 0 and all(f.error > 0 for f in bound.operands)
        np.testing.assert_array_equal(first.results[0].value, plan.results(query).value)
        distinct = 1 if other is d else 2
        assert (bound.operands[0] is bound.operands[1]) == (distinct == 1)
        assert bound.operation == "mul"
        assert all(f.operation == "reciprocal" for f in bound.operands)
        witnesses = {step.index for step in (*bound.operands, bound)}
        assert len(witnesses) == distinct + 1
        assert checked.rational_entries == (distinct + len(witnesses)) * len(d)
        ordinary, verified = [], []
        for _ in range(20):
            ordinary.append(timed(lambda: plan.results(query))[1])
            verified.append(timed(lambda: checked.run(query))[1])
        print(
            f"| {distinct} | {len(witnesses)} | {checked.rational_entries} | "
            f"{median(ordinary) * 1000:.3f} | {median(verified) * 1000:.3f} |"
        )


if __name__ == "__main__":
    with stx.use_backend("numpy"):
        compare()
        sharing()
        products()
