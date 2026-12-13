"""Compare ordinary and Lean-constrained planning for the same NumPy solve.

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

    program = checked._execution._program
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


if __name__ == "__main__":
    with stx.use_backend("numpy"):
        compare()
