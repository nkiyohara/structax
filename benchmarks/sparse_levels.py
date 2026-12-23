"""Time the level-batched PyTorch sparse kernels and check their cost estimates.

    uv run --no-sync python -m benchmarks.sparse_levels --grid 30 60 --cube 8 12

Every kernel runs on the factor pattern of a nearest-neighbor grid. The table gives its
best time, the time that `calibrate_hardware` and the declared work predict, and the
entries of its packed indices next to an explicit table of updated factor entries. A
cost estimate is useful if the two times keep the same order across kernels and sizes.
`--scalar` also times the entry-by-entry recurrences, which need minutes above a
20 × 20 grid.
"""

import argparse
from functools import partial
from itertools import product
from time import perf_counter

import numpy as np
import torch
from array_api_compat import torch as xp

import structax as stx
from structax.backends import by_name, sparse
from structax.families.sparse.direct import analyze_sparse, kernels, static_sparse
from structax.limits import ExecutionCost


def grid_pattern(width, dimensions):
    """Coordinates of the Dirichlet stencil on a grid with `dimensions` equal sides."""
    points = list(product(range(width), repeat=dimensions))
    position = {point: i for i, point in enumerate(points)}
    rows, cols = [], []
    for i, point in enumerate(points):
        rows.append(i)
        cols.append(i)
        for axis in range(dimensions):
            neighbor = (*point[:axis], point[axis] + 1, *point[axis + 1 :])
            if (j := position.get(neighbor)) is not None:
                rows.extend((i, j))
                cols.extend((j, i))
    return len(points), tuple(rows), tuple(cols)


def scalar_routines():
    def fori(start, stop, step, state):
        for i in range(int(start), int(stop)):
            state = step(i, state)
        return state

    def put(a, i, x):
        a[i] = x
        return a

    options = {"dtype_of": by_name("torch").kernels["dtype_of"], "xp": xp, "fori": fori, "put": put}
    return {
        "_sparse_eliminate": partial(sparse._run_elimination, **options),
        "_sparse_substitute": partial(
            sparse._run_linear_substitution, linear_solve=None, **options
        ),
        "_sparse_selected": partial(sparse._run_selected, **options),
    }


def best_time(operation, repeats):
    operation()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        times.append(perf_counter() - start)
    return min(times)


def cases(width, dimensions):
    """Kernel calls on one pattern: name, label, arguments and options."""
    n, rows, cols = grid_pattern(width, dimensions)
    analysis = analyze_sparse(static_sparse(torch.ones(len(rows)), rows, cols, (n, n)))
    ptr = np.asarray(analysis.column_ptr)
    counts = np.diff(ptr)
    values = torch.full((analysis.nnz,), -0.1, dtype=torch.float64)
    values[torch.from_numpy(ptr[:-1])] = float(counts.max())
    factor_options = {
        "work": int(np.sum((counts - 1) * counts // 2)),
        "depth": int(counts.max()).bit_length(),
    }
    vectors = torch.tensor(analysis.rows), torch.tensor(analysis.column_ptr)
    empty = values.new_zeros(0)
    with torch_binding().use():
        *_, levels = kernels._elimination_indices(analysis.rows, analysis.column_ptr, values)
    eliminate = by_name("torch").kernels["_sparse_eliminate"]
    lower, _, good = eliminate(values, *vectors, empty, kind="cholesky", **factor_options, **levels)
    assert good
    yield (
        "_sparse_eliminate",
        "cholesky",
        (values, *vectors, empty),
        levels,
        {
            "kind": "cholesky",
            **factor_options,
        },
    )
    yield (
        "_sparse_eliminate",
        "lu",
        (values, *vectors, values),
        levels,
        {
            "kind": "lu",
            **factor_options,
        },
    )
    selected = {"kind": "cholesky", "unit": False, **factor_options}
    yield "_sparse_selected", "inverse", (lower, empty, *vectors), levels, selected
    inverse, _ = by_name("torch").kernels["_sparse_selected"](
        lower, empty, *vectors, **selected, **levels
    )
    varied = (lower, empty, inverse, values, values, *vectors)
    yield "_sparse_selected_tangent", "tangent", varied, levels, selected
    yield "_sparse_selected_adjoint", "adjoint", varied, levels, selected

    # Lᴴ is stored by row in exactly the order of the packed columns of L.
    off = np.flatnonzero(np.asarray(analysis.rows) != np.asarray(analysis.cols))
    backward = (
        tuple(np.asarray(analysis.cols)[off].tolist()),
        tuple(np.asarray(analysis.rows)[off].tolist()),
        tuple((ptr - np.arange(n + 1)).tolist()),
    )
    with torch_binding().use():
        _, levels = kernels._substitution_indices(*backward, (), (), values, lower=False)
    arguments = (
        lower[torch.from_numpy(off)],
        values.new_ones(n),
        *map(torch.tensor, backward),
        lower[vectors[1][:-1]],
        empty,
        empty,
    )
    yield "_sparse_substitute", "backward", arguments, levels, {"lower": False, "unit": False}


def torch_binding():
    return stx.api.default_rules.bind(by_name("torch"))


def measure(width, dimensions, *, profile, repeats, scalar=False):
    """One record for every kernel on one grid."""
    table = by_name("torch").kernels
    slow = scalar_routines() if scalar else {}
    for name, label, arguments, levels, options in cases(width, dimensions):
        schedule = levels["schedule"]
        _, work = torch_binding().describe(name, *arguments, **options, **levels)
        seconds = best_time(partial(table[name], *arguments, **options, **levels), repeats)
        cost = ExecutionCost(
            float(work.flops),
            0,
            0,
            float(work.depth),
            tuple((category, float(amount)) for category, amount in work.kernel_flops),
        )
        yield {
            "pattern": " × ".join([str(width)] * dimensions),
            "kernel": label,
            "seconds": seconds,
            "estimate": float(profile.price(cost)),
            "flops": float(work.flops),
            "depth": float(work.depth),
            "indices": schedule.index_entries,
            "expanded": 3 * options["work"] if "work" in options else None,
            "scalar": best_time(partial(slow[name], *arguments, **options), 1)
            if name in slow
            else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grid", type=int, nargs="*", default=[20, 40])
    parser.add_argument("--cube", type=int, nargs="*", default=[6, 10])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--scalar", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    profile = stx.api.calibrate_hardware(backend="torch", dtype="float64")
    print(f"{profile.name}: rates {dict(profile.kernel_rates)}, {profile.depth_seconds:.2e} s/step")
    print("pattern | kernel | seconds | estimate | flops | depth | indices | expanded | speedup")
    print("--- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---:")
    for dimensions, widths in ((2, options.grid), (3, options.cube)):
        for width in widths:
            for row in measure(
                width, dimensions, profile=profile, repeats=options.repeats, scalar=options.scalar
            ):
                speedup = "" if row["scalar"] is None else f"{row['scalar'] / row['seconds']:.0f}×"
                print(
                    f"{row['pattern']} | {row['kernel']} | {row['seconds']:.2e} | "
                    f"{row['estimate']:.2e} | {row['flops']:.2e} | {row['depth']:.0f} | "
                    f"{row['indices']} | {row['expanded'] or ''} | {speedup}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
