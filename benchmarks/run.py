"""Run the benchmarks and print a table.

    uv run python -m benchmarks.run [--cases NAME ...] [--sizes N ...] [--repeat R]
                                    [--json PATH]

Prints one row per case and size, with Structax beside dense JAX and their ratio, and
writes the rows as JSON when `--json` is given.
"""

import argparse
import json
from dataclasses import asdict
from math import isinf
from pathlib import Path

from .cases import CASES, GAUSS_NEWTON_SIZES
from .measure import measure


def _number(x, scale=1, spec=".3f"):
    return "n/a" if x is None else format(x * scale, spec)


def _check_share(row):
    if row.check_delta is None:
        return None, "n/a"
    if row.check_resolution is None:
        return None, "unresolved (one pair)"
    uncertainty = 100 * row.check_resolution / row.structax.run
    if abs(row.check_delta) <= row.check_resolution:
        return None, f"unresolved (±{uncertainty:.1f} pp)"
    share = row.check_delta / row.structax.run
    return share, f"{100 * share:.1f} (±{uncertainty:.1f} pp)"


def main(argv: list[str] | None = None) -> None:
    cases = {case.name: case for case in CASES}
    parser = argparse.ArgumentParser(
        description="Measure synthetic structured and dense solves on CPU."
    )
    parser.add_argument("--cases", nargs="+", choices=cases, default=list(cases))
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--dense-mib", type=int, default=512)
    parser.add_argument("--torch", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if min([args.repeat, *(args.sizes or ())]) < 1 or args.dense_mib < 0:
        parser.error("sizes and repeat must be positive and --dense-mib nonnegative")
    print(
        f"CPU float64 | synchronized warm median of {args.repeat} | dense cap {args.dense_mib} MiB"
    )
    print(
        "Times in ms. XLA peak heap and allocated buffers (including temporaries) in MiB; "
        "n/a when unavailable."
    )
    print(
        "Difference is the largest per-output relative max error; estimators use standard errors."
    )
    if "diagonal_low_rank_sample" in args.cases:
        print("For diagonal_low_rank_sample the roots use different draws, so difference is n/a.")
    print(
        "Checks % compares paired runs with verify_residuals=True and verify_residuals=False. "
        "Spread is the largest deviation from the median difference, in percentage points."
    )
    print("Flops and ns/flop for gradient cover only the primal. PyTorch timings are CPU eager.")
    print(
        "case | n | plan | compile | run | peak MiB | buffers MiB "
        "| dense compile | dense run | dense peak MiB | dense buffers MiB"
        " | dense/run | difference | flops | ns/flop | checks % | torch run | CG iterations",
        flush=True,
    )
    rows = []
    for name in args.cases:
        default_sizes = {
            "gauss_newton": GAUSS_NEWTON_SIZES,
            "sparse_laplacian": (10_000, 100_000, 1_000_000),
            "selection_gram": (1000, 10_000, 100_000),
            "diagonal_low_rank_sample": (1000, 10_000, 100_000),
        }.get(name, (500, 2000, 10000, 50000))
        for n in args.sizes or default_sizes:
            if name == "gauss_newton" and n > max(GAUSS_NEWTON_SIZES):
                print(f"{name} | {n} | skipped (limited to {max(GAUSS_NEWTON_SIZES)} parameters)")
                continue
            row = measure(
                cases[name], n, repeat=args.repeat, dense_mib=args.dense_mib, torch=args.torch
            )
            s, d = row.structax, row.dense
            speedup = d.run / s.run if d else None
            share, share_text = _check_share(row)
            ns_per_flop = 1e9 * s.run / row.predicted_flops if row.predicted_flops else None
            cells = (
                name,
                str(n),
                _number(s.plan, 1000),
                _number(s.compile, 1000),
                _number(s.run, 1000),
                _number(s.memory, 2**-20),
                _number(s.allocation, 2**-20),
                _number(d.compile if d else None, 1000),
                _number(d.run if d else None, 1000),
                _number(d.memory if d else None, 2**-20),
                _number(d.allocation if d else None, 2**-20),
                _number(speedup),
                _number(row.difference, spec=".3g"),
                _number(row.predicted_flops, spec=".6g"),
                _number(ns_per_flop, spec=".3g"),
                share_text,
                _number(row.torch_run, 1000),
                str(row.iterations) if row.iterations is not None else "n/a",
            )
            print(" | ".join(cells), flush=True)
            rows.append(
                {
                    **asdict(row),
                    "difference": "infinity"
                    if row.difference is not None and isinf(row.difference)
                    else row.difference,
                    "dense_speedup": speedup,
                    "check_share": share,
                    "ns_per_predicted_flop": ns_per_flop,
                    "primal_only_flops": name == "gradient",
                }
            )
            if args.json:
                args.json.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
