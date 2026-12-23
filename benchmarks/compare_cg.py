"""Compare synchronized, warm CG solves on two matrix-free problems.

Run with JAX_PLATFORMS=cuda on the machine to be measured. Timings exclude
planning and compilation. The preconditioner is built from dynamic inputs on
each call. Use --verify to include Structax's independent verification action.
"""

import argparse
import json
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg

import structax as stx


def problem(name, n, dtype):
    rng = np.random.default_rng(731)
    b = rng.standard_normal(n)
    if name == "gauss-newton":
        # The Jacobian of tanh(M theta) for a dense 5n by n design.
        matrix = rng.standard_normal((5 * n, n)) / np.sqrt(n)
        theta = rng.standard_normal(n)
        j = (1 - np.tanh(matrix @ theta) ** 2)[:, None] * matrix

        def operator(j):
            jacobian = stx.dense(j)
            return stx.assume(jacobian.T @ jacobian + 0.1 * stx.identity(n), stx.positive_definite)

        def action(j, x):
            return j.T @ (j @ x) + 0.1 * x

        return operator, action, (jnp.asarray(j, dtype), jnp.asarray(b, dtype))

    d = np.geomspace(1, 100, n)
    u = rng.standard_normal((n, min(16, n))) / np.sqrt(n)

    def operator(d, u):
        return stx.diag(d, stx.positive_definite) + stx.low_rank(u)

    def action(d, u, x):
        return d * x + u @ (u.T @ x)

    return operator, action, tuple(jnp.asarray(x, dtype) for x in (d, u, b))


def timed(function, arrays, repeats):
    execute = jax.jit(function)
    x = execute(*arrays).block_until_ready()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        execute(*arrays).block_until_ready()
        times.append(perf_counter() - start)
    return x, 1000 * median(times)


def measure(name, args):
    operator, action, arrays = problem(name, args.size, args.dtype)
    parameters, b = arrays[:-1], arrays[-1]
    for mode in ("off", "auto"):
        method = stx.methods.CG(
            rtol=args.rtol,
            atol=0.0,
            max_iterations=args.steps,
            preconditioner=None if mode == "off" else "auto",
        )

        @stx.compute(verify_residuals=args.verify, limits=stx.Limits(max_dense_entries=0))
        def structured(*inputs):
            return stx.solve(operator(*inputs[:-1]), inputs[-1], method=method)

        def reference(*inputs):
            def matvec(x):
                return action(*inputs[:-1], x)

            precondition = None
            if mode == "auto":
                if name == "gauss-newton":
                    diagonal = jnp.sum(inputs[0] ** 2, axis=0) + 0.1
                else:
                    diagonal = inputs[0] + jnp.sum(inputs[1] ** 2, axis=1)

                def precondition(x):
                    return x / diagonal

            return cg(
                matvec, inputs[-1], tol=args.rtol, atol=0.0, maxiter=args.steps, M=precondition
            )[0]

        result = structured.results(*arrays)
        result.unwrap()
        plan = structured.plan(*arrays)
        print(
            json.dumps(
                {
                    "case": name,
                    "structax_preconditioner": mode,
                    "jax_preconditioner": "off" if mode == "off" else "jacobi",
                    "iterations_structax": int(result.diagnostics.iterations),
                    "plan": plan.explain(brief=True),
                }
            )
        )
        for implementation, function in (("structax", structured), ("jax", reference)):
            x, ms = timed(function, arrays, args.repeats)
            relative = float(jnp.linalg.norm(b - action(*parameters, x)) / jnp.linalg.norm(b))
            if not np.isfinite(relative) or relative > 2 * args.rtol:
                raise ValueError(f"{implementation} failed residual check: {relative}")
            print(json.dumps({"solver": implementation, "median_ms": ms, "residual": relative}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    device = jax.devices()[0]
    print(
        json.dumps(
            {
                **vars(args),
                "device": device.device_kind,
                "platform": device.platform,
                "jax": jax.__version__,
                "structax": stx.__version__,
                "matmul_precision": str(jax.config.jax_default_matmul_precision),
                "synchronization": "block_until_ready",
            }
        )
    )
    for name in ("gauss-newton", "diagonal-low-rank"):
        measure(name, args)


if __name__ == "__main__":
    main()
