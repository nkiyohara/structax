"""Synchronized CUDA comparisons. Run each method in a fresh process."""

import argparse
import inspect
import json
import statistics
import subprocess
import sys
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.distributions import Gaussian
from structax.state_space import LinearGaussianStateSpace

PD = stx.positive_definite


@stx.compute(limits=stx.Limits(max_dense_entries=1024**2))
def noisy(a, b, d, u, rhs):
    product = stx.kron(stx.dense(a, PD), stx.dense(b, PD))
    matrix = product + stx.diag(d, PD) + stx.low_rank(u)
    return stx.solve(matrix, rhs), stx.logdet(matrix)


def pcg(xp, a, b, d, u, rhs):
    # Constant noise makes the shifted product an exact base preconditioner.
    lam, left = xp.linalg.eigh(a)
    mu, right = xp.linalg.eigh(b)
    spectrum = lam[:, None] * mu + d[0]

    def precondition(v):
        projected = left.T @ v.reshape(a.shape) @ right
        return (left @ (projected / spectrum) @ right.T).reshape(-1)

    x = xp.zeros_like(rhs)
    residual = rhs
    direction = precondition(residual)
    energy = residual @ direction
    for _ in range(u.shape[1] + 1):
        product = (a @ direction.reshape(a.shape) @ b).reshape(-1)
        action = product + d * direction + u @ (u.T @ direction)
        step = energy / (direction @ action)
        x = x + step * direction
        residual = residual - step * action
        z = precondition(residual)
        updated = residual @ z
        direction = z + (updated / energy) * direction
        energy = updated

    columns = u.T.reshape(-1, *a.shape)
    scaled = (left.T @ columns @ right) / xp.sqrt(spectrum)
    factors = scaled.reshape(u.shape[1], -1)
    gram = factors @ factors.T
    correction = xp.linalg.slogdet(gram + xp.diag(xp.ones_like(gram[0])))[1]
    return x, xp.log(spectrum).sum() + correction


@stx.compute
def kronecker_sum(a, b, rhs):
    matrix = stx.kron_sum(stx.dense(a, PD), stx.dense(b, PD))
    return stx.solve(matrix, rhs), stx.logdet(matrix)


def spectral(xp, a, b, rhs):
    lam, left = xp.linalg.eigh(a)
    mu, right = xp.linalg.eigh(b)
    spectrum = lam[:, None] + mu
    projected = left.T @ rhs.reshape(a.shape) @ right
    solution = left @ (projected / spectrum) @ right.T
    return solution.reshape(-1), xp.log(spectrum).sum()


def kalman(f, q, h, r, y):
    model = LinearGaussianStateSpace(f, q, h, r)
    return model.filter(y, parallel=True).means[:, 0]


def sequential(xp, f, q, h, r, y):
    def step(state, observation):
        mean, variance = state
        gain = variance * h / (h * variance * h + r)
        mean = mean + gain * (observation - h * mean)
        variance = (1 - gain * h) * variance
        return (f * mean, f * variance * f + q), mean

    state = (xp.zeros_like(f), xp.ones_like(f))
    if xp is jnp:
        return jax.lax.scan(step, state, y)[1].reshape(-1)
    means = []
    for observation in y:
        state, mean = step(state, observation)
        means.append(mean)
    return xp.stack(means).reshape(-1)


def associative(xp, f, q, h, r, y):
    # Map [filtered mean, variance, 1] to the next posterior in
    # homogeneous coordinates. The first step starts at (0, 1).
    ones = xp.ones_like(y)
    first = xp.concatenate((ones[:1], ones[1:] * 0))
    transition = f * (1 - first)
    noise = q * (1 - first) + first
    row1 = xp.concatenate((transition * r, h * y * transition**2, h * y * noise), 1)
    row2 = xp.concatenate((ones * 0, transition**2 * r, noise * r), 1)
    row3 = xp.concatenate((ones * 0, transition**2 * h**2, noise * h**2 + r), 1)
    matrices = xp.stack((row1, row2, row3), 1)

    def compose(left, right):
        product = right @ left
        return product / product[..., 2:3, 2:3]

    if xp is jnp:
        matrices = jax.lax.associative_scan(compose, matrices)
    else:
        stride = 1
        while stride < len(y):
            suffix = compose(matrices[:-stride], matrices[stride:])
            matrices = xp.concatenate((matrices[:stride], suffix))
            stride *= 2
    return matrices[:, 0, 2] / matrices[:, 2, 2]


def online(xp, covariance, rows, data):
    state = Gaussian.from_covariance(stx.dense(covariance, PD)).online()
    means = []
    for row, y in zip(rows, data, strict=True):
        state = state.condition(stx.dense(row[None]), y, noise=1.0)
        means.append(state.mean())
    return xp.stack(means)


def incremental(xp, covariance, rows, data):
    mean = xp.zeros_like(rows[0])
    means = []
    for row, y in zip(rows, data, strict=True):
        cross = covariance @ row
        gain = cross / (1 + row @ cross)
        mean = mean + gain * (y - row @ mean)
        covariance = covariance - xp.outer(gain, cross)
        means.append(mean)
    return xp.stack(means)


def rebuild(xp, covariance, rows, data):
    means = []
    for end in range(1, len(data) + 1):
        cross = covariance @ rows[:end].T
        noise = xp.diag(xp.ones_like(data[:end, 0]))
        weights = xp.linalg.solve(rows[:end] @ cross + noise, data[:end])
        means.append((cross @ weights)[:, 0])
    return xp.stack(means)


CASES = {
    "product": (noisy, pcg),
    "sum": (kronecker_sum, spectral),
    "filter": (kalman, sequential, associative),
    "stream": (online, incremental, rebuild),
}


def loc(function):
    lines = inspect.getsource(inspect.unwrap(function)).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("def "))
    return sum(bool(s.strip()) and not s.lstrip().startswith("#") for s in lines[start + 1 :])


def inputs(case, small=False):
    rng = np.random.default_rng(165)
    normal = rng.standard_normal
    n = 4 if small else 32

    def spd():
        factor = normal((n, n))
        return np.eye(n) + factor @ factor.T / n

    if case == "product":
        u = normal((n * n, 3 if small else 8)) / n
        return spd(), spd(), np.full(n * n, 0.5), u, normal(n * n)
    if case == "sum":
        return spd(), spd(), normal(n * n)
    if case == "filter":
        return tuple(np.array([[v]]) for v in (0.9, 0.2, 1.1, 0.5)) + (
            normal((7 if small else 64, 1)),
        )
    steps = 3 if small else 8
    return spd(), normal((steps, n)), normal((steps, 1))


def reference(case, args, xp=np):
    if case == "filter":
        return sequential(xp, *args)
    if case == "stream":
        return rebuild(xp, *args)
    a, b, *rest, rhs = args
    if case == "product":
        d, u = rest
        matrix = xp.kron(a, b) + xp.diag(d) + u @ u.T
    else:
        eye = xp.diag(xp.ones_like(a[0]))
        matrix = xp.kron(a, eye) + xp.kron(eye, b)
    return xp.linalg.solve(matrix, rhs), xp.linalg.slogdet(matrix)[1]


def bind(method, xp):
    return method if method in (noisy, kronecker_sum, kalman) else partial(method, xp)


def measure(mode, case, index):
    method = CASES[case][index]
    host = inputs(case)
    if mode == "jax":
        xp = jnp
        jax.config.update("jax_enable_x64", True)
        device = jax.devices()[0]
        if device.platform != "gpu":
            raise RuntimeError(device)
        args = tuple(jax.device_put(x) for x in host)
        sync = jax.block_until_ready
        gpu = device.device_kind
        version = jax.__version__
    else:
        import torch as xp

        gpu = xp.cuda.get_device_name()
        version = xp.__version__
        args = tuple(xp.asarray(x, device="cuda") for x in host)

        def sync(_):
            xp.cuda.synchronize()

    fn = bind(method, xp)
    sync(args)
    start = time.perf_counter()
    if mode == "jax":
        fn = jax.jit(fn)
    elif mode == "inductor":
        fn = xp.compile(fn, backend="inductor", fullgraph=True)
    try:
        output = fn(*args)
        sync(output)
    except Exception as exc:
        if mode != "inductor":
            raise
        return dict(
            case=case,
            index=index,
            mode=mode,
            failure=str(exc)[:400],
            attempted_ms=1000 * (time.perf_counter() - start),
        )
    cold = 1000 * (time.perf_counter() - start)
    del output
    if mode != "jax":
        xp.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(15):
        start = time.perf_counter()
        sync(fn(*args))
        samples.append(1000 * (time.perf_counter() - start))
    peak = (
        device.memory_stats()["peak_bytes_in_use"]
        if mode == "jax"
        else xp.cuda.max_memory_allocated()
    )
    actual = fn(*args)
    expected = reference(case, args, xp)
    errors = []
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        value = np.asarray(x if mode == "jax" else x.cpu())
        y = np.asarray(y if mode == "jax" else y.cpu())
        errors.append(float(np.linalg.norm(value - y) / np.linalg.norm(y)))
    return dict(
        case=case,
        index=index,
        mode=mode,
        gpu=gpu,
        version=version,
        loc=loc(method),
        first_ms=cold,
        warm_ms=statistics.median(samples),
        peak_mib=peak / 2**20,
        errors=errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("jax", "inductor", "eager"))
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("index", type=int, nargs="?")
    options = parser.parse_args()
    if options.index is not None:
        row = measure(options.mode, options.case, options.index)
        print(json.dumps(row, allow_nan=False), flush=True)
        return
    for case, methods in CASES.items():
        if options.case and case != options.case:
            continue
        for index in range(len(methods)):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.gpu_strong_baselines",
                    options.mode,
                    case,
                    str(index),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
