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


@stx.compute(limits=stx.Limits(max_dense_entries=16**2))
def noisy(a, b, d, u, rhs):
    product = stx.kron(stx.dense(a, PD), stx.dense(b, PD))
    matrix = product + stx.positive_scalar(d) * stx.identity(rhs.shape[0]) + stx.low_rank(u)
    return stx.solve(matrix, rhs), stx.logdet(matrix)


def pcg(xp, a, b, d, u, rhs, probes):
    lam, left = xp.linalg.eigh(a)
    mu, right = xp.linalg.eigh(b)
    spectrum = lam[:, None] * mu + d

    def precondition(v):
        projected = left.T @ v.reshape(a.shape) @ right
        return (left @ (projected / spectrum) @ right.T).reshape(-1)

    def action(v):
        product = a @ v.reshape(-1, *a.shape) @ b
        return product.reshape(v.shape) + d * v + (v @ u) @ u.T

    x = xp.zeros_like(rhs)
    residual = rhs
    direction = precondition(residual)
    energy = residual @ direction
    for _ in range(u.shape[1] + 1):
        applied = action(direction)
        step = energy / (direction @ applied)
        x = x + step * direction
        residual = residual - step * applied
        z = precondition(residual)
        updated = residual @ z
        direction = z + (updated / energy) * direction
        energy = updated

    # Batched Lanczos quadrature with Rademacher probes.
    n = rhs.shape[0]
    current = probes / n**0.5
    previous = xp.zeros_like(current)
    diagonal, off = [], []
    for _ in range(min(20, n)):
        v = action(current) - previous
        alpha = (v * current).sum(1)
        v = v - alpha[:, None] * current
        beta = xp.linalg.vector_norm(v, axis=1)
        diagonal.append(alpha)
        off.append(beta)
        previous, current = beta[:, None] * current, v / beta[:, None]

    diag = xp.stack(diagonal, 1)
    eye = xp.diag(xp.ones_like(diag[0]))
    upper = xp.diag(xp.ones_like(diag[0, 1:]), 1)
    bands = xp.stack(off, 1)[:, :, None] * upper
    tri = diag[:, :, None] * eye + bands + bands.swapaxes(1, 2)
    values, vectors = xp.linalg.eigh(tri)
    return x, n * (vectors[:, 0] ** 2 * xp.log(values)).sum(1).mean()


@stx.compute(limits=stx.Limits(max_dense_entries=0))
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
    return model.filter(y, parallel=True).means


def sequential(xp, f, q, h, r, y):
    def step(state, observation):
        mean, covariance = state
        cross = covariance @ h.T
        gain = cross / (h @ cross + r)
        mean = mean + gain @ (observation - h @ mean)
        covariance = covariance - gain @ cross.T
        return (f @ mean, f @ covariance @ f.T + q), mean

    state = (xp.zeros_like(f[0]), xp.diag(xp.ones_like(f[0])))
    if xp is jnp:
        return jax.lax.scan(step, state, y)[1]
    means = []
    for observation in y:
        state, mean = step(state, observation)
        means.append(mean)
    return xp.stack(means)


def associative(xp, f, q, h, r, y):
    # Särkkä and García-Fernández filtering elements, scalar observations.
    eye = xp.diag(xp.ones_like(f[0]))
    ones = xp.ones_like(y[:, :, None])
    first = xp.concatenate((ones[:1], ones[1:] * 0))
    transition = (1 - first) * f
    noise = (1 - first) * q + first * eye
    projected = h @ transition
    innovation = h @ noise @ h.T + r
    gain = noise @ h.T / innovation
    update = eye - gain @ h
    weighted = projected.swapaxes(-1, -2) / innovation
    obs = y[:, :, None]
    elements = (
        update @ transition,
        gain * obs,
        update @ noise,
        weighted * obs,
        weighted @ projected,
    )

    def compose(left, right):
        a, b, c, eta, j = left
        g, z, p, e, k = right
        inverse = xp.linalg.inv(eye + c @ k)
        forward = g @ inverse
        backward = (inverse @ a).swapaxes(-1, -2)
        return (
            forward @ a,
            forward @ (b + c @ e) + z,
            forward @ c @ g.swapaxes(-1, -2) + p,
            backward @ (e - k @ b) + eta,
            backward @ k @ a + j,
        )

    if xp is jnp:
        elements = jax.lax.associative_scan(compose, elements)
    else:
        stride = 1
        while stride < len(y):
            left = tuple(v[:-stride] for v in elements)
            right = tuple(v[stride:] for v in elements)
            merged = compose(left, right)
            elements = tuple(xp.cat((v[:stride], w)) for v, w in zip(elements, merged, strict=True))
            stride *= 2
    return elements[1][:, :, 0]


def online(xp, covariance, rows, data):
    def step(state, pair):
        row, y = pair
        state = state.condition(stx.dense(row[None]), y, noise=1.0)
        return state, state.mean()

    state = Gaussian.from_covariance(stx.dense(covariance, PD)).online()
    if xp is jnp:
        return jax.lax.scan(step, state, (rows, data))[1]
    means = []
    for pair in zip(rows, data, strict=True):
        state, mean = step(state, pair)
        means.append(mean)
    return xp.stack(means)


def incremental(xp, covariance, rows, data):
    # Right-multiply the covariance root by the symmetric inverse
    # square root of I + w w.T using its one non-unit eigenvalue.
    def step(state, pair):
        mean, root = state
        row, y = pair
        w = root.T @ row
        cross = root @ w
        scale = xp.sqrt(1 + w @ w)
        mean = mean + cross * ((y - row @ mean) / scale**2)
        root = root - xp.outer(cross, w) / (scale * (1 + scale))
        return (mean, root), mean

    state = (xp.zeros_like(rows[0]), xp.linalg.cholesky(covariance))
    if xp is jnp:
        return jax.lax.scan(step, state, (rows, data))[1]
    means = []
    for pair in zip(rows, data, strict=True):
        state, mean = step(state, pair)
        means.append(mean)
    return xp.stack(means)


def rebuild(xp, covariance, rows, data):
    def posterior(design, observations):
        cross = covariance @ design.T
        noise = xp.diag(xp.ones_like(observations[:, 0]))
        weights = xp.linalg.solve(design @ cross + noise, observations)
        return (cross @ weights)[:, 0]

    if xp is jnp:
        times = xp.arange(len(data))

        def step(_, end):
            design = xp.where(times[:, None] <= end, rows, 0.0)
            return None, posterior(design, data)

        return jax.lax.scan(step, None, times)[1]
    means = [posterior(rows[:end], data[:end]) for end in range(1, len(data) + 1)]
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
    n = 4 if small else (256 if case == "stream" else 128)

    def spd():
        factor = normal((n, n))
        return np.eye(n) + factor @ factor.T / n

    if case == "product":
        u = normal((n * n, 3 if small else 16)) / n
        return spd(), spd(), np.array(0.5), u, normal(n * n)
    if case == "sum":
        return spd(), spd(), normal(n * n)
    if case == "filter":
        f = 0.85 * np.eye(4) + np.diag([0.1, 0.1, 0.1], 1)
        h = np.array([[1.0, 0.5, -0.5, 0.25]])
        return f, 0.2 * np.eye(4), h, np.array([[0.5]]), normal((7 if small else 16384, 1))
    steps = 3 if small else 128
    return spd(), normal((steps, n)) / n**0.5, normal((steps, 1))


def reference(case, args, xp=np):
    if case == "filter":
        return sequential(xp, *args)
    if case == "stream":
        return rebuild(xp, *args)
    a, b, *rest, rhs = args
    eye = np.eye(len(a))
    if case == "product":
        d, u = rest
        matrix = np.kron(a, b) + d * np.eye(len(rhs)) + u @ u.T
    else:
        matrix = np.kron(a, eye) + np.kron(eye, b)
    return np.linalg.solve(matrix, rhs), np.linalg.slogdet(matrix)[1]


def accuracy(case, args, actual, xp):
    if case in ("filter", "stream"):
        expected = reference(case, args, xp)
        return [float(xp.linalg.norm(actual - expected) / xp.linalg.norm(expected))]
    a, b, *rest, rhs = args
    x, logdet = actual
    grid = x.reshape(a.shape)
    if case == "product":
        d, u = rest
        applied = (a @ grid @ b).reshape(-1) + d * x + u @ (u.T @ x)
        # Independent determinant lemma reference in the shifted eigenbasis.
        lam, left = xp.linalg.eigh(a)
        mu, right = xp.linalg.eigh(b)
        spectrum = lam[:, None] * mu + d
        columns = u.T.reshape(-1, *a.shape)
        scaled = (left.T @ columns @ right) / xp.sqrt(spectrum)
        factors = scaled.reshape(u.shape[1], -1)
        gram = factors @ factors.T
        correction = xp.linalg.slogdet(gram + xp.diag(xp.ones_like(gram[0])))[1]
        exact = xp.log(spectrum).sum() + correction
    else:
        applied = (a @ grid + grid @ b).reshape(-1)
        exact = xp.log(xp.linalg.eigvalsh(a)[:, None] + xp.linalg.eigvalsh(b)).sum()
    return [
        float(xp.linalg.norm(applied - rhs) / xp.linalg.norm(rhs)),
        float(abs(logdet / exact - 1)),
    ]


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
    if method is pcg:
        rng = np.random.default_rng(166)
        probes = rng.choice([-1.0, 1.0], size=(32, len(host[-1])))
        args += (xp.asarray(probes) if mode == "jax" else xp.asarray(probes, device="cuda"),)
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
    errors = accuracy(case, args[: len(host)], actual, xp)
    if method is pcg:
        _, exact = noisy(*args[:-1])
        errors[1] = float(abs(actual[1] / exact - 1))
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
    parser.add_argument("--mode", required=True, choices=("jax", "inductor", "eager"))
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
                    "--mode",
                    options.mode,
                    case,
                    str(index),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
