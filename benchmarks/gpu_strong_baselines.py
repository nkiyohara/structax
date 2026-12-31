"""Synchronized CUDA comparisons. Run each method in a fresh process."""

import argparse
import ast
import inspect
import json
import math
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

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


def woodbury(a, b, d, u, rhs, *, xp=jnp, cho_solve=jax.scipy.linalg.cho_solve):
    lam, left = xp.linalg.eigh(a)
    mu, right = xp.linalg.eigh(b)
    spectrum = lam[:, None] * mu + d
    columns = xp.concatenate((rhs[None], u.T)).reshape(-1, *a.shape)
    projected = (left.T @ columns @ right) / spectrum
    solved = (left @ projected @ right.T).reshape(len(columns), -1)
    base, update = solved[0], solved[1:].T
    core = xp.diag(xp.ones_like(u[0])) + u.T @ update
    root = xp.linalg.cholesky(core)
    weights = cho_solve((root, True), u.T @ base)
    logdet = xp.log(spectrum).sum() + 2 * xp.log(root.diagonal()).sum()
    return base - update @ weights, logdet


def pcg(a, b, d, u, rhs, probes, *, xp=jnp):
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


def spectral(a, b, rhs, *, xp=jnp):
    lam, left = xp.linalg.eigh(a)
    mu, right = xp.linalg.eigh(b)
    spectrum = lam[:, None] + mu
    projected = left.T @ rhs.reshape(a.shape) @ right
    solution = left @ (projected / spectrum) @ right.T
    return solution.reshape(-1), xp.log(spectrum).sum()


def gp_grad(d, u, rhs, *, verify_residuals=True, value_and_grad=jax.value_and_grad):
    def loss(d, u):
        matrix = stx.diag(d, PD) + stx.low_rank(u)
        solution, logdet = stx.compute(
            (stx.solve(matrix, rhs), stx.logdet(matrix)),
            limits=stx.Limits(max_dense_entries=u.shape[1] ** 2),
            verify_residuals=verify_residuals,
        )
        return 0.5 * ((rhs * solution).sum() + logdet)

    return value_and_grad(loss, argnums=(0, 1))(d, u)


def gp_woodbury_grad(
    d,
    u,
    rhs,
    *,
    xp=jnp,
    cho_solve=jax.scipy.linalg.cho_solve,
    value_and_grad=jax.value_and_grad,
):
    def loss(d, u):
        inv_d = 1.0 / d
        base = inv_d * rhs
        update = inv_d[:, None] * u
        core = xp.diag(xp.ones_like(u[0])) + u.T @ update
        root = xp.linalg.cholesky(core)
        weights = cho_solve((root, True), u.T @ base)
        solution = base - update @ weights
        logdet = xp.log(d).sum() + 2 * xp.log(root.diagonal()).sum()
        return 0.5 * ((rhs * solution).sum() + logdet)

    return value_and_grad(loss, argnums=(0, 1))(d, u)


def kalman(f, q, h, r, y, *, verify_residuals=True):
    model = LinearGaussianStateSpace(f, q, h, r, verify_residuals=verify_residuals)
    filtered = model.filter(y, parallel=True)
    return filtered.means, filtered.covariances, filtered.log_likelihood


def sequential(f, q, h, r, y, *, xp=jnp, scan=jax.lax.scan):
    def step(state, observation):
        mean, covariance = state
        cross = covariance @ h.T
        innovation = h @ cross + r
        residual = observation - h @ mean
        gain = cross / innovation
        mean = mean + gain @ residual
        covariance = covariance - gain @ cross.T
        term = -0.5 * (
            xp.log(innovation[0, 0]) + residual[0] ** 2 / innovation[0, 0] + math.log(2 * math.pi)
        )
        return (f @ mean, f @ covariance @ f.T + q), (mean, covariance, term)

    state = (xp.zeros_like(f[0]), xp.diag(xp.ones_like(f[0])))
    means, covariances, terms = scan(step, state, y)[1]
    return means, covariances, xp.sum(terms)


def associative(f, q, h, r, y, *, xp=jnp, scan=jax.lax.associative_scan):
    # Särkkä and García-Fernández filtering elements, scalar observations,
    # returning filtered means, filtered covariances, and marginal log-likelihood.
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

    _, means, covariances, _, _ = scan(compose, elements)
    means = means[:, :, 0]
    pred_means = xp.concatenate((xp.zeros_like(means[:1]), means[:-1] @ f.T))
    pred_covs = xp.concatenate((eye[None], f @ covariances[:-1] @ f.T + q))
    innov_var = (h @ pred_covs @ h.T + r)[:, 0, 0]
    residual = (y - pred_means @ h.T)[:, 0]
    log_lik = -0.5 * xp.sum(xp.log(innov_var) + residual**2 / innov_var + math.log(2 * math.pi))
    return means, covariances, log_lik


def online(covariance, rows, data, *, verify_residuals=True, scan=jax.lax.scan):
    def step(state, pair):
        row, y = pair
        state = state.condition(observation=stx.dense(row[None]), y=y, noise=1.0)
        return state, state.mean()

    prior = Gaussian.from_covariance(stx.dense(covariance, PD), verify_residuals=verify_residuals)
    return scan(step, prior.online(), (rows, data))[1]


def incremental(covariance, rows, data, *, xp=jnp, scan=jax.lax.scan):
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
    return scan(step, state, (rows, data))[1]


def rebuild(covariance, rows, data):
    times = jnp.arange(len(data))

    def step(_, end):
        design = jnp.where(times[:, None] <= end, rows, 0.0)
        cross = covariance @ design.T
        system = design @ cross + jnp.eye(len(data), dtype=data.dtype)
        return None, (cross @ jnp.linalg.solve(system, data))[:, 0]

    return jax.lax.scan(step, None, times)[1]


def loop_scan(step, state, xs, *, xp):
    observations = zip(*xs, strict=True) if isinstance(xs, tuple) else xs
    outputs = []
    for observation in observations:
        state, out = step(state, observation)
        outputs.append(out)
    if isinstance(outputs[0], tuple):
        return state, tuple(xp.stack(col) for col in zip(*outputs, strict=True))
    return state, xp.stack(outputs)


def torch_value_and_grad(fn, *, argnums=(0, 1)):
    import torch

    def wrapped(*args):
        tracked = [
            arg.detach().requires_grad_(True) if idx in argnums else arg
            for idx, arg in enumerate(args)
        ]
        value = fn(*tracked)
        grads = torch.autograd.grad(value, tuple(tracked[idx] for idx in argnums))
        return value.detach(), tuple(g.detach() for g in grads)

    return wrapped


def doubling_scan(compose, elements, *, xp):
    stride = 1
    while stride < len(elements[0]):
        left = tuple(v[:-stride] for v in elements)
        right = tuple(v[stride:] for v in elements)
        merged = compose(left, right)
        elements = tuple(xp.cat((v[:stride], w)) for v, w in zip(elements, merged, strict=True))
        stride *= 2
    return elements


def prefix_rebuild(covariance, rows, data, *, xp):
    means = []
    for end in range(1, len(data) + 1):
        cross = covariance @ rows[:end].T
        noise = xp.diag(xp.ones_like(data[:end, 0]))
        weights = xp.linalg.solve(rows[:end] @ cross + noise, data[:end])
        means.append((cross @ weights)[:, 0])
    return xp.stack(means)


CASES = {
    "product": (noisy, woodbury, pcg),
    "sum": (kronecker_sum, spectral),
    "filter": (kalman, sequential, associative),
    "stream": (online, incremental, rebuild),
    "grad": (gp_grad, gp_woodbury_grad),
}


def _git_commit():
    root = Path(__file__).resolve().parents[1]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def loc(function):
    source = inspect.getsource(inspect.unwrap(function))
    lines = source.splitlines()
    start = ast.parse(source).body[0].body[0].lineno - 1
    return sum(bool(s.strip()) and not s.lstrip().startswith("#") for s in lines[start:])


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
    if case == "grad":
        size = 16 if small else 100_000
        rank = 3 if small else 20
        return rng.uniform(1.0, 2.0, size), normal((size, rank)) / size**0.5, normal(size)
    if case == "sum":
        return spd(), spd(), normal(n * n)
    if case == "filter":
        f = 0.85 * np.eye(4) + np.diag([0.1, 0.1, 0.1], 1)
        h = np.array([[1.0, 0.5, -0.5, 0.25]])
        return f, 0.2 * np.eye(4), h, np.array([[0.5]]), normal((7 if small else 16384, 1))
    steps = 3 if small else 128
    return spd(), normal((steps, n)) / n**0.5, normal((steps, 1))


def _grad_reference(d, u, rhs, *, xp=np):
    """Exact analytical NLL and gradients for K = diag(d) + U U^T."""
    inv_d = 1.0 / d
    base = inv_d * rhs
    update = inv_d[:, None] * u
    core = xp.diag(xp.ones_like(u[0])) + u.T @ update
    root = xp.linalg.cholesky(core)
    if xp is jnp:
        weights = jax.scipy.linalg.cho_solve((root, True), u.T @ base)
        low_factor = jax.scipy.linalg.solve_triangular(root, update.T, lower=True).T
    elif xp is np:
        from scipy.linalg import cho_solve, solve_triangular

        weights = cho_solve((root, True), u.T @ base)
        low_factor = solve_triangular(root, update.T, lower=True).T
    else:
        weights = xp.cholesky_solve((u.T @ base)[:, None], root)[:, 0]
        low_factor = xp.linalg.solve_triangular(root, update.T, upper=False).T
    alpha = base - update @ weights
    logdet = xp.log(d).sum() + 2 * xp.log(root.diagonal()).sum()
    value = 0.5 * ((rhs * alpha).sum() + logdet)

    # K^{-1} = D^{-1} - W W^T, W = D^{-1} U L^{-T}.
    diag_inv = inv_d - (low_factor**2).sum(1)
    grad_d = 0.5 * (diag_inv - alpha**2)
    grad_u = update - low_factor @ (low_factor.T @ u) - alpha[:, None] * (alpha @ u)[None, :]
    return value, (grad_d, grad_u)


def reference(case, args, xp=np):
    if case == "filter":
        return bind(sequential, xp)(*args)
    if case == "grad":
        return _grad_reference(*args, xp=xp)
    if case == "stream":
        if xp is jnp:
            # Solve all prefix systems at once, avoiding a separate compilation per length.
            covariance, rows, data = args
            cross = covariance @ rows.T
            gram = rows @ cross
            mask = jnp.tril(jnp.ones_like(gram))
            systems = gram * mask[:, :, None] * mask[:, None, :] + jnp.eye(len(rows))
            weights = jnp.linalg.solve(systems, mask[:, :, None] * data)
            return weights[:, :, 0] @ cross.T
        return prefix_rebuild(*args, xp=xp)
    a, b, *rest, rhs = args
    eye = np.eye(len(a))
    if case == "product":
        d, u = rest
        matrix = np.kron(a, b) + d * np.eye(len(rhs)) + u @ u.T
    else:
        matrix = np.kron(a, eye) + np.kron(eye, b)
    return np.linalg.solve(matrix, rhs), np.linalg.slogdet(matrix)[1]


def _nan_preserving_max(values):
    items = list(values)
    if any(math.isnan(v) for v in items):
        return float("nan")
    return max(items)


def accuracy(case, args, actual, xp):
    if case == "filter":
        expected = reference(case, args, xp)
        return [
            float(xp.linalg.norm(a - e) / xp.linalg.norm(e))
            for a, e in zip(actual, expected, strict=True)
        ]
    if case == "grad":
        expected_val, expected_grads = _grad_reference(*args, xp=xp)
        actual_val, actual_grads = actual
        val_err = float(abs(actual_val - expected_val) / abs(expected_val))
        grad_errs = [
            float(xp.linalg.norm(a - e) / xp.linalg.norm(e))
            for a, e in zip(actual_grads, expected_grads, strict=True)
        ]
        return [val_err, _nan_preserving_max(grad_errs)]
    if case == "stream":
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


def bind(method, xp, verify_residuals=True):
    if method in (noisy, kronecker_sum):
        return method.with_options(verify_residuals=verify_residuals)
    if method is gp_grad:
        options = {} if xp is jnp else {"value_and_grad": torch_value_and_grad}
        return partial(method, verify_residuals=verify_residuals, **options)
    if method is kalman:
        return partial(method, verify_residuals=verify_residuals)
    if method is online:
        options = {} if xp is jnp else {"scan": partial(loop_scan, xp=xp)}
        return partial(method, verify_residuals=verify_residuals, **options)
    if xp is jnp:
        return method
    if method in (woodbury, gp_woodbury_grad):

        def cho_solve(factor, rhs):
            return xp.cholesky_solve(rhs[:, None], factor[0])[:, 0]

        options = {"xp": xp, "cho_solve": cho_solve}
        if method is gp_woodbury_grad:
            options["value_and_grad"] = torch_value_and_grad
        return partial(method, **options)
    if method is rebuild:
        return partial(prefix_rebuild, xp=xp)
    if method is associative:
        return partial(method, xp=xp, scan=partial(doubling_scan, xp=xp))
    if method in (incremental, sequential):
        return partial(method, xp=xp, scan=partial(loop_scan, xp=xp))
    return partial(method, xp=xp)


def measure(mode, case, index, verify_residuals):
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

    fn = bind(method, xp, verify_residuals)
    metadata = dict(
        case=case,
        index=index,
        method=inspect.unwrap(method).__name__,
        mode=mode,
        verify_residuals=verify_residuals if index == 0 else None,
        gpu=gpu,
        version=version,
        structax_version=stx.__version__,
        commit=_git_commit(),
        loc=loc(method),
    )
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
            **metadata,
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
        **metadata,
        first_ms=cold,
        warm_ms=statistics.median(samples),
        peak_mib=peak / 2**20,
        errors=errors,
    )


def summarize(rows):
    """Combine independent process results without selecting a favorable run."""
    fields = {"warm_ms", "first_ms", "peak_mib", "errors", "failure", "attempted_ms"}
    metadata = {k: v for k, v in rows[0].items() if k not in fields}
    samples = []
    for row in rows:
        if {k: v for k, v in row.items() if k not in fields} != metadata:
            raise ValueError("Cannot aggregate different benchmark configurations")
        samples.append({k: v for k, v in row.items() if k in fields})
    summary = dict(**metadata, processes=len(rows), samples=samples)
    if any("failure" in row for row in rows):
        if not all("failure" in row for row in rows):
            raise RuntimeError("Inconsistent compilation success across processes")
        return dict(
            **summary,
            failure=rows[0]["failure"],
            attempted_ms=statistics.median(row["attempted_ms"] for row in rows),
        )
    errors = zip(*(row["errors"] for row in rows), strict=True)
    return dict(
        **summary,
        warm_ms=statistics.median(row["warm_ms"] for row in rows),
        first_ms=statistics.median(row["first_ms"] for row in rows),
        peak_mib=_nan_preserving_max(row["peak_mib"] for row in rows),
        errors=[_nan_preserving_max(column) for column in errors],
    )


def run_case(mode, case, index, processes, skip):
    """Interleave methods so each sees the device at several points in time."""
    command = [sys.executable, "-m", "benchmarks.gpu_strong_baselines", "--worker", "--mode", mode]
    indices = range(len(CASES[case])) if index is None else [index]
    configurations = []
    for i in indices:
        if not skip:
            configurations.append((str(i),))
        if i == 0 and (skip or index is None):
            configurations.append(("0", "--no-verify-residuals"))
    runs = {args: [] for args in configurations}
    for _ in range(processes):
        for args, rows in runs.items():
            output = subprocess.check_output([*command, case, *args], text=True)
            rows.append(json.loads(output))
    for rows in runs.values():
        print(json.dumps(summarize(rows), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("jax", "inductor", "eager"))
    parser.add_argument("--processes", type=int, default=1, help="Fresh processes per row")
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("index", type=int, nargs="?")
    parser.add_argument("--no-verify-residuals", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.processes < 1:
        parser.error("--processes must be positive")
    if options.index is not None:
        if options.index not in range(len(CASES[options.case])):
            parser.error("Method index outside case")
        if options.no_verify_residuals and options.index != 0:
            parser.error("Only Structax methods accept --no-verify-residuals")
    if options.worker:
        row = measure(options.mode, options.case, options.index, not options.no_verify_residuals)
        print(json.dumps(row, allow_nan=False), flush=True)
        return
    for case in CASES:
        if options.case is None or case == options.case:
            run_case(
                options.mode, case, options.index, options.processes, options.no_verify_residuals
            )


if __name__ == "__main__":
    main()
