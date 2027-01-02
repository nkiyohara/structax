"""Exact comparisons on the seeded float64 inputs of gpu_strong_baselines."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.state_space import LinearGaussianStateSpace

from . import gpu_strong_baselines as base


def tridiagonal(d, e, rhs, *, verify_residuals):
    matrix = stx.banded((e, d, e), (-1, 0, 1), base.PD)
    return stx.compute(
        stx.solve(matrix, rhs),
        limits=stx.Limits(max_dense_entries=0),
        verify_residuals=verify_residuals,
    )


def lineax_solve(d, e, rhs):
    import lineax as lx

    op = lx.TridiagonalLinearOperator(d, e, e)
    return lx.linear_solve(op, rhs, solver=lx.Tridiagonal(), throw=False).value


def guarded_gtsv(d, e, rhs):
    """Probe a sufficient PD test on these inputs. No general fallback or AD contract."""
    lo, hi = jnp.pad(e, (1, 0)), jnp.pad(e, (0, 1))
    x = jax.lax.linalg.tridiagonal_solve(lo, d, hi, rhs[:, None])[:, 0]
    residual = x * d + jnp.roll(x, 1) * lo + jnp.roll(x, -1) * hi - rhs
    valid = jnp.all(d > abs(lo) + abs(hi)) & jnp.all(jnp.isfinite(d))
    valid &= jnp.linalg.norm(residual) < 1e-12 * jnp.linalg.norm(rhs)
    return jnp.where(valid, x, jnp.nan)


@stx.compute
def exponential(a, rhs):
    return stx.apply(stx.expm(stx.dense(a, stx.hermitian)), rhs)


def spectral_exp(a, rhs, *, xp):
    lam, vectors = xp.linalg.eigh(a)
    return vectors @ (xp.exp(lam) * (vectors.T @ rhs))


@stx.compute(limits=stx.Limits(max_dense_entries=20**2))
def logdet(d, u):
    return stx.logdet(stx.diag(d, base.PD) + stx.low_rank(u))


@stx.compute(limits=stx.Limits(max_dense_entries=20**2))
def gp_queries(d, u, rhs):
    matrix = stx.diag(d, base.PD) + stx.low_rank(u)
    return stx.solve(matrix, rhs), stx.logdet(matrix)


def gp_loss(d, u, rhs, *, queries):
    solution, ld = queries(d, u, rhs)
    return 0.5 * (rhs @ solution + ld)


def determinant_lemma(d, u, *, xp):
    core = xp.diag(xp.ones_like(u[0])) + u.T @ (u / d[:, None])
    root = xp.linalg.cholesky(core)
    return xp.log(d).sum() + 2 * xp.log(root.diagonal()).sum()


def gpytorch_terms(d, u, rhs=None):
    import gpytorch
    from linear_operator.operators import DiagLinearOperator, LowRankRootLinearOperator

    # Recreate the operator each call so cached Cholesky factors never cross calls.
    matrix = LowRankRootLinearOperator(u) + DiagLinearOperator(d)
    column = None if rhs is None else rhs[:, None]
    quad, ld = gpytorch.inv_quad_logdet(matrix, inv_quad_rhs=column, logdet=True)
    return ld if rhs is None else 0.5 * (quad + ld)


def serial_filter(f, q, h, r, y, *, verify_residuals):
    model = LinearGaussianStateSpace(f, q, h, r, verify_residuals=verify_residuals)
    result = model.filter(y, parallel=False)
    return result.means, result.covariances, result.log_likelihood


def inputs(case, *, small, torch):
    if case == "tridiagonal":
        rng = np.random.default_rng(165)
        n = 16 if small else 8192
        return rng.uniform(2, 3, n), rng.uniform(-0.4, 0.4, n - 1), rng.normal(size=n)
    if case in ("logdet", "logdet-grad"):
        return base.inputs("grad", small)[:2]
    if case == "expm":
        a, _, _ = base.inputs("sum", small)
        return a, np.random.default_rng(166).normal(size=len(a))
    args = base.inputs(case, small)
    # Bound Python loop unrolling in fullgraph mode. Use the same sizes in eager.
    if torch and not small:
        if case == "filter":
            return *args[:-1], args[-1][:8]
        if case == "stream":
            return args[0], args[1][:4], args[2][:4]
    return args


def _forward(loss, *, argnums):
    # Torch differentiates the compiled scalar with autograd outside Dynamo.
    return loss


def methods(case, xp, *, eager):
    """Map labels to functions. For Torch grad these are the scalar primals."""
    if case == "expm":
        expm = jax.scipy.linalg.expm if xp is jnp else xp.linalg.matrix_exp
        return {
            "structax": exponential,
            "eigh": partial(spectral_exp, xp=xp),
            "dense": lambda a, rhs: expm(a) @ rhs,
        }
    if case == "logdet":
        result = {"structax": logdet, "lemma": partial(determinant_lemma, xp=xp)}
    elif case == "logdet-grad":
        result = {
            "structax": jax.value_and_grad(logdet, (0, 1)),
            "lemma": jax.value_and_grad(partial(determinant_lemma, xp=xp), (0, 1)),
        }
    elif case == "tridiagonal":
        result = {
            "structax": partial(tridiagonal, verify_residuals=True),
            "structax-off": partial(tridiagonal, verify_residuals=False),
            "lineax": lineax_solve,
            "guarded-gtsv": guarded_gtsv,
        }
    elif case == "grad" and xp is not jnp:
        result = {
            "structax": partial(gp_loss, queries=gp_queries),
            "structax-off": partial(
                gp_loss, queries=gp_queries.with_options(verify_residuals=False)
            ),
            "gp_woodbury_grad": partial(
                base.bind(base.gp_woodbury_grad, xp), value_and_grad=_forward
            ),
        }
    else:
        primary, *others = base.CASES[case]
        result = {
            "structax": base.bind(primary, xp),
            "structax-off": base.bind(primary, xp, False),
        }
        if case == "filter":
            result["structax-serial"] = partial(serial_filter, verify_residuals=True)
            result["structax-serial-off"] = partial(serial_filter, verify_residuals=False)
        for method in others:
            if method is not base.pcg:  # Stochastic logdet cannot meet the exact contract.
                result[method.__name__] = base.bind(method, xp)
    if eager and case in ("logdet", "grad"):
        result["gpytorch"] = gpytorch_terms
    return result
