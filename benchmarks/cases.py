"""The benchmark cases: one structure each, with its dense counterpart.

A case is generic and synthetic: random positive definite factors from a seeded
generator, never data from an application. `n` is the side of the whole operator;
a case chooses the sizes of its parts so that the product of their sides is `n`.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isqrt
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from array_api_compat import array_namespace

import structax as stx

Array = Any
GAUSS_NEWTON_SIZES = (500, 1000, 2000)


@dataclass(frozen=True)
class Built:
    """What a case builds at one size.

    `structured(arrays)` returns the Structax answers' values and `dense(arrays)` the
    same quantities from the formed matrix with `jnp.linalg`, both as tuples of
    arrays, both pure functions of `arrays` so that they can be jitted. `dense` is None
    when the formed matrix would not fit. `queries` are the Structax queries, for
    `plan`, `cost` and `explain`. `limits` are used both to plan and to run them."""

    arrays: tuple[Array, ...]
    structured: Callable[..., tuple[Array, ...]]
    dense: Callable[..., tuple[Array, ...]] | None
    queries: Any
    limits: stx.Limits = stx.Limits()


@dataclass(frozen=True)
class Case:
    """A named structure and the quantities asked of it."""

    name: str
    build: Callable[[int, np.random.Generator], Built]


def _sides(n, *, min_ratio=1):
    side = next(i for i in range(max(1, isqrt(n // min_ratio)), 0, -1) if n % i == 0)
    return side, n // side


def _spd(rng, n, count=()):
    x = rng.standard_normal((*count, n, n))
    return np.eye(n) + (x @ x.swapaxes(-1, -2)) / n


def _built(arrays, queries, dense, *, limits=stx.Limits()):
    arrays = tuple(jnp.asarray(x) for x in arrays)

    def structured(*values, verify_residuals=True):
        return stx.compute(queries(*values), verify_residuals=verify_residuals, limits=limits)

    return Built(arrays, structured, dense, queries(*arrays), limits)


def _positive(matrix):
    return stx.dense(matrix, stx.positive_definite)


def _term(a, b):
    return stx.kron(_positive(a), _positive(b))


def _solve_logdet(matrix, rhs):
    lower = jnp.linalg.cholesky(matrix)
    return jsl.cho_solve((lower, True), rhs), 2 * jnp.log(jnp.diag(lower)).sum()


def kronecker_sum(n: int, rng: np.random.Generator) -> Built:
    """solve and logdet of A ⊗ B + C ⊗ D, positive definite, the quick-start operator."""
    m, p = _sides(n)
    arrays = (*(_spd(rng, k) for k in (m, p, m, p)), rng.standard_normal(n))

    def queries(a, b, c, d, rhs):
        operator = _term(a, b) + _term(c, d)
        return stx.solve(operator, rhs), stx.logdet(operator)

    def dense(a, b, c, d, rhs):
        return _solve_logdet(jnp.kron(a, b) + jnp.kron(c, d), rhs)

    return _built(arrays, queries, dense)


def circulant_banded(n: int, rng: np.random.Generator) -> Built:
    """Solve and log determinant of two circulant ⊗ tridiagonal terms, separated on the
    DFT axis."""
    modes, block_size = _sides(n, min_ratio=2)
    unit = np.zeros(modes)
    unit[0] = 1
    neighbors = np.roll(unit, 1) + np.roll(unit, -1)
    offsets = (0,) if block_size == 1 else (-1, 0, 1)
    arrays = (
        3 * unit - 0.5 * neighbors,
        2 * unit + 0.25 * neighbors,
        2 + rng.random(block_size),
        rng.uniform(-0.4, 0.4, block_size - 1),
        2 + rng.random(block_size),
        rng.uniform(-0.4, 0.4, block_size - 1),
        rng.standard_normal(n),
    )

    def queries(c1, c2, d1, o1, d2, o2, rhs):
        def band(d, o):
            bands = tuple(d if k == 0 else o for k in offsets)
            return stx.banded(bands, offsets, stx.positive_definite)

        operator = stx.kron(stx.circulant(c1, stx.positive_definite), band(d1, o1)) + stx.kron(
            stx.circulant(c2, stx.positive_semidefinite), band(d2, o2)
        )
        return stx.solve(operator, rhs), stx.logdet(operator)

    def dense(c1, c2, d1, o1, d2, o2, rhs):
        i = jnp.arange(modes)
        indices = (i[:, None] - i) % modes
        b1 = jnp.diag(d1) + jnp.diag(o1, 1) + jnp.diag(o1, -1)
        b2 = jnp.diag(d2) + jnp.diag(o2, 1) + jnp.diag(o2, -1)
        return _solve_logdet(jnp.kron(c1[indices], b1) + jnp.kron(c2[indices], b2), rhs)

    return _built(arrays, queries, dense)


def three_kronecker_terms(n: int, rng: np.random.Generator) -> Built:
    """solve of A ⊗ B + C ⊗ D + E ⊗ F by preconditioned CG, which has no direct method."""
    m, p = _sides(n)
    arrays = (*(_spd(rng, k) for k in (m, p) * 3), rng.standard_normal(n))

    def queries(a, b, c, d, e, f, rhs):
        operator = _term(a, b) + _term(c, d) + _term(e, f)
        return (stx.solve(operator, rhs, method=stx.methods.CG(rtol=1e-10, max_iterations=40)),)

    def dense(a, b, c, d, e, f, rhs):
        matrix = jnp.kron(a, b) + jnp.kron(c, d) + jnp.kron(e, f)
        return (jsl.solve(matrix, rhs, assume_a="pos"),)

    return _built(arrays, queries, dense)


def toeplitz_solve(n: int, rng: np.random.Generator) -> Built:
    """solve and logdet of a positive definite Toeplitz matrix."""

    def queries(col, rhs):
        operator = stx.toeplitz(col, stx.positive_definite)
        return stx.solve(operator, rhs), stx.logdet(operator)

    def dense(col, rhs):
        i = jnp.arange(n)
        return _solve_logdet(col[jnp.abs(i[:, None] - i)], rhs)

    return _built((0.6 ** np.arange(n), rng.standard_normal(n)), queries, dense)


def circulant_solve(n: int, rng: np.random.Generator) -> Built:
    """solve with a positive definite real circulant: the fastest solve, so the share
    of its backward-error check is the largest."""

    def queries(col, rhs):
        return (stx.solve(stx.circulant(col, stx.positive_definite), rhs),)

    def dense(col, rhs):
        i = jnp.arange(n)
        matrix = col[(i[:, None] - i) % n]
        return (jsl.solve(matrix, rhs, assume_a="pos"),)

    i = np.arange(n)
    column = 0.25 ** np.minimum(i, n - i)
    return _built((column, rng.standard_normal(n)), queries, dense)


def banded_solve(n: int, rng: np.random.Generator) -> Built:
    """solve of a banded matrix of bandwidth five."""
    width = min(2, n - 1)
    offsets = tuple(range(-width, width + 1))
    arrays = (
        2 + rng.random(n),
        *(0.1 * rng.uniform(-1, 1, n - k) for k in range(1, width + 1)),
        rng.standard_normal(n),
    )

    def queries(*values):
        bands = [values[abs(k)] for k in offsets]
        return (stx.solve(stx.banded(bands, offsets, stx.positive_definite), values[-1]),)

    def dense(*values):
        matrix = sum(jnp.diag(values[abs(k)], k=k) for k in offsets)
        return (jsl.solve(matrix, values[-1], assume_a="pos"),)

    return _built(arrays, queries, dense)


def sparse_laplacian(n: int, rng: np.random.Generator) -> Built:
    """Conjugate gradients on a five-point Dirichlet Laplacian plus the identity, stored by
    coordinates."""

    height, width = _sides(n)
    grid = np.arange(n, dtype=np.int32).reshape(height, width)
    diagonal = grid.ravel()
    left = grid[:, :-1].ravel()
    top = grid[:-1, :].ravel()
    right = left + 1
    bottom = top + width
    rows = np.concatenate((diagonal, left, right, top, bottom))
    cols = np.concatenate((diagonal, right, left, bottom, top))
    values = np.full(rows.shape, -1.0)
    values[:n] = 4.0
    method = stx.methods.CG(rtol=1e-8, max_iterations=100)

    def queries(values, rows, cols, rhs):
        laplacian = stx.sparse(values, rows, cols, (n, n), stx.positive_semidefinite)
        return (stx.solve(laplacian + stx.identity(n), rhs, method=method),)

    def dense(values, rows, cols, rhs):
        matrix = jnp.zeros((n, n), dtype=values.dtype).at[rows, cols].add(values)
        matrix = matrix.at[jnp.diag_indices(n)].add(1)
        return (jsl.solve(matrix, rhs, assume_a="pos"),)

    arrays = (values, rows, cols, rng.standard_normal(n))
    return _built(arrays, queries, dense, limits=stx.Limits(max_dense_entries=0))


def lowrank_update(n: int, rng: np.random.Generator) -> Built:
    """solve and logdet of a diagonal plus a rank-twenty update, by Woodbury."""

    def queries(d, u, rhs):
        operator = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        return stx.solve(operator, rhs), stx.logdet(operator)

    def dense(d, u, rhs):
        return _solve_logdet(jnp.diag(d) + u @ u.T, rhs)

    arrays = (
        1 + rng.random(n),
        rng.standard_normal((n, min(n, 20))) / np.sqrt(n),
        rng.standard_normal(n),
    )
    return _built(arrays, queries, dense)


def selection_gram(n: int, rng: np.random.Generator) -> Built:
    """Solve and log determinant of a damped weighted Gram from five picks per coordinate
    on average, with a rank-eight update."""
    picks = 5 * n
    rank = min(n, 8)
    damping = 0.5
    arrays = (
        rng.integers(n, size=picks, dtype=np.int32),
        rng.uniform(1, 2, size=picks),
        rng.standard_normal((n, rank)) / np.sqrt(n),
        rng.standard_normal(n),
    )

    def queries(indices, weights, u, rhs):
        selection = stx.selection(indices, n)
        gram = selection.H @ stx.diag(weights, stx.positive_definite) @ selection
        operator = gram + damping * stx.identity(n) + stx.low_rank(u)
        return stx.solve(operator, rhs), stx.logdet(operator)

    def dense(indices, weights, u, rhs):
        matrix = (u @ u.T).at[indices, indices].add(weights)
        return _solve_logdet(matrix.at[jnp.diag_indices(n)].add(damping), rhs)

    return _built(arrays, queries, dense, limits=stx.Limits(max_dense_entries=rank**2))


def block_stack(n: int, rng: np.random.Generator) -> Built:
    """solve and logdet of a direct sum of many small positive definite blocks."""
    side = next(i for i in range(min(n, 8), 0, -1) if n % i == 0)
    blocks = _spd(rng, side, (n // side,))

    def queries(values, rhs):
        operator = stx.structures.mapped_direct_sum(_positive, values)
        return stx.solve(operator, rhs), stx.logdet(operator)

    def dense(values, rhs):
        i = jnp.arange(n)
        row = i[:, None]
        matrix = jnp.where(row // side == i // side, values[row // side, row % side, i % side], 0)
        return _solve_logdet(matrix, rhs)

    return _built((blocks, rng.standard_normal(n)), queries, dense)


def _diagonal_rank_one(x, diagonal, u):
    shape = (len(u),) + (1,) * (x.ndim - 1)
    return diagonal.reshape(shape) * x + u.reshape(shape) * (u @ x)


def _key(rng):
    return jax.random.key(int(rng.integers(2**32)))


def estimators(n: int, rng: np.random.Generator) -> Built:
    """Hutchinson trace and SLQ log determinant of a map known by its action."""

    def queries(d, u, key):
        operator = stx.linear(
            _diagonal_rank_one, (n, n), np.float64, stx.positive_definite, inputs=(d, u)
        )
        return (
            stx.trace(operator, method=stx.methods.Hutchinson(num_probes=16), key=key),
            stx.logdet(
                operator, method=stx.methods.SLQ(num_probes=16, num_steps=min(n, 12)), key=key
            ),
        )

    def dense(d, u, key):
        matrix = jnp.diag(d) + jnp.outer(u, u)
        lower = jnp.linalg.cholesky(matrix)
        return jnp.trace(matrix), 2 * jnp.log(jnp.diag(lower)).sum()

    return _built(
        (1 + rng.random(n), rng.standard_normal(n) / np.sqrt(n), _key(rng)), queries, dense
    )


def kronecker_sample(n: int, rng: np.random.Generator) -> Built:
    """A thousand samples from N(0, A ⊗ B)."""
    m, p = _sides(n)

    def queries(a, b, key):
        return (stx.sample(_term(a, b), key, num_samples=1000),)

    def dense(a, b, key):
        draws = jax.random.normal(key, (n, 1000), dtype=a.dtype)
        return (jnp.linalg.cholesky(jnp.kron(a, b)) @ draws,)

    return _built((_spd(rng, m), _spd(rng, p), _key(rng)), queries, dense)


def diagonal_low_rank_sample(n: int, rng: np.random.Generator) -> Built:
    """One Gaussian draw from a positive diagonal plus a rank-eight update."""

    def queries(d, u, key):
        covariance = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        return (stx.sample(covariance, key),)

    def dense(d, u, key):
        lower = jnp.linalg.cholesky(jnp.diag(d) + u @ u.T)
        return (lower @ jax.random.normal(key, (n,), dtype=d.dtype),)

    arrays = (1 + rng.random(n), rng.standard_normal((n, min(n, 8))) / np.sqrt(n), _key(rng))
    return _built(arrays, queries, dense, limits=stx.Limits(max_dense_entries=0))


def _residual(theta, design, targets):
    return array_namespace(theta).tanh(design @ theta) - targets


def gauss_newton(n: int, rng: np.random.Generator) -> Built:
    """One damped Gauss–Newton step for tanh(X θ) − y with a dense 5n × n design X: CG on
    Jᵀ J + λ I through Jacobian products, against forming J with jacfwd and factoring."""
    if n > max(GAUSS_NEWTON_SIZES):
        raise ValueError(f"gauss_newton supports at most {max(GAUSS_NEWTON_SIZES)} parameters")
    m = 5 * n
    design = rng.standard_normal((m, n))
    design /= np.sqrt(n)
    arrays = (0.1 * rng.standard_normal(n), design, rng.standard_normal(m))
    damping = 0.5
    method = stx.methods.CG(rtol=1e-12, max_iterations=100, preconditioner=None)

    def queries(theta, design, targets):
        jacobian = stx.jacobian(_residual, theta, design, targets)
        gram = stx.assume(jacobian.H @ jacobian + damping * stx.identity(n), stx.positive_definite)
        rhs = jacobian.H.matvec(-_residual(theta, design, targets))
        return (stx.solve(gram, rhs, method=method),)

    def dense(theta, design, targets):
        jacobian = jax.jacfwd(_residual)(theta, design, targets)
        gram = jacobian.T @ jacobian + damping * jnp.eye(n, dtype=theta.dtype)
        rhs = jacobian.T @ -_residual(theta, design, targets)
        return (jsl.solve(gram, rhs, assume_a="pos"),)

    return _built(arrays, queries, dense, limits=stx.Limits(max_dense_entries=0))


def gradient(n: int, rng: np.random.Generator) -> Built:
    """The gradient of a Gaussian negative log likelihood with covariance A ⊗ B + t C ⊗ D,
    with respect to t and A."""
    m, p = _sides(n)
    arrays = (np.array(0.75), *(_spd(rng, k) for k in (m, p, m, p)), rng.standard_normal(n))

    def queries(t, a, b, c, d, rhs):
        operator = _term(a, b) + _term(t * c, d)
        return stx.quadratic_form(stx.inv(operator), rhs), stx.logdet(operator)

    def dense_loss(t, a, b, c, d, rhs):
        matrix = jnp.kron(a, b) + t * jnp.kron(c, d)
        solution, logdet = _solve_logdet(matrix, rhs)
        return (rhs @ solution + logdet) / 2

    built = _built(arrays, queries, jax.grad(dense_loss, argnums=(0, 1)))

    def loss(*values, verify_residuals):
        quadratic, logdet = built.structured(*values, verify_residuals=verify_residuals)
        return (quadratic + logdet) / 2

    def structured(*values, verify_residuals=True):
        if type(values[0]).__module__.startswith("torch"):
            import torch

            return torch.func.grad(loss, argnums=(0, 1))(*values, verify_residuals=verify_residuals)
        return jax.grad(loss, argnums=(0, 1))(*values, verify_residuals=verify_residuals)

    return replace(built, structured=structured)


def woodbury_nll_grad(n: int, rng: np.random.Generator) -> Built:
    """Gradient in d and U of (yᵀ(D + U Uᵀ)⁻¹y + logdet(D + U Uᵀ)) / 2."""
    rank = min(8, max(1, n // 4))
    arrays = (1 + rng.random(n), rng.normal(size=(n, rank)) / n**0.5, rng.normal(size=n))

    def queries(d, u, y):
        basis = stx.dense(u)
        operator = stx.diag(d, stx.positive_definite) + basis @ basis.H
        return stx.quadratic_form(stx.inv(operator), y), stx.logdet(operator)

    def dense_loss(d, u, y):
        matrix = jnp.diag(d) + u @ u.T
        solution, determinant = _solve_logdet(matrix, y)
        return (y @ solution + determinant) / 2

    built = _built(arrays, queries, jax.grad(dense_loss, argnums=(0, 1)))

    def loss(*values, verify_residuals):
        quadratic, determinant = built.structured(*values, verify_residuals=verify_residuals)
        return (quadratic + determinant) / 2

    def structured(*values, verify_residuals=True):
        if type(values[0]).__module__.startswith("torch"):
            import torch

            return torch.func.grad(loss, argnums=(0, 1))(*values, verify_residuals=verify_residuals)
        return jax.grad(loss, argnums=(0, 1))(*values, verify_residuals=verify_residuals)

    return replace(built, structured=structured)


CASES = tuple(
    Case(build.__name__, build)
    for build in (
        kronecker_sum,
        circulant_banded,
        three_kronecker_terms,
        toeplitz_solve,
        circulant_solve,
        banded_solve,
        sparse_laplacian,
        lowrank_update,
        selection_gram,
        block_stack,
        estimators,
        kronecker_sample,
        diagonal_low_rank_sample,
        gradient,
        woodbury_nll_grad,
        gauss_newton,
    )
)
