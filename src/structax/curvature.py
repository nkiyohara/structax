"""Structured curvature approximations and exact local Jacobians and metrics.

The builders take supplied factors and use zero damping by default. Array-valued
damping is a nonnegative scalar supplied by the caller. To solve for several
directions with shared work, pass them as columns to `stx.solve(H, rhs)`.
"""

from __future__ import annotations

from math import isfinite, prod
from typing import Any

import numpy as np
from array_api_compat import array_namespace

from . import kernels
from .api.defaults import default_rules
from .backends import arithmetic_dtype, native_backend_of
from .operators import (
    Dense,
    Operator,
    dense,
    diag,
    guard_operator,
    identity_like,
    kron,
    low_rank,
    orthonormal,
)
from .properties import (
    assume,
    hermitian,
    positive_definite,
    positive_semidefinite,
    unitary,
    validate_builder,
)
from .result import Status
from .rules import infer

__all__ = [
    "kfac",
    "factored_kfac",
    "ekfac",
    "gauss_newton",
    "empirical_fisher",
    "softmax_jacobian",
    "softmax_fisher",
    "layer_norm_jacobian",
    "rms_norm_jacobian",
    "dirichlet_fisher",
    "bfgs",
    "bfgs_inverse",
]


def _bfgs_history(s, y, scale, inverse):
    s, y = _array(s), _array(y)
    if s.ndim != 2 or s.shape != y.shape:
        raise ValueError("s and y must have the same (dimension, history) shape")
    if arithmetic_dtype(s).kind != "f" or arithmetic_dtype(y).kind != "f":
        raise TypeError("BFGS histories must be real floating point arrays")
    scale = _nonnegative(scale, "scale")
    xp = array_namespace(s, y)
    # Zero pairs are padding, allowing a fixed-size history under jit. Any other
    # pair must have positive curvature. Invalid data propagate into query status.
    valid = xp.all(xp.isfinite(s)) & xp.all(xp.isfinite(y)) & (scale > 0)
    left, right = s[:, :0], y[:, :0]
    for i in range(s.shape[1]):
        step, change = s[:, i], y[:, i]
        curvature = step @ change
        padding = xp.all(step == 0) & xp.all(change == 0)
        valid = valid & (padding | (curvature > 0))
        denominator = xp.where(padding, 1.0, curvature)
        vector = change if inverse else step
        product = scale * vector + left @ (right.T @ vector)
        if inverse:
            coefficient = (1 + change @ product / denominator) / denominator
            u = xp.stack((step, product), axis=1)
            v = xp.stack((coefficient * step - product / denominator, -step / denominator), axis=1)
        else:
            pivot = step @ product
            valid = valid & (padding | (pivot > 0))
            pivot = xp.where(padding, 1.0, pivot)
            u = xp.stack((product, change), axis=1)
            v = xp.stack((-product / pivot, change / denominator), axis=1)
        left = xp.concat((left, u), axis=1)
        right = xp.concat((right, v), axis=1)
    weight = xp.where(valid, xp.ones_like(xp.sum(s)) * scale, float("nan"))
    base = identity_like(diag(s[:, 0] if s.shape[1] else xp.sum(s, axis=1))) * weight
    return assume(base + low_rank(left, right), hermitian)


def bfgs(s: Any, y: Any, *, scale: Any = 1.0) -> Operator:
    """BFGS Hessian from chronological step and gradient-change columns.

    Start at ``scale * I`` and retain a rank-at-most-``2 * history`` update.
    Construction costs O(n m²), storage and application O(n m); no n-by-n
    array is formed. Keeping only recent columns gives limited-memory BFGS.
    Zero pairs are padding. Other pairs require ``s[:, i] @ y[:, i] > 0``;
    invalid histories yield non-OK, NaN query results. No damping is added.
    """
    return _bfgs_history(s, y, scale, False)


def bfgs_inverse(s: Any, y: Any, *, scale: Any = 1.0) -> Operator:
    """Inverse BFGS as ``scale * I + U V.T``, equivalent to the two-loop action.

    ``scale`` scales the initial inverse Hessian. Thus this is the inverse of
    ``bfgs(s, y, scale=1 / scale)``. The history conventions, complexity and
    invalid-data behavior are those of `bfgs`.
    """
    return _bfgs_history(s, y, scale, True)


def _nonnegative(value, name):
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if type(value) in (int, float):
        if not (isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    elif getattr(value, "shape", None) != () or arithmetic_dtype(value).kind not in "iuf":
        raise TypeError(f"{name} must be a real scalar")
    return value


def _positive_literal(value):
    return type(value) in (int, float) and value > 0


def _guard_nonnegative(operator, value, *, origin):
    if type(value) in (int, float):
        return operator
    valid = kernels.isfinite(value) & (value >= 0)
    status = kernels.astype(
        kernels.where(valid, int(Status.OK), int(Status.VIOLATED)), dtype=np.int32
    )
    return guard_operator(operator, status, origin=origin)


def _shift(a, damping, name="damping"):
    damping = _nonnegative(damping, name)
    if type(damping) in (int, float) and damping == 0:
        return a
    shifted = a + identity_like(a) * damping
    if _positive_literal(damping) and positive_semidefinite in infer(a, default_rules):
        return assume(shifted, positive_definite)
    return _guard_nonnegative(shifted, damping, origin=name)


def _square_factor(factor, name, from_array):
    a = factor if isinstance(factor, Operator) else from_array(factor)
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} must be square, got {a.shape}")
    return a


def _psd_dense(factor):
    return dense(factor, positive_semidefinite)


def kfac(a: Any, g: Any, *, damping: Any = 0.0) -> Operator:
    """Kronecker-factored approximate curvature `A ⊗ G + damping I`.

    Array factors are promised positive semidefinite. Operator factors retain
    their properties. Use stx.assume for additional promises.
    See Martens and Grosse (2015), https://proceedings.mlr.press/v37/martens15.html.

    Examples:
        >>> from structax import curvature
        >>> H = curvature.kfac(np.eye(2), np.diag([1.0, 3.0]), damping=1.0)
        >>> print(stx.compute(stx.solve(H, np.ones(4))))
        [0.5  0.25 0.5  0.25]
    """
    validate_builder((), a=a, g=g, damping=damping)
    a = _square_factor(a, "a", _psd_dense)
    g = _square_factor(g, "g", _psd_dense)
    return _shift(kron(a, g), damping)


def factored_kfac(a: Any, g: Any, *, damping_a: Any = 0.0, damping_g: Any = 0.0) -> Operator:
    """Factored damping `(A + damping_a I) ⊗ (G + damping_g I)`.

    The shifts act on the factors and introduce cross terms when expanded.
    Array factors are promised positive semidefinite.
    """
    validate_builder((), a=a, g=g, damping_a=damping_a, damping_g=damping_g)
    a = _square_factor(a, "a", _psd_dense)
    g = _square_factor(g, "g", _psd_dense)
    return kron(_shift(a, damping_a, "damping_a"), _shift(g, damping_g, "damping_g"))


def _array(value):
    return value if hasattr(value, "shape") else np.asarray(value)


def _unitary_basis(factor, name):
    basis = _square_factor(factor, name, orthonormal)
    if unitary not in infer(basis, default_rules):
        raise ValueError(f"{name} must be unitary")
    if isinstance(basis, Dense):
        return basis.in_orientation(orthonormal(basis.matrix))
    return basis


def ekfac(qa: Any, qg: Any, scale: Any, *, damping: Any = 0.0) -> Operator:
    """Eigenvalue-corrected K-FAC `Q diag(scale + damping) Qᴴ`, with `Q = QA ⊗ QG`.

    Both bases are square and unitary. `scale` contains nonnegative eigenvalues
    as a vector or a matrix flattened in row-major order.
    See George et al. (2018), https://arxiv.org/abs/1806.03884.
    """
    qa = _unitary_basis(qa, "qa")
    qg = _unitary_basis(qg, "qg")
    scale = _array(scale)
    size = qa.shape[0] * qg.shape[0]
    if scale.ndim not in (1, 2) or prod(scale.shape) != size:
        raise ValueError(f"scale must contain {size} eigenvalues in a vector or matrix")
    if arithmetic_dtype(scale).kind not in "iuf":
        raise TypeError("scale must be real")
    damping = _nonnegative(damping, "damping")
    definiteness = positive_definite if _positive_literal(damping) else positive_semidefinite
    basis = kron(qa, qg)
    return _guard_nonnegative(
        basis @ diag(scale.reshape(-1) + damping, definiteness) @ basis.H,
        damping,
        origin="damping",
    )


def gauss_newton(jacobian: Operator, *, weights: Any = None, damping: Any = 0.0) -> Operator:
    """Generalized Gauss–Newton `Jᴴ W J + damping I`, with identity weights by default.

    A weights vector supplies a diagonal with promised nonnegative entries.
    A weights operator retains its properties.
    """
    if weights is None:
        gram = jacobian.H @ jacobian
    else:
        metric = weights if isinstance(weights, Operator) else diag(weights, positive_semidefinite)
        if metric.shape != (jacobian.shape[0],) * 2:
            raise ValueError("weights must act on the output space of the Jacobian")
        gram = jacobian.H @ metric @ jacobian
    return _shift(gram, damping)


def empirical_fisher(grads: Any, *, damping: Any = 0.0) -> Operator:
    """Empirical Fisher `U Uᴴ / m + damping I`, with gradients in columns of `(p, m)` U."""
    grads = _array(grads)
    if grads.ndim != 2 or not grads.shape[1]:
        raise ValueError("grads must have shape (dimension, count) with positive count")
    return _shift(low_rank(grads) / grads.shape[1], damping)


def _real_vector(value, name):
    value = _array(value)
    if value.ndim != 1 or not value.shape[0]:
        raise ValueError(f"{name} must be a nonempty vector")
    if arithmetic_dtype(value).kind not in "iuf":
        raise TypeError(f"{name} must be real")
    return value


def softmax_jacobian(probs: Any) -> Operator:
    """`diag(p) - p pᵀ` for a probability vector `p`.

    The all-ones vector is in the null space. Use explicit damping, gauge fixing,
    or `stx.pinv` for solves.
    """
    p = _real_vector(probs, "probs")
    return assume(diag(p) - low_rank(p[:, None]), hermitian, positive_semidefinite)


def softmax_fisher(probs: Any) -> Operator:
    """Categorical logits Fisher metric, equal to `softmax_jacobian(probs)`."""
    return softmax_jacobian(probs)


def _normalization_jacobian(x, eps, weight, *, center):
    x = _real_vector(x, "x")
    xp = array_namespace(x)
    if arithmetic_dtype(x).kind != "f":
        x = xp.astype(x, xp.asarray(0.0, device=getattr(x, "device", None)).dtype)
    eps = _nonnegative(eps, "eps")
    centered = x - xp.mean(x) if center else x
    variance = xp.mean(centered**2) + eps
    # Preserve an undefined normalization without taking a negative root or dividing by zero.
    scale = xp.sqrt(xp.where(variance > 0, variance, float("nan")))
    normalized = centered / scale
    if center:
        basis = xp.stack((xp.ones_like(x), normalized), axis=1)
    else:
        basis = normalized[:, None]
    if weight is None:
        weight = xp.ones_like(x)
    else:
        weight = _array(weight)
        if weight.shape != x.shape:
            raise ValueError("weight must have the same shape as x")
    diagonal = diag(weight / scale)
    return _guard_nonnegative(
        diagonal @ (identity_like(diagonal) - low_rank(basis) / x.shape[0]), eps, origin="eps"
    )


def layer_norm_jacobian(x: Any, *, eps: float = 1e-5, weight: Any = None) -> Operator:
    """Jacobian of `w * (x - mean(x)) / sqrt(var(x) + eps)` for a real vector."""
    return _normalization_jacobian(x, eps, weight, center=True)


def rms_norm_jacobian(x: Any, *, eps: float = 1e-5, weight: Any = None) -> Operator:
    """Jacobian of `w * x / sqrt(mean(x**2) + eps)` for a real vector."""
    return _normalization_jacobian(x, eps, weight, center=False)


def dirichlet_fisher(alpha: Any) -> Operator:
    """Dirichlet Fisher metric `diag(ψ₁(alpha)) - ψ₁(sum(alpha)) 1 1ᵀ`.

    Concentrations must be positive. The metric is positive definite for two
    or more concentrations and zero for a single concentration.
    """
    alpha = _real_vector(alpha, "alpha")
    polygamma = native_backend_of(alpha).polygamma
    diagonal = polygamma(1, alpha)
    rank_one = low_rank(array_namespace(diagonal).ones_like(diagonal)[:, None])
    metric = diag(diagonal, positive_definite) - rank_one * polygamma(1, alpha.sum())
    return assume(metric, positive_definite if alpha.shape[0] > 1 else positive_semidefinite)
