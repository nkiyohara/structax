# Curvature

`structax.curvature` builds the curvature matrices of second-order training and Laplace
approximations: K-FAC, eigenvalue-corrected K-FAC, generalized Gauss–Newton and the
empirical Fisher, plus the Jacobians of softmax and normalization layers. Each builder
returns an ordinary operator, so any query applies: [`stx.solve`][structax.solve] for a natural-gradient
step, [`stx.logdet`][structax.logdet] for a Laplace evidence, [`stx.diagonal(stx.inv(H))`][structax.diagonal] for marginal
variances and [`stx.sample`][structax.sample] for a posterior draw. Core Structax never imports this module.

The builders add no damping unless you pass `damping`. Factors given as arrays are
promised positive semidefinite, and a positive Python number `damping` makes the damped
result positive definite. A damping you differentiate needs one more step; see
[damping you differentiate](#damping-you-differentiate). Array-valued `damping` and
normalization `eps` are checked at execution: negative or non-finite values give
`VIOLATED` and masked NaNs.

## K-FAC

[`kfac(A, G, damping=λ)`][structax.curvature.kfac] is $A \otimes G + \lambda I$ ([Martens and Grosse,
*Optimizing Neural Networks with Kronecker-factored Approximate Curvature*, ICML
2015](https://arxiv.org/abs/1503.05671)). The
planner diagonalizes each factor once and shares the two eigendecompositions between a
solve with several right-hand sides and the log determinant.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import curvature

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(5)
a, g = rng.standard_normal((20, 40)), rng.standard_normal((30, 60))
A, G = a @ a.T / 40, g @ g.T / 60  # input and output-gradient covariances
damping = 0.1
H = curvature.kfac(jnp.asarray(A), jnp.asarray(G), damping=damping)
rhs = jnp.asarray(rng.standard_normal((600, 3)))

queries = stx.solve(H, rhs), stx.logdet(H)
plan = stx.plan(queries, limits=stx.Limits(form=30 * 30))
step, logdet = plan(queries)

dense = np.kron(A, G) + damping * np.eye(600)
np.testing.assert_allclose(step.value, np.linalg.solve(dense, rhs), rtol=1e-9)
np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-12)
print(*plan.explain(brief=True).splitlines()[:7], sep="\n")
```

```text
solve(K, y)
  through_a_form  (K)
    separate_eigen_axes  (K)  [shared by solve(K, y), logdet(K)]
      separate_with_identity  (K.terms[0].factors[0])  [shared by solve(K, y), logdet(K)]
        eigh  (K.terms[0].factors[0])  [shared by solve(K, y), logdet(K)]
      separate_with_identity  (K.terms[0].factors[1])  [shared by solve(K, y), logdet(K)]
        eigh  (K.terms[0].factors[1])  [shared by solve(K, y), logdet(K)]
```

The plan diagonalizes the 20 × 20 and 30 × 30 factors, never the 600 × 600 matrix, and
the log determinant reuses both eigendecompositions.

[`factored_kfac(A, G, damping_a=α, damping_g=γ)`][structax.curvature.factored_kfac] is $(A + \alpha I) \otimes (G + \gamma I)$, the
damping of the original K-FAC paper, which expands to cross terms.

## Eigenvalue-corrected K-FAC

[`ekfac(QA, QG, s, damping=λ)`][structax.curvature.ekfac] is $Q \operatorname{diag}(s + \lambda) Q^\mathsf{H}$ with
$Q = Q_A \otimes Q_G$ ([George, Laurent, Bouthillier, Ballas and Vincent, *Fast
Approximate Natural Gradient Descent in a Kronecker-factored Eigenbasis*, NeurIPS
2018](https://arxiv.org/abs/1806.03884)). The
bases must be unitary and the scale nonnegative. With the eigenbasis given, solves,
determinants, diagonals and draws need no factorization, so the plan runs under
[`Limits(form=0)`][structax.Limits].

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import curvature

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(6)
QA = np.linalg.qr(rng.standard_normal((8, 8)))[0]
QG = np.linalg.qr(rng.standard_normal((5, 5)))[0]
s = rng.uniform(0.0, 2.0, (8, 5))  # corrected eigenvalues, row-major over (A, G)
H = curvature.ekfac(jnp.asarray(QA), jnp.asarray(QG), jnp.asarray(s), damping=0.1)
rhs = jnp.asarray(rng.standard_normal(40))

queries = stx.solve(H, rhs), stx.logdet(H), stx.diagonal(H)
step, logdet, diagonal = stx.compute(queries, limits=stx.Limits(form=0))

Q = np.kron(QA, QG)
dense = Q @ np.diag(s.ravel() + 0.1) @ Q.T
np.testing.assert_allclose(step.value, np.linalg.solve(dense, rhs), rtol=1e-10)
np.testing.assert_allclose(logdet.value, np.log(s.ravel() + 0.1).sum(), rtol=1e-12)
np.testing.assert_allclose(diagonal.value, np.diag(dense), rtol=1e-10)
print(step.status_name, logdet.status_name, diagonal.status_name)
```

```text
OK OK OK
```

## Generalized Gauss–Newton

[`gauss_newton(J, weights=W, damping=λ)`][structax.curvature.gauss_newton] is $J^\mathsf{H} W J + \lambda I$ ([Schraudolph,
*Fast Curvature Matrix-Vector Products for Second-Order Gradient Descent*, Neural
Computation 2002](https://doi.org/10.1162/08997660260028683)). `J` can be
[`stx.jacobian(f, x)`][structax.jacobian], known only by its products, and `W` the Fisher metric of the
output distribution. For softmax outputs with probabilities $p$ that metric is
[`softmax_fisher(p)`][structax.curvature.softmax_fisher] $= \operatorname{diag}(p) - p p^\mathsf{T}$. With no matrix stored,
the solve is a named CG.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import curvature

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(7)
W1 = jnp.asarray(rng.standard_normal((10, 30)) / 5)
theta = jnp.asarray(rng.standard_normal(30))


def logits(theta):
    return jnp.tanh(W1 @ theta)


p = jax.nn.softmax(logits(theta))
H = curvature.gauss_newton(
    stx.jacobian(logits, theta), weights=curvature.softmax_fisher(p), damping=0.1
)
g = jnp.asarray(rng.standard_normal(30))
step = stx.compute(stx.solve(H, g, method=stx.CG(rtol=1e-12)), limits=stx.Limits(form=0))

J = np.asarray(jax.jacfwd(logits)(theta))
dense = J.T @ (np.diag(p) - np.outer(p, p)) @ J + 0.1 * np.eye(30)
np.testing.assert_allclose(step.value, np.linalg.solve(dense, g), rtol=1e-8)
print(step.status_name)
```

```text
OK
```

## Empirical Fisher and several right-hand sides

[`empirical_fisher(U, damping=λ)`][structax.curvature.empirical_fisher] is $U U^{\mathsf H} / m + \lambda I$ for $m$ per-example
gradients in the columns of `U` ($U U^\mathsf{T} / m + \lambda I$ for real gradients). With $m$ much smaller than the dimension, the planner
applies the Woodbury identity with one $m \times m$ Cholesky factor. Passing the
directions as the columns of one right-hand side, as for influence scores
$g_{\text{test}}^\mathsf{T} H^{-1} g_i$, uses that one factor for all of them.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import curvature

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(8)
p, m = 500, 16
U = rng.standard_normal((p, m))  # per-example gradients
H = curvature.empirical_fisher(jnp.asarray(U), damping=0.1)
tests = jnp.asarray(rng.standard_normal((p, 8)))  # eight test gradients

query = stx.solve(H, tests)
plan = stx.plan(query, limits=stx.Limits(form=m * m))
solved = plan(query)
influence = np.asarray(solved.value).T @ U  # (8, m) scores

dense = U @ U.T / m + 0.1 * np.eye(p)
np.testing.assert_allclose(influence, np.linalg.solve(dense, tests).T @ U, rtol=1e-9)
print(*plan.explain(brief=True).splitlines()[:2], sep="\n")
```

```text
solve(K, y)
  woodbury  (K)  [update K.terms[0]]
```

## Damping you differentiate

A Python number `damping` is part of the structure, so the builder knows that it is
positive and that the damped matrix is positive definite. An array, or a value traced by
`jax.grad` or `jax.jit`, carries no sign. The matrix determinant lemma then has no
positive definite base to update, and a log determinant is refused when it is planned:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import curvature

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(10)
p, m = 300, 16
G = jnp.asarray(rng.standard_normal((p, m)))  # per-example gradients in the columns


def log_evidence_term(lam):
    H = curvature.empirical_fisher(G, damping=lam)
    return stx.compute(stx.logdet(H)).value


try:
    jax.grad(log_evidence_term)(0.1)
except stx.PlanningError as error:
    print(error)
```

```text
cannot answer  logdet(K)
  at       K
  missing  eigh: forming the matrix needs 90000 entries; the limit is 4800
           logdet_lowrank_update [update within K]: the update needs a positive definite base
  options  wrap positive scalar weights with stx.positive(s)
           limits=stx.Limits(form=90000)
           stx.assume(K, stx.positive_definite) with method=stx.SLQ(probes=4), key=...
```

For the exact determinant lemma, [`stx.assume(H, stx.positive_definite)`][structax.assume] on the sum does
not help, because the rule needs
the damping term itself to be positive definite. Write the damping as a diagonal that
carries the promise, plus the low-rank term. $G G^{\mathsf H} / m$ is
[`stx.low_rank(G / sqrt(m))`][structax.low_rank]:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(10)
p, m = 300, 16
G = jnp.asarray(rng.standard_normal((p, m)))


def log_evidence_term(lam):
    H = stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G / np.sqrt(m))
    return stx.compute(stx.logdet(H)).value


value, gradient = jax.value_and_grad(log_evidence_term)(0.1)

dense = G @ G.T / m + 0.1 * jnp.eye(p)
np.testing.assert_allclose(value, jnp.linalg.slogdet(dense)[1], rtol=1e-12)
np.testing.assert_allclose(gradient, jnp.trace(jnp.linalg.inv(dense)), rtol=1e-10)
print(round(float(gradient), 4))
```

```text
2840.9192
```

The gradient is $\operatorname{tr}(H^{-1})$, from the same $m \times m$ Cholesky factor as
the value. The promise is yours: a damping that is not positive gives `VIOLATED` and
NaN. The same form works in PyTorch, with a damping tensor that requires a gradient.
[`gauss_newton`][structax.curvature.gauss_newton] and [`kfac`][structax.curvature.kfac] take their `damping` the same way, so a damping you
differentiate there also needs the sum written out. The
[Laplace uncertainty example](../examples/laplace-uncertainty.md) uses this form to tune
the prior precision of a trained network, with $\operatorname{tr}(H^{-1})$ from this
gradient.

## Normalization Jacobians

[`layernorm_jacobian(x, eps=ε, weight=w)`][structax.curvature.layernorm_jacobian] and [`rmsnorm_jacobian`][structax.curvature.rmsnorm_jacobian] are the exact Jacobians
of layer and RMS normalization at `x`: a diagonal times the identity minus a rank-2
(LayerNorm) or rank-1 (RMSNorm) term. They cost $O(n)$ to apply.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import curvature

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(9)
x = jnp.asarray(rng.standard_normal(64))
w = jnp.asarray(rng.standard_normal(64))
v = jnp.asarray(rng.standard_normal(64))


def layernorm(x):
    centered = x - x.mean()
    return w * centered / jnp.sqrt(jnp.mean(centered**2) + 1e-5)


J = curvature.layernorm_jacobian(x, eps=1e-5, weight=w)
answer = stx.compute(J @ v, limits=stx.Limits(form=0))
np.testing.assert_allclose(answer.value, jax.jacfwd(layernorm)(x) @ v, rtol=1e-10)
print(answer.status_name)
```

```text
OK
```

## Other builders

| Builder | Operator |
|---|---|
| [`factored_kfac(A, G, damping_a=α, damping_g=γ)`][structax.curvature.factored_kfac] | $(A + \alpha I) \otimes (G + \gamma I)$ |
| [`softmax_jacobian(p)`][structax.curvature.softmax_jacobian], [`softmax_fisher(p)`][structax.curvature.softmax_fisher] | $\operatorname{diag}(p) - p p^\mathsf{T}$, Hermitian positive semidefinite, with the ones vector in its null space |
| [`rmsnorm_jacobian(x, eps=ε, weight=w)`][structax.curvature.rmsnorm_jacobian] | Jacobian of $w \odot x / \sqrt{\overline{x^2} + \varepsilon}$ |
| [`dirichlet_fisher(α)`][structax.curvature.dirichlet_fisher] | $\operatorname{diag}(\psi_1(\alpha)) - \psi_1(\textstyle\sum_i \alpha_i)\, \mathbf{1}\mathbf{1}^\mathsf{T}$, positive definite for two or more concentrations |
| [`bfgs(S, Y, scale=γ)`][structax.curvature.bfgs] | The BFGS Hessian from $m$ step and gradient-change columns: $\gamma I$ plus an update of rank at most $2m$, applied in $O(nm)$ |
| [`bfgs_inverse(S, Y, scale=γ)`][structax.curvature.bfgs_inverse] | The inverse BFGS Hessian $\gamma I + U V^{\mathsf T}$, the two-loop recursion as an operator |

`softmax_fisher(p)` is singular. Solve with it after damping, as
`H + 0.1 * stx.identity_like(H)`, or apply [`stx.pinv(H, rank=len(p) - 1)`][structax.pinv].

The [second-order training example](../examples/second-order-training.md) uses these
builders with JAX, Flax, Equinox and PyTorch models, and the
[API reference](../reference/curvature.md) lists every builder.
