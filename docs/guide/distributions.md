# Distributions

`structax.distributions` gives multivariate Gaussian and Student-t distributions whose
covariance, precision or scale is any Structax operator. Densities, means, variances,
draws and conditioning become queries on that operator, so they get the plan its
structure allows: a diagonal plus low-rank covariance is never formed, and a Kronecker
precision is factored one factor at a time. Core Structax never imports this module.

## Gaussian densities

[`Gaussian.from_covariance(K, mean=None)`][structax.distributions.Gaussian.from_covariance] takes any square real or complex operator as the
covariance and defaults to zero mean.
[`log_prob`][structax.distributions.Gaussian.log_prob] asks for $(x - \mu)^\mathsf{T} K^{-1} (x - \mu)$ and $\log\det K$ in one
plan, so both read the same factorization. Here the covariance is a diagonal plus a
rank-5 term, and the plan uses the Woodbury identity and the matrix determinant lemma
with a 5 × 5 Cholesky factor; the 200 × 200 matrix is never formed.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_normal

import structax as stx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, k = 200, 5
d = rng.uniform(1.0, 2.0, n)
U = rng.standard_normal((n, k)) / 4
cov = stx.diag(jnp.asarray(d), stx.positive_definite) + stx.low_rank(jnp.asarray(U))
mean = jnp.asarray(rng.standard_normal(n))
x = jnp.asarray(rng.standard_normal((3, n)))  # three events, one per row

model = Gaussian.from_covariance(cov, mean, limits=stx.Limits(form=k * k))
answer = model.log_prob(x)

reference = multivariate_normal(mean, np.diag(d) + U @ U.T).logpdf(np.asarray(x))
np.testing.assert_allclose(answer.value, reference, rtol=1e-10)
print(bool(answer.ok))
```

```text
True
```

An event is a vector of length $n$. Several events can be the columns of an
$(n, m)$ array or the rows of an array of shape $(\ldots, n)$; for a square array,
columns take precedence. [`log_prob_queries(x)`][structax.distributions.Gaussian.log_prob_queries] returns the queries, so
[`stx.plan(model.log_prob_queries(x)).explain()`][structax.api.Plan.explain] shows the plan before it runs.

`from_covariance` and [`from_precision`][structax.distributions.Gaussian.from_precision] promise the operator positive definite unless
the rules already infer it. The promise is the user's (see
[contracts](../concepts/contracts.md)): a covariance that is not positive
definite gives `VIOLATED` and NaN where a Cholesky factorization confirms it.

## Precision form and factor reuse

[`Gaussian.from_precision(P, mean=mu)`][structax.distributions.Gaussian.from_precision] takes a precision, and
`Gaussian.from_precision(P, h)` the canonical form with linear term $h = P\mu$.
[`factor()`][structax.distributions.Gaussian.factor] factors the operator once and returns a new [`Gaussian`][structax.distributions.Gaussian] that holds the
factors. The variances, densities and draws that follow use them instead of factoring
again, as [`stx.inspect()`][structax.inspect] shows.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_normal

import structax as stx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
a = rng.standard_normal((4, 4))
A = stx.dense(a @ a.T + 4 * np.eye(4), stx.positive_definite)
B = stx.diag(jnp.asarray(rng.uniform(1.0, 3.0, 6)), stx.positive_definite)
P = stx.kron(A, B)  # 24 × 24 precision
mean = jnp.asarray(rng.standard_normal(24))
x = jnp.asarray(rng.standard_normal(24))

model = Gaussian.from_precision(P, mean=mean, limits=stx.Limits(form=0))
saved = model.factor()
for gaussian in (model, saved):
    with stx.inspect() as report:
        variance = gaussian.variance()
        density = gaussian.log_prob(x)
        draws = gaussian.sample(jax.random.key(0), count=4)
    print([(repeat.form, len(repeat.locations)) for repeat in report.duplicate_factorizations])

covariance = np.linalg.inv(np.kron(A.matrix, np.diag(B.values)))
np.testing.assert_allclose(variance.value, np.diag(covariance), rtol=1e-10)
reference = multivariate_normal(mean, covariance).logpdf(x)
np.testing.assert_allclose(density.value, reference, rtol=1e-10)
print(density.status_name, draws.value.shape)
```

```text
[('root', 3)]
[]
OK (24, 4)
```

Without `factor()`, each of the three calls computes the same square root of the
precision, and `stx.inspect()` reports the repeat with a remedy. With it, they share the
kept factors.

`factor(serve=...)` names the kinds of query to keep factors for, as in core
[`stx.factor`][structax.api.factor.factor].

## Conditioning on linear observations

[`condition(H, y, noise=R)`][structax.distributions.Gaussian.condition] returns the posterior given $y = H x + \varepsilon$,
$\varepsilon \sim \mathcal{N}(0, R)$, in information form:

$$
P_{\text{post}} = P + H^\mathsf{T} R^{-1} H, \qquad
h_{\text{post}} = h + H^\mathsf{T} R^{-1} y .
$$

The posterior precision is an operator expression, so the planner sees its structure.
`noise` is a positive definite operator or a scalar variance.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
n, m = 50, 3
prior_variance = rng.uniform(0.5, 2.0, n)
H = rng.standard_normal((m, n))
y = rng.standard_normal(m)
mean = rng.standard_normal(n)

prior = Gaussian.from_covariance(
    stx.diag(jnp.asarray(prior_variance), stx.positive_definite),
    jnp.asarray(mean),
    limits=stx.Limits(form=m * m),
)
posterior = prior.condition(stx.dense(jnp.asarray(H)), jnp.asarray(y), noise=0.1)

S = np.diag(prior_variance)  # Kalman update, dense
gain = S @ H.T @ np.linalg.inv(H @ S @ H.T + 0.1 * np.eye(m))
np.testing.assert_allclose(posterior.mean().value, mean + gain @ (y - H @ mean), rtol=1e-10)
np.testing.assert_allclose(posterior.variance().value, np.diag(S - gain @ H @ S), rtol=1e-10)
print(posterior.mean().status_name, posterior.variance().status_name)
```

```text
OK OK
```

A scalar noise variance can be a traced array. A negative or non-finite one gives
`VIOLATED` and NaN at run time rather than an exception.

Without `noise` or `noise_precision`, conditioning is exact: the posterior lies on the
affine subspace $\{x : H x = y\}$, its covariance is singular, and draws satisfy the
constraint to rounding. Pass `rank=` when the rows of $H$ are redundant on the prior's
support.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(6)
n = 5
prior = Gaussian.from_covariance(
    stx.diag(jnp.asarray(rng.uniform(0.5, 2.0, n)), stx.positive_definite),
    jnp.zeros(n),
    limits=stx.Limits(form=n * n),
)
H = stx.dense(jnp.ones((1, n)))  # the constraint sum(x) = 1
posterior = prior.condition(H, jnp.array([1.0]))  # noise=None: exact
draws = posterior.sample(jax.random.key(0), count=4).value

np.testing.assert_allclose(draws.sum(axis=0), np.ones(4), atol=1e-12)
print(posterior.mean().status_name, np.round(float(posterior.mean().value.sum()), 12))
```

```text
OK 1.0
```

## Draws

[`sample(key, count=m)`][structax.distributions.Gaussian.sample] returns $m$ draws as columns. The square root is the one the plan
chooses for the covariance. For a fixed model, plan and count, the same key gives the
same draws.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
a = rng.standard_normal((3, 3))
covariance = a @ a.T + np.eye(3)
model = Gaussian.from_covariance(stx.dense(jnp.asarray(covariance)), jnp.ones(3))

key = jax.random.key(0)
draws = model.sample(key, count=100_000).value
again = model.sample(key, count=100_000).value

np.testing.assert_allclose(np.mean(draws, axis=1), np.ones(3), atol=0.03)
np.testing.assert_allclose(np.cov(draws), covariance, atol=0.05 * np.abs(covariance).max())
print(draws.shape, bool((draws == again).all()))
```

```text
(3, 100000) True
```

## Expectations and distances

[`expected_quad(Q, linear=A, offset=b)`][structax.distributions.Gaussian.expected_quad] is

$$
\mathbb E\big[(A x - b)^{\mathsf H} Q (A x - b)\big]
= (A\mu - b)^{\mathsf H} Q (A\mu - b) + \operatorname{tr}(Q A K A^{\mathsf H}),
$$

asked as one bundle of queries that shares its factors. Pass `key=` and `method=`,
such as [`method=stx.Hutchinson(64)`][structax.Hutchinson], to estimate the trace instead.
[`wasserstein2_squared(other)`][structax.distributions.Gaussian.wasserstein2_squared] is the squared 2-Wasserstein distance between real
positive definite Gaussians,

$$
W_2^2 = \lVert \mu_1 - \mu_2 \rVert^2 + \operatorname{tr} K_1 + \operatorname{tr} K_2
- 2 \operatorname{tr}\big(K_1^{1/2} K_2 K_1^{1/2}\big)^{1/2},
$$

computed from square-root factors aligned by orthogonal Procrustes, so no matrix square
root of a product is formed.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import sqrtm

import structax as stx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(5)
n, m = 6, 3
a, b = rng.standard_normal((n, n)), rng.standard_normal((n, n))
K1, K2 = a @ a.T + np.eye(n), b @ b.T + np.eye(n)
mu1, mu2 = rng.standard_normal(n), rng.standard_normal(n)
p = Gaussian.from_covariance(stx.dense(jnp.asarray(K1)), jnp.asarray(mu1))
q = Gaussian.from_covariance(stx.dense(jnp.asarray(K2)), jnp.asarray(mu2))

A = rng.standard_normal((m, n))
weights = rng.uniform(1.0, 2.0, m)
Q = stx.diag(jnp.asarray(weights), stx.positive_definite)
c = rng.standard_normal(m)
risk = p.expected_quad(Q, linear=stx.dense(jnp.asarray(A)), offset=jnp.asarray(c))
w2 = p.wasserstein2_squared(q)

r, W = A @ mu1 - c, np.diag(weights)
np.testing.assert_allclose(risk.value, r @ W @ r + np.trace(W @ A @ K1 @ A.T), rtol=1e-10)
root = sqrtm(sqrtm(K1) @ K2 @ sqrtm(K1)).real
expected = np.sum((mu1 - mu2) ** 2) + np.trace(K1 + K2 - 2 * root)
np.testing.assert_allclose(w2.value, expected, rtol=1e-8)
print(risk.status_name, w2.status_name)
```

```text
OK OK
```

## Student-t

[`StudentT.from_scale(df, scale, loc=loc)`][structax.distributions.StudentT.from_scale] takes the positive definite
scale matrix $S$. Use [`StudentT.from_inverse_scale(df, inverse_scale, loc=loc)`][structax.distributions.StudentT.from_inverse_scale] when
you have $S^{-1}$. Both constructors default to zero location. The density reuses
the Gaussian quadratic and log determinant queries. The gamma functions and
chi-square draws use the selected NumPy, JAX or PyTorch backend.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_t

import structax as stx
from structax.distributions import StudentT

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(4)
n = 30
d = rng.uniform(1.0, 2.0, n)
U = rng.standard_normal((n, 2)) / 3
scale = stx.diag(jnp.asarray(d), stx.positive_definite) + stx.low_rank(jnp.asarray(U))
loc = rng.standard_normal(n)
x = rng.standard_normal(n)

model = StudentT.from_scale(4.0, scale, loc=jnp.asarray(loc), limits=stx.Limits(form=4))
answer = model.log_prob(jnp.asarray(x))

reference = multivariate_t(loc, np.diag(d) + U @ U.T, df=4.0).logpdf(x)
np.testing.assert_allclose(answer.value, reference, rtol=1e-10)
print(answer.status_name, model.variance().status_name)
```

```text
OK OK
```

For `df > 1`, the mean equals the location. For `df > 2`, the covariance is
$\frac{\mathrm{df}}{\mathrm{df}-2} S$. Calling [`mean()`][structax.distributions.StudentT.mean] or [`variance()`][structax.distributions.StudentT.variance] below or at
its threshold returns `VIOLATED`.

| [`Gaussian`][structax.distributions.Gaussian] / [`StudentT`][structax.distributions.StudentT] | Returns |
|---|---|
| [`mean()`][structax.distributions.Gaussian.mean] | The mean, using a solve for a Gaussian in canonical form |
| [`variance()`][structax.distributions.Gaussian.variance] | The diagonal of the covariance |
| [`log_prob(x)`][structax.distributions.Gaussian.log_prob] | Log density of each event |
| [`log_prob_queries(x)`][structax.distributions.Gaussian.log_prob_queries] | The queries `log_prob` asks, for [`stx.plan`][structax.api.entry.plan] |
| [`sample(key, count=None)`][structax.distributions.Gaussian.sample] | One draw, or `count` draws as columns |
| [`factor(serve=None)`][structax.distributions.Gaussian.factor] | A copy that holds the factors of its operator |
| [`condition(H, y, noise=R)`][structax.distributions.Gaussian.condition] | The posterior `Gaussian` given $y = Hx + \varepsilon$; exact with `noise=None` (Gaussian only) |
| [`expected_quad(Q, linear=A, offset=b, key=None, method=None)`][structax.distributions.Gaussian.expected_quad] | $\mathbb E[(Ax - b)^{\mathsf H} Q (Ax - b)]$ (Gaussian only) |
| [`kl_divergence(other)`][structax.distributions.Gaussian.kl_divergence], [`wasserstein2_squared(other)`][structax.distributions.Gaussian.wasserstein2_squared] | $\mathrm{KL}(p \Vert q)$; $W_2^2(p, q)$ (Gaussian only) |
| [`condition_on(indices, values)`][structax.distributions.StudentT.condition_on] | The conditional of the other coordinates (Student-t only) |

The [Gaussian models example](../examples/gaussian-models.md) builds a joint precision,
samples from it and conditions it, and the [API reference](../reference/distributions.md)
lists every method.

## Configuration and event layout

Both Gaussian constructors and both Student-t constructors accept `limits`, `check`,
`working_dtype`, `method`, and `event_axis`. `working_dtype="float64"` sets the core
working-precision policy through [`Limits`][structax.Limits]; it does not modify the supplied arrays.
`check=False` disables optional solve residual checks, while numerical failures and
violated promises still produce a non-OK status and NaN.

The default event axis is the first axis when it has length `n`, otherwise the last
axis. Set `event_axis=0` for columns or `event_axis=-1` for rows, including square
`(n, n)` inputs. [`log_prob`][structax.distributions.Gaussian.log_prob], [`whiten`][structax.distributions.Gaussian.whiten], and [`unwhiten`][structax.distributions.Gaussian.unwhiten] also accept an override.
The density result has the input shape with the event axis removed. Whitening
preserves the entire input layout.

A mean, canonical linear term, or Student-t location can have shape `(n, D)`.
The `D` columns describe independent output channels sharing one covariance or scale.
After removing the event axis, the first remaining axis must have size `D`; any
following axes enumerate repeated observations. Thus `log_prob` of `(n, D, count)`
returns `(D, count)`, and [`sample(key, count=count)`][structax.distributions.Gaussian.sample] returns `(n, D, count)`.
Without `count`, sampling returns the same shape as the mean. Marginal variance is
reported once as `(n,)`, since every channel shares it.

`method` accepts a method or a mapping from query classes to methods, for example
`{stx.queries.Apply: stx.CG(), stx.queries.LogDet: stx.SLQ(32),
stx.queries.Diag: stx.XDiag(32)}`. Solves use the application policy, determinants use
the determinant policy, and variances use the diagonal policy. Randomized query
policies require an explicit caller `key=` on `log_prob`, [`log_prob_queries`][structax.distributions.Gaussian.log_prob_queries],
[`variance`][structax.distributions.Gaussian.variance], and [`kl_divergence`][structax.distributions.Gaussian.kl_divergence]; sampling also requires a key. Reusing a key reproduces
the estimate. A single [`CG`][structax.CG], [`MINRES`][structax.MINRES], or [`GMRES`][structax.GMRES] configures solves, [`SLQ`][structax.SLQ] configures determinants, and
[`XDiag`][structax.XDiag] configures variances. [`Lanczos`][structax.Lanczos] configures sampling and whitening through
core matrix-function actions; its `max_iterations` sets the projection size (at most
30 by default). Unconfigured quantities use the core's exact planner.

## Complex Gaussians

A complex covariance, mean, or density argument selects a circularly symmetric
complex normal. Its density is

$$
\log p(x) = -n\log\pi - \log\det\Gamma
             -(x-\mu)^H\Gamma^{-1}(x-\mu).
$$

Samples have covariance `Gamma` and zero pseudo-covariance. Complex KL divergence
uses the corresponding complex formula without the real Gaussian's factor of one
half. Student-t distributions use real scales and locations.

## Transformations and fusion

[`pushforward(A, offset=None)`][structax.distributions.Gaussian.pushforward] returns the law of `A x + offset`.
[`marginal(indices)`][structax.distributions.Gaussian.marginal] selects coordinates in the requested order.
[`predict(H, noise=R, offset=None)`][structax.distributions.Gaussian.predict] includes independent observation noise; it also
accepts `noise_precision=W`. [`cross_covariance(A, B)`][structax.distributions.Gaussian.cross_covariance] returns the operator
`A @ covariance @ B.H`, and omitting `B` returns `A @ covariance`.
These expressions preserve structure and remain usable with core queries.

[`whiten(x)`][structax.distributions.Gaussian.whiten] maps to unit covariance coordinates and [`unwhiten(z)`][structax.distributions.Gaussian.unwhiten] reverses the map.
[`kl_divergence(other)`][structax.distributions.Gaussian.kl_divergence] returns `KL(self || other)`.
[`multiply(other)`][structax.distributions.Gaussian.multiply] returns `(fused, log_Z)`, with
`self.log_prob(x) + other.log_prob(x) == log_Z + fused.log_prob(x)`.

Noisy conditioning takes one of `noise` and `noise_precision`, and needs a positive
definite prior; with neither, conditioning is exact. Either can be an operator, a
positive scalar, or [`stx.positive(s)`][structax.operators.positive.positive].
A precision operator may have zero diagonal weights to omit observations.
When the covariance exposes a square root `L`, conditioning uses
`L @ inv(I + (H @ L).H @ W @ (H @ L)) @ L.H`; other cases retain the
structured information-form update. Formation limits apply to every query.

For sequential JAX updates, call [`state = prior.to_precision_dense()`][structax.distributions.Gaussian.to_precision_dense] before
`jax.lax.scan`, then use [`state.condition_step(H, y, noise=R)`][structax.distributions.Gaussian.condition_step] inside its body.
This explicit materialization respects `limits.form` and gives a fixed dense
precision and linear array shape throughout the scan.

[`StudentT.marginal(indices)`][structax.distributions.StudentT.marginal] preserves the degrees of freedom.
[`StudentT.condition_on(indices, values)`][structax.distributions.StudentT.condition_on] conditions on those coordinates and returns
the remaining coordinates in ascending order. It adds the observed dimension to the
degrees of freedom and scales the Schur complement by the residual quadratic.
Partition conditioning accepts one output, since different output channels would
in general require different scale operators. NumPy and PyTorch samples accept
integer seeds or their native generators; JAX accepts integer seeds or random keys.

Constructors accept `rules=` for custom reductions, and [`factor()`][structax.distributions.Gaussian.factor] preserves that
rule set unless another is supplied explicitly. Unsupported method settings fail at
construction. The standard error reported by a real Gaussian log density is half
the log-determinant standard error when the quadratic term is exact. When several
uncertain estimates contribute and their covariance is unknown, the aggregate
standard error is unset. Diagnostic origins survive distribution composition.
