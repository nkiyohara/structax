# Distributions

`structax.distributions` gives multivariate Gaussian and Student-t distributions whose
covariance, precision or scale is any Structax operator. Densities, means, variances,
draws and conditioning become queries on that operator, so they get the plan its
structure allows: a diagonal plus low-rank covariance is never formed, and a Kronecker
precision is factored one factor at a time. Core Structax never imports this module.

## Gaussian densities

`Gaussian.from_covariance(K, mean=None)` takes any square real or complex operator as the
covariance and defaults to zero mean.
`log_prob` asks for $(x - \mu)^\mathsf{T} K^{-1} (x - \mu)$ and $\log\det K$ in one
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
columns take precedence. `log_prob_queries(x)` returns the queries, so
`stx.plan(model.log_prob_queries(x)).explain()` shows the plan before it runs.

`from_covariance` and `from_precision` promise the operator positive definite unless
the rules already infer it. The promise is the user's (see
[contracts](../concepts/contracts.md)): a covariance that is not positive
definite gives `VIOLATED` and NaN where a Cholesky factorization confirms it.

## Precision form and factor reuse

`Gaussian.from_precision(P, mean=mu)` takes a precision, and
`Gaussian.from_precision(P, h)` the canonical form with linear term $h = P\mu$.
`factor()` factors the operator once and returns a new `Gaussian` that holds the
factors. The variances, densities and draws that follow use them instead of factoring
again, as `stx.inspect()` shows.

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
`stx.factor`.

## Conditioning on linear observations

`condition(H, y, noise=R)` returns the posterior given $y = H x + \varepsilon$,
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

## Draws

`sample(key, count=m)` returns $m$ draws as columns. The square root is the one the plan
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

## Student-t

`StudentT.from_scale(df, scale, loc=loc)` takes the positive definite
scale matrix $S$. Use `StudentT.from_inverse_scale(df, inverse_scale, loc=loc)` when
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
$\frac{\mathrm{df}}{\mathrm{df}-2} S$. Calling `mean()` or `variance()` below or at
its threshold returns `VIOLATED`.

| `Gaussian` / `StudentT` | Returns |
|---|---|
| `mean()` | The mean, using a solve for a Gaussian in canonical form |
| `variance()` | The diagonal of the covariance |
| `log_prob(x)` | Log density of each event |
| `log_prob_queries(x)` | The queries `log_prob` asks, for `stx.plan` |
| `sample(key, count=None)` | One draw, or `count` draws as columns |
| `factor(serve=None)` | A copy that holds the factors of its operator |
| `condition(H, y, noise=R)` | The posterior `Gaussian` (Gaussian only) |

The [Gaussian models example](../examples/gaussian-models.md) builds a joint precision,
samples from it and conditions it, and the [API reference](../reference/distributions.md)
lists every method.

## Configuration and event layout

Both Gaussian constructors and both Student-t constructors accept `limits`, `check`,
`working_dtype`, `method`, and `event_axis`. `working_dtype="float64"` sets the core
working-precision policy through `Limits`; it does not modify the supplied arrays.
`check=False` disables optional solve residual checks, while numerical failures and
violated promises still produce a non-OK status and NaN.

The default event axis is the first axis when it has length `n`, otherwise the last
axis. Set `event_axis=0` for columns or `event_axis=-1` for rows, including square
`(n, n)` inputs. `log_prob`, `whiten`, and `unwhiten` also accept an override.
The density result has the input shape with the event axis removed. Whitening
preserves the entire input layout.

A mean, canonical linear term, or Student-t location can have shape `(n, D)`.
The `D` columns describe independent output channels sharing one covariance or scale.
After removing the event axis, the first remaining axis must have size `D`; any
following axes enumerate repeated observations. Thus `log_prob` of `(n, D, count)`
returns `(D, count)`, and `sample(key, count=count)` returns `(n, D, count)`.
Without `count`, sampling returns the same shape as the mean. Marginal variance is
reported once as `(n,)`, since every channel shares it.

`method` accepts a method or a mapping from query classes to methods, for example
`{stx.queries.Apply: stx.CG(), stx.queries.LogDet: stx.SLQ(32),
stx.queries.Diag: stx.XDiag(32)}`. Solves use the application policy, determinants use
the determinant policy, and variances use the diagonal policy. Randomized query
policies require an explicit caller `key=` on `log_prob`, `log_prob_queries`,
`variance`, and `kl_divergence`; sampling also requires a key. Reusing a key reproduces
the estimate. A single `CG`, `MINRES`, or `GMRES` configures solves, `SLQ` configures determinants, and
`XDiag` configures variances. `Lanczos` configures sampling and whitening through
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

`pushforward(A, offset=None)` returns the law of `A x + offset`.
`marginal(indices)` selects coordinates in the requested order.
`predict(H, noise=R, offset=None)` includes independent observation noise; it also
accepts `noise_precision=W`. `cross_covariance(A, B)` returns the operator
`A @ covariance @ B.H`, and omitting `B` returns `A @ covariance`.
These expressions preserve structure and remain usable with core queries.

`whiten(x)` maps to unit covariance coordinates and `unwhiten(z)` reverses the map.
`kl_divergence(other)` returns `KL(self || other)`.
`multiply(other)` returns `(fused, log_Z)`, with
`self.log_prob(x) + other.log_prob(x) == log_Z + fused.log_prob(x)`.

Conditioning requires exactly one of `noise` and `noise_precision`.
Either can be an operator, a positive scalar, or `stx.positive(s)`.
A precision operator may have zero diagonal weights to omit observations.
When the covariance exposes a square root `L`, conditioning uses
`L @ inv(I + (H @ L).H @ W @ (H @ L)) @ L.H`; other cases retain the
structured information-form update. Formation limits apply to every query.

For sequential JAX updates, call `state = prior.to_precision_dense()` before
`jax.lax.scan`, then use `state.condition_step(H, y, noise=R)` inside its body.
This explicit materialization respects `limits.form` and gives a fixed dense
precision and linear array shape throughout the scan.

`StudentT.marginal(indices)` preserves the degrees of freedom.
`StudentT.condition(indices, values)` conditions on those coordinates and returns
the remaining coordinates in ascending order. It adds the observed dimension to the
degrees of freedom and scales the Schur complement by the residual quadratic.
Partition conditioning accepts one output, since different output channels would
in general require different scale operators. NumPy and PyTorch samples accept
integer seeds or their native generators; JAX accepts integer seeds or random keys.

Constructors accept `rules=` for custom reductions, and `factor()` preserves that
rule set unless another is supplied explicitly. Unsupported method settings fail at
construction. The standard error reported by a real Gaussian log density is half
the log-determinant standard error when the quadratic term is exact. When several
uncertain estimates contribute and their covariance is unknown, the aggregate
standard error is unset. Diagnostic origins survive distribution composition.
