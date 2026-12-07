# Distributions

`structax.distributions` gives multivariate Gaussian and Student-t distributions whose
covariance, precision or scale is any Structax operator. Densities, means, variances,
draws and conditioning become queries on that operator, so they get the plan its
structure allows: a diagonal plus low-rank covariance is never formed, and a Kronecker
precision is factored one factor at a time. Core Structax never imports this module.

## Gaussian densities

`Gaussian.from_covariance(mean, K)` takes any square real operator as the covariance.
`log_prob` asks for $(x - \mu)^\mathsf{T} K^{-1} (x - \mu)$ and $\log\det K$ in one
plan, so both read the same factorization. Here the covariance is a diagonal plus a
rank-5 term, and the plan uses the Woodbury identity and the matrix determinant lemma
with a 5 × 5 Cholesky factor; the 200 × 200 matrix is never formed.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_normal

import structax as sx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, k = 200, 5
d = rng.uniform(1.0, 2.0, n)
U = rng.standard_normal((n, k)) / 4
cov = sx.diag(jnp.asarray(d), sx.positive_definite) + sx.low_rank(jnp.asarray(U))
mean = jnp.asarray(rng.standard_normal(n))
x = jnp.asarray(rng.standard_normal((3, n)))  # three events, one per row

model = Gaussian.from_covariance(mean, cov, limits=sx.Limits(form=k * k))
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
`sx.plan(model.log_prob_queries(x)).explain()` shows the plan before it runs.

`from_covariance` and `from_precision` promise the operator positive definite unless
the rules already infer it. The promise is the user's (see
[contracts](../concepts/contracts.md)): a covariance that is not positive
definite gives `VIOLATED` and NaN where a Cholesky factorization confirms it.

## Precision form and factor reuse

`Gaussian.from_precision(P, mean=mu)` takes a precision, and
`Gaussian.from_precision(P, h)` the canonical form with linear term $h = P\mu$.
`factor()` factors the operator once and returns a new `Gaussian` that holds the
factors. The variances, densities and draws that follow use them instead of factoring
again, as `sx.inspect()` shows.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_normal

import structax as sx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
a = rng.standard_normal((4, 4))
A = sx.dense(a @ a.T + 4 * np.eye(4), sx.positive_definite)
B = sx.diag(jnp.asarray(rng.uniform(1.0, 3.0, 6)), sx.positive_definite)
P = sx.kron(A, B)  # 24 × 24 precision
mean = jnp.asarray(rng.standard_normal(24))
x = jnp.asarray(rng.standard_normal(24))

model = Gaussian.from_precision(P, mean=mean, limits=sx.Limits(form=0))
saved = model.factor()
for gaussian in (model, saved):
    with sx.inspect() as report:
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
precision, and `sx.inspect()` reports the repeat with a remedy. With it, they share the
kept factors.

`factor(serve=...)` names the kinds of query to keep factors for, as in core
`sx.factor`.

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

import structax as sx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
n, m = 50, 3
prior_variance = rng.uniform(0.5, 2.0, n)
H = rng.standard_normal((m, n))
y = rng.standard_normal(m)
mean = rng.standard_normal(n)

prior = Gaussian.from_covariance(
    jnp.asarray(mean),
    sx.diag(jnp.asarray(prior_variance), sx.positive_definite),
    limits=sx.Limits(form=m * m),
)
posterior = prior.condition(sx.dense(jnp.asarray(H)), jnp.asarray(y), noise=0.1)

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

import structax as sx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
a = rng.standard_normal((3, 3))
covariance = a @ a.T + np.eye(3)
model = Gaussian.from_covariance(jnp.ones(3), sx.dense(jnp.asarray(covariance)))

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
chi-square draws use JAX.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_t

import structax as sx
from structax.distributions import StudentT

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(4)
n = 30
d = rng.uniform(1.0, 2.0, n)
U = rng.standard_normal((n, 2)) / 3
scale = sx.diag(jnp.asarray(d), sx.positive_definite) + sx.low_rank(jnp.asarray(U))
loc = rng.standard_normal(n)
x = rng.standard_normal(n)

model = StudentT.from_scale(4.0, scale, loc=jnp.asarray(loc), limits=sx.Limits(form=4))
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
| `log_prob_queries(x)` | The queries `log_prob` asks, for `sx.plan` |
| `sample(key, count=None)` | One draw, or `count` draws as columns |
| `factor(serve=None)` | A copy that holds the factors of its operator |
| `condition(H, y, noise=R)` | The posterior `Gaussian` (Gaussian only) |

The [Gaussian models example](../examples/gaussian-models.md) builds a joint precision,
samples from it and conditions it, and the [API reference](../reference/distributions.md)
lists every method.
