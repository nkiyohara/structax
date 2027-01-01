# Distributions

`structax.distributions` gives multivariate Gaussian and Student-t distributions whose
covariance, precision or scale is any Structax operator. Densities, means, variances,
draws and conditioning become queries on that operator, so they get the plan its
structure allows: a diagonal plus low-rank covariance is not formed, and a Kronecker
precision is factored one factor at a time. Core Structax does not import this module.

## Gaussian densities

`Gaussian.from_covariance(K, mean=None)` takes any square real or complex operator as
the covariance and defaults to zero mean. `log_prob` asks for $(x - \mu)^\mathsf{T} K^{-1} (x - \mu)$ and $\log\det K$ in one
plan, so both read the same factorization. Here the covariance is a diagonal plus a
rank-5 term, and the plan uses the Woodbury identity and the matrix determinant lemma
with a 5 × 5 Cholesky factor; the 200 × 200 matrix is not formed.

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

model = Gaussian.from_covariance(cov, mean=mean, limits=stx.Limits(max_dense_entries=k * k))
log_density = model.log_prob(x, event_axis=-1)
print(log_density.shape)
print(model.log_prob.results(x, event_axis=-1))
```

```text
(3,)
Result(value=(3,) float64, status=(3,) (worst OK))
```

??? success "Checked against SciPy"

    ```python
    reference = multivariate_normal(mean, np.diag(d) + U @ U.T).logpdf(np.asarray(x))
    np.testing.assert_allclose(log_density, reference, rtol=1e-10)
    ```

`log_prob` returns the densities as an array, NaN where an answer failed;
`model.log_prob.results(...)` returns them with their status, as `stx.results` does for
queries. Every method that computes a value works the same way, including `mean`,
`variance`, `sample` and `kl_divergence`, and each takes `errors="raise"`.

An event is a vector of length $n$. By default events are the columns of an
$(n, m)$ array (`event_axis=0`); pass `event_axis=-1` for rows of an array of shape
$(\ldots, n)$, on the constructor or on `log_prob`, `whiten` and `unwhiten`. The model's
`event_axis` also sets the layout of `sample`. `log_prob_terms(x)` returns the queries
`log_prob` asks, so `stx.plan(model.log_prob_terms(x)).explain()` shows the plan before
it runs.

`from_covariance` and `from_precision` promise that the operator is positive definite
unless the rules already infer it. The caller is responsible for this promise (see
[contracts](../concepts/contracts.md)): a covariance that is not positive definite
gives `VIOLATED` and NaN where a Cholesky factorization checks it.

## Precision form and factor reuse

`Gaussian.from_precision(P, mean=mu)` takes a precision, and
`Gaussian.from_precision(P, linear=h)` the canonical form with linear term $h = P\mu$.
`factor()` factors the operator once and returns a new `Gaussian` that holds the
factors. The variances, densities and draws that follow use them instead of factoring
again, as `stx.api.record_plans()` shows.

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

model = Gaussian.from_precision(P, mean=mean, limits=stx.Limits(max_dense_entries=0))
saved = model.factor()
for gaussian in (model, saved):
    with stx.api.record_plans() as recording:
        variance = gaussian.variance()
        density = gaussian.log_prob(x)
        draws = gaussian.sample(jax.random.key(0), num_samples=4)
    print([(repeat.form, len(repeat.locations)) for repeat in recording.duplicate_factorizations])
print(draws.shape)
```

```text
[('sqrt_factor', 3)]
[]
(24, 4)
```

??? success "Checked against a dense computation"

    ```python
    covariance = np.linalg.inv(np.kron(A.matrix, np.diag(B.values)))
    np.testing.assert_allclose(variance, np.diag(covariance), rtol=1e-10)
    reference = multivariate_normal(mean, covariance).logpdf(x)
    np.testing.assert_allclose(density, reference, rtol=1e-10)
    ```

Without `factor()`, each of the three calls computes the same square-root factor of the
precision, and `stx.api.record_plans()` reports the repeat with a remedy. With it, they
share the kept factors. `factor(for_queries=...)` names the kinds of query to keep
factors for, as in core `stx.factor`.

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
    mean=jnp.asarray(mean),
    limits=stx.Limits(max_dense_entries=m * m),
)
posterior = prior.condition(stx.dense(jnp.asarray(H)), jnp.asarray(y), noise=0.1)
print(posterior.mean().shape, posterior.variance().shape)
```

```text
(50,) (50,)
```

??? success "Checked against a dense Kalman update"

    ```python
    S = np.diag(prior_variance)
    gain = S @ H.T @ np.linalg.inv(H @ S @ H.T + 0.1 * np.eye(m))
    np.testing.assert_allclose(posterior.mean(), mean + gain @ (y - H @ mean), rtol=1e-10)
    np.testing.assert_allclose(posterior.variance(), np.diag(S - gain @ H @ S), rtol=1e-10)
    ```

A scalar noise variance can be a traced array. A negative or non-finite one gives
`VIOLATED` and NaN at run time rather than an exception.

A noise so small that forming $P_{\text{post}}$ rounds away the prior precision it adds
to gives `UNRESOLVED` and NaN, with NaN derivatives. With a unit prior and $H = [1, 1]$,
$x_1 - x_2$ keeps its prior variance $2$ however small the noise, so each marginal
variance tends to $1/2$. Noise $10^{-18}$ rounds this away. The posterior is refused
once some coordinate observes more than $1/\sqrt{\varepsilon}$ times its posterior
precision: about $7 \times 10^7$ in float64 and $3 \times 10^3$ in float32, whatever
the scale of a stored $H$. The check reads the diagonal of the posterior covariance
exactly. Limits that forbid it, as for an operator known only by its action, leave the
posterior unchecked.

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
    mean=jnp.zeros(n),
    limits=stx.Limits(max_dense_entries=n * n),
)
H = stx.dense(jnp.ones((1, n)))  # the constraint sum(x) = 1
posterior = prior.condition(H, jnp.array([1.0]))  # noise=None: exact
draws = posterior.sample(jax.random.key(0), num_samples=4)
print(np.round(np.asarray(draws.sum(axis=0)), 12), np.round(float(posterior.mean().sum()), 12))
```

```text
[1. 1. 1. 1.] 1.0
```

## Singular covariances

`Gaussian.from_low_rank(B, mean=mu, rank=r)` is the law of $\mu + B z$ for a standard
normal $z$. Its covariance $B B^{\mathsf H}$ has rank $r$, which may be less than the
dimension $n$, and the law lives on the affine support $\mu + \operatorname{range}(B)$.
Structax adds no jitter. The density is taken on the support:

$$
\log p(x) = -\tfrac12 \left( \lVert B^{+}(x - \mu) \rVert^2
  + \log \operatorname{pdet}(B B^{\mathsf H}) + r \log 2\pi \right).
$$

The pseudoinverse, the log pseudo-determinant and the membership test share one thin
SVD of $B$, so neither the $n \times n$ covariance nor $B^{\mathsf H} B$ is formed. The
columns of $B$ may be redundant and its singular values may repeat. `rank` is a promise
that `B` has exactly that rank, and it defaults to the smaller dimension of `B`.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(7)
n, r = 100, 3
B = jnp.asarray(rng.standard_normal((n, r)) @ rng.standard_normal((r, 5)))  # 5 columns, rank 3
law = Gaussian.from_low_rank(B, mean=jnp.ones(n), rank=r)

x = law.sample(jax.random.key(0))
inside, outside = law.log_prob.results(x), law.log_prob.results(x.at[0].add(1e-3))
print(inside.status_name, outside.status_name, outside.value)

H = stx.dense(jnp.asarray(rng.standard_normal((4, n))))
posterior = law.condition(H, jnp.zeros(4), noise=0.1)
print(posterior.rank, posterior.support_factor.shape)
```

```text
OK VIOLATED nan
3 (100, 3)
```

??? success "Checked against the density in support coordinates"

    ```python
    U = np.linalg.svd(np.asarray(B))[0][:, :r]
    c, S = U.T @ (np.asarray(x) - 1), U.T @ np.asarray(B @ B.T) @ U
    reference = -0.5 * (c @ np.linalg.solve(S, c) + np.linalg.slogdet(S)[1] + r * np.log(2 * np.pi))
    np.testing.assert_allclose(inside.value, reference, rtol=1e-10)
    ```

A point outside the support has density zero. Its log density is not a finite number, so
the value is NaN with status `VIOLATED`, and so are its gradient and its tangent. Other
events of the same batch are not affected.

The test compares the part of $x - \mu$ outside the support with the rounding error of
$x - \mu$ itself, so a large mean does not hide a displacement. Rounding can leave the
question open when $B$ is ill conditioned, or when $x$ and $\mu$ are stored with few
digits left for their difference. The status is then `UNRESOLVED`. Center data whose mean
is far larger than its spread before you store it.

`condition`, `marginal`, `pushforward` and `sample` work on singular laws.
Conditioning with noise keeps the rank and the support. The posterior is `UNRESOLVED`
when rounding of $HB$, of $H\mu$ or of a product with the noise precision could change it.
That happens when large terms of these products cancel, or when an observation is so
precise that rounding would count as data in the directions it leaves free. The products
are formed in the widest precision among $B$, $H$, $\mu$, $y$ and the noise. A map given
only by its action keeps its own precision.

A column of $y$ that fails leaves the means of the other columns unchanged, and gradients
that depend on the failed mean are NaN. The variance is shared by all columns, so
`variance()` is NaN as soon as one of them fails.

`kl_divergence` needs two laws on the same support, since it is infinite otherwise.
Different ranks raise `ValueError`. Supports of equal rank that differ are `VIOLATED`, and
supports too ill conditioned to compare at the working precision are `UNRESOLVED`.
`whiten` and `wasserstein2_squared` need a positive definite covariance.

Derivatives hold the rank fixed. The volume term has the differential
$2 \operatorname{Re} \operatorname{tr}(B^{+}\, dB)$, which is finite at repeated singular
values. Second derivatives of these densities raise `Unsupported`.

## Draws

`sample(key, num_samples=m)` returns $m$ draws as columns, or as rows for a model
built with `event_axis=-1`. The square root is the one the plan
chooses for the covariance. For a fixed model, plan and number of draws, the same key
gives the same draws.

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
model = Gaussian.from_covariance(stx.dense(jnp.asarray(covariance)), mean=jnp.ones(3))

key = jax.random.key(0)
draws = model.sample(key, num_samples=100_000)
again = model.sample(key, num_samples=100_000)

np.testing.assert_allclose(np.mean(draws, axis=1), np.ones(3), atol=0.03)
np.testing.assert_allclose(np.cov(draws), covariance, atol=0.05 * np.abs(covariance).max())
print(draws.shape, bool((draws == again).all()))
```

```text
(3, 100000) True
```

## Rényi divergence

For Gaussian laws $P$ and $Q$, `p.renyi_divergence(q, alpha)` computes
$D_\alpha(P\Vert Q)=\log\int p^\alpha q^{1-\alpha}\,dx/(\alpha-1)$.
Use a finite positive real order fixed during tracing. At order one the method
evaluates the KL limit. It returns one value per mean channel.

Write $M=(1-\alpha)\Sigma_P+\alpha\Sigma_Q$ and $d=\mu_P-\mu_Q$.
For real laws and $\alpha\ne 1$ the result is

$$
\frac12\left[\alpha d^\mathsf{T} M^{-1}d+
\frac{\log\det M-(1-\alpha)\log\det\Sigma_P-\alpha\log\det\Sigma_Q}
{1-\alpha}\right].
$$

For proper complex laws use the conjugate transpose and omit the factor $1/2$.
Both covariance and precision inputs are supported. Diagonal pairs stay diagonal.
Other pairs require dense covariance entries within each law's formation limit.
The method refuses explicit affine-support laws.

Above order one the integral exists exactly when $M$ is positive definite.
For instance, at order two, a scalar variance of two under $P$ and one under $Q$
gives $M=0$. Call `p.renyi_divergence.results(q, 2)` to inspect the failure.
A nonintegrable or numerically unresolved mixture gives a non-OK status and NaN
for the value and derivatives.

## Expectations and distances

`expected_quadratic_form(Q, linear=A, offset=b)` is

$$
\mathbb E\big[(A x - b)^{\mathsf H} Q (A x - b)\big]
= (A\mu - b)^{\mathsf H} Q (A\mu - b) + \operatorname{tr}(Q A K A^{\mathsf H}),
$$

asked as one bundle of queries that shares its factors. Pass `key=` and `method=`,
such as `method=stx.methods.Hutchinson(num_probes=64)`, to estimate the trace instead.
`wasserstein2_squared(other)` is the squared 2-Wasserstein distance between real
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
p = Gaussian.from_covariance(stx.dense(jnp.asarray(K1)), mean=jnp.asarray(mu1))
q = Gaussian.from_covariance(stx.dense(jnp.asarray(K2)), mean=jnp.asarray(mu2))

A = rng.standard_normal((m, n))
weights = rng.uniform(1.0, 2.0, m)
Q = stx.diag(jnp.asarray(weights), stx.positive_definite)
c = rng.standard_normal(m)
risk = p.expected_quadratic_form(Q, linear=stx.dense(jnp.asarray(A)), offset=jnp.asarray(c))
w2 = p.wasserstein2_squared(q)
print(bool(risk > 0), bool(w2 > 0))
```

```text
True True
```

??? success "Checked against the closed forms"

    ```python
    r, W = A @ mu1 - c, np.diag(weights)
    np.testing.assert_allclose(risk, r @ W @ r + np.trace(W @ A @ K1 @ A.T), rtol=1e-10)
    root = sqrtm(sqrtm(K1) @ K2 @ sqrtm(K1)).real
    expected = np.sum((mu1 - mu2) ** 2) + np.trace(K1 + K2 - 2 * root)
    np.testing.assert_allclose(w2, expected, rtol=1e-8)
    ```

## Student-t

`StudentT.from_scale(df, scale, loc=loc)` takes the positive definite scale matrix
$S$. Use `StudentT.from_inverse_scale(df, inverse_scale, loc=loc)` when you have
$S^{-1}$. Both constructors default to zero location. The density reuses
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

limits = stx.Limits(max_dense_entries=4)
model = StudentT.from_scale(4.0, scale, loc=jnp.asarray(loc), limits=limits)
answer = model.log_prob.results(jnp.asarray(x))
print(answer.status_name, model.variance.results().status_name)
```

```text
OK OK
```

??? success "Checked against SciPy"

    ```python
    reference = multivariate_t(loc, np.diag(d) + U @ U.T, df=4.0).logpdf(x)
    np.testing.assert_allclose(answer.value, reference, rtol=1e-10)
    ```

For `df > 1`, the mean equals the location. For `df > 2`, the covariance is
$\frac{\mathrm{df}}{\mathrm{df}-2} S$. Calling `mean()` or `variance()` at or below its
threshold gives `VIOLATED`.

| `Gaussian` / `StudentT` | Returns |
|---|---|
| `mean()` | The mean, using a solve for a Gaussian in canonical form |
| `variance()` | The diagonal of the covariance |
| `log_prob(x)` | Log density of each event |
| `log_prob_terms(x)` | The queries `log_prob` asks, for `stx.plan` |
| `sample(key, num_samples=None)` | One draw, or `num_samples` draws |
| `factor(for_queries=None)` | A copy that holds the factors of its operator |
| `condition(H, y, noise=R)` | The posterior `Gaussian` given $y = Hx + \varepsilon$; exact with `noise=None` (Gaussian only) |
| `expected_quadratic_form(Q, linear=A, offset=b, key=None, method=None)` | $\mathbb E[(Ax - b)^{\mathsf H} Q (Ax - b)]$ (Gaussian only) |
| `renyi_divergence(other, alpha)` | Rényi divergence for positive definite Gaussians |
| `kl_divergence(other)`, `wasserstein2_squared(other)` | $\mathrm{KL}(p \Vert q)$; $W_2^2(p, q)$ (Gaussian only) |
| `condition_on_coordinates(indices, values)` | The conditional of the other coordinates (Student-t only) |

The [Gaussian models example](../examples/gaussian-models.md) builds a joint precision,
samples from it and conditions it, and the [API reference](../reference/distributions.md)
lists every method.

## Configuration and event layout

Gaussian and Student-t factories accept `method`, `rules`, `limits`, `verify_residuals` and
`errors`. Use `limits=stx.Limits(working_dtype="float64")` to set the working
precision without modifying the supplied arrays. `verify_residuals=False` disables optional solve
residual checks, while numerical failures and violated promises still produce a
non-`OK` status and NaN. `errors="raise"` on a constructor makes every method raise on
a failed answer.

`event_axis=0`, the default, reads events as columns; `event_axis=-1` reads them as
rows, including for square `(n, n)` inputs. `log_prob`, `whiten` and `unwhiten` also
accept an override. The density has the input shape with the event axis removed.
Whitening preserves the entire input layout.

A mean, canonical linear term, or Student-t location can have shape `(n, D)`.
The `D` columns describe independent output channels sharing one covariance or scale.
After removing the event axis, the first remaining axis must have size `D`; any
following axes enumerate repeated observations. Thus `log_prob` of `(n, D, count)`
returns `(D, count)`, and `sample(key, num_samples=count)` returns `(n, D, count)`.
Without `num_samples`, sampling returns the same shape as the mean. Marginal variance
is reported once as `(n,)`, since every channel shares it.

`method` accepts a method or a mapping from query classes to methods, for example
`{stx.queries.Apply: stx.methods.CG(), stx.queries.LogDet: stx.methods.SLQ(num_probes=32),
stx.queries.DiagonalEntries: stx.methods.XDiag(num_probes=32)}`. Solves use the application
policy, determinants the determinant policy, and variances the diagonal policy.
Randomized query policies need an explicit `key=` on `log_prob`, `log_prob_terms`,
`variance` and `kl_divergence`; sampling always needs a key. Reusing a key reproduces
the estimate. A single `CG`, `MINRES` or `GMRES` configures solves, `SLQ` configures
determinants, and `XDiag` configures variances. `Lanczos` configures sampling and
whitening through core matrix-function actions. Unconfigured quantities use the
core's exact planner.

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

`pushforward(A, offset=None)` returns the law of `A x + offset`. `marginal(indices)`
selects coordinates in the requested order. `predict(H, noise=R, offset=None)` includes
independent observation noise; it also accepts `noise_precision=W`.
`cross_covariance(A, B)` returns the operator `A @ covariance @ B.H`, and omitting `B`
returns `A @ covariance`. These expressions preserve structure and remain usable with
core queries.

`whiten(x)` maps to unit-covariance coordinates and `unwhiten(z)` reverses the map.
`kl_divergence(other)` returns `KL(self || other)`. `density_product(other)` returns
`(fused, log_Z)`, with
`self.log_prob(x) + other.log_prob(x) == log_Z + fused.log_prob(x)`.

Noisy conditioning takes one of `noise` and `noise_precision`, and needs a positive
definite prior; with neither, conditioning is exact. Either can be an operator, a
positive scalar, or `stx.positive_scalar(s)`. A precision operator may have zero
diagonal weights to omit observations. When the covariance exposes a square-root
factor `L`, conditioning uses `L @ inv(I + (H @ L).H @ W @ (H @ L)) @ L.H`; other cases
retain the structured information-form update. The limits apply to every query.

### Sequential observations

Call `prior.online()` once on a full-rank Gaussian. Each `condition` returns a
new state. The mean keeps its original shape, either `(n,)` or `(n, D)`, so a
block of m observations needs data of shape `(m,)` or `(m, D)` respectively.
The same code works in an eager loop or inside a JAX scan. To remove observations
later, start with `prior.online(max_observations=K)` and call `state.remove(index)`, as in
[reusable observation slots](../reference/distributions.md#reusable-observation-slots).

```python
import numpy as np
import structax as stx
from structax.distributions import Gaussian

state = Gaussian.from_covariance(stx.dense(np.eye(2))).online()
H = stx.dense(np.array([[1.0, 1.0]]))
for y in (3.0, np.nan, 2.0):
    candidate = state.condition(H, np.array([y]), noise=1.0)
    state = stx.recover(candidate, state)
prediction = state.predict(H, noise=1.0)
```

Supply exactly one of `noise=` and `noise_precision=` when conditioning.
Use zero precision for a missing observation, or `stx.diag(weights)` with zeros
for missing rows. Their data can be NaN. A failed update stays failed unless
you roll it back. The stored scalar `state.status` covers all D channels together.
Use `vmap` over separate streams for independent rollback.

By default the state stores the mean and a dense covariance root, which needs
room for n² entries under the prior's limits. Potter’s square-root update takes
O(m n²) work for m independent rows and requires no factorization per row.
It works best for small increments (m ≪ n). For dense blocks with roughly n
rows or more, prefer batch `Gaussian.condition`. Correlated noise also requires
a factorization of the m × m noise matrix.

For each independent or whitened row, the gain is its predicted signal
variance times its noise precision. A diffuse prior can give a large gain.
The dense update requires finite gains up to `eps ** -0.75`, where `eps` is
machine epsilon for the working precision. Larger gains give `UNRESOLVED`
to limit roundoff when reconstructing the covariance from its root.
A precise observation of a combination can still leave individual coordinates
uncertain. Once all rows have been applied, the update returns `UNRESOLVED`
if any coordinate's total observed precision in the block times its final
posterior variance exceeds `eps ** -0.5`.

This check reads one `condition` call at a time, so its verdict depends on how the
rows are grouped. Take a unit prior on two coordinates in float32:

| Rows | Noise | One row per call | Both rows in one call |
| --- | --- | --- | --- |
| `[1, 1]`, then `[1, -1]` | `1e-4` | `UNRESOLVED` at the first row | `OK` |
| `[1, 1]` twice | `2e-4` | `OK` | `UNRESOLVED` |

In the first case the state after one row is itself poorly resolved, and only the
second row repairs it. Pass rows that resolve each other in the same call. In the
second case each call stays below the limit, and precision from earlier calls is
not counted.

A long stream can therefore accumulate more precision than one block may carry.
The state keeps a root `S` of the covariance, so the mean, the coordinate variances
and noisy predictions stay accurate. The variance of the repeated combination
gradually loses relative accuracy. After 10,000 rows `[1, 1]` in float32, its error
is a few tenths of a percent at noise 1 and about 10% at noise 0.01. Use float64 for
longer or more precise streams.

`as_gaussian()` forms `S @ S.H`, whose entries are rounded, and can lose that
combination entirely. `log_prob` on the online state looks for such a loss. It
derives four candidate combinations `v` from fixed starting vectors, and returns
`UNRESOLVED` with NaN derivatives if the variance of any of them under `S` is at most
`4 * eps` times the sum of its coordinates' contributions `abs(v[j]) ** 2 * variance[j]`.
A covariance that rounding has made indefinite can report `VIOLATED` instead. In either
case the state itself stays `OK`, so the stream can continue.

The candidates come from one O(n²) solve with the factor that the density already
uses. They find a typical lost combination, but `OK` does not certify that every
combination was kept, which would take another O(n³) decomposition. The check can miss
a combination nearly orthogonal to all four starting vectors, or several nearly lost
ones at once. The law from `as_gaussian()` does not run it.

These limits assume products rounded as float32. On recent NVIDIA GPUs, JAX may use
TF32 for float32 and complex64 products by default, which keeps 10 fraction bits.
Densities of sharp float32 posteriors are then less accurate, even where they are
`OK`. Set `jax.config.update("jax_default_matmul_precision", "highest")` for these.

For a diagonal prior, pass `observation_like=stx.selection(indices, n)` to use
linear storage with independent noise. A banded precision also supports local rows
such as `stx.dense(coefficients) @ stx.selection(indices, n)`. Only the template's
structure matters. Indices can move, but a coupling outside the band, including
one introduced by correlated noise, gives `VIOLATED`.

`predict` returns an observation law and leaves the state unchanged. Omit both
noise arguments for a noiseless pushforward, or supply strictly positive
definite noise or precision. There is no time transition. Use `mean`,
`variance`, `log_prob` and `sample` directly, or call `as_gaussian()` for the
other Gaussian queries.

### Student-t conditioning

`StudentT.marginal(indices)` preserves the degrees of freedom.
`StudentT.condition_on_coordinates(indices, values)` conditions on those coordinates
and returns the remaining coordinates in ascending order. It adds the observed
dimension to the degrees of freedom and scales the Schur complement by the residual
quadratic. NumPy and PyTorch samples accept integer seeds or their native generators;
JAX accepts integer seeds or random keys.

Constructors accept `rules=` for custom reductions, and `factor()` preserves that rule
set unless another is supplied. Unsupported method settings fail at construction. The
standard error reported by a real Gaussian log density is half the log-determinant
standard error when the quadratic term is exact.
