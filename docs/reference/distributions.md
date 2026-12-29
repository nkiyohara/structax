# Distributions

`stx.distributions` gives Gaussian and Student-t distributions whose covariance,
precision or scale is a Structax operator. Densities, moments, draws and conditioning
are queries on that operator, so `log_prob`, `condition` and `sample` are planned from
the structure of a Kronecker, banded or diagonal-plus-low-rank covariance.

Guide → [Distributions](../guide/distributions.md)

Events sit on axis 0 by default. Pass `event_axis=-1` for row events: `log_prob` then
reads each row as an event, and `sample` returns draws with the events last, so
`log_prob(sample(...))` reads each draw back as one event either way. Each method
returns values, with failures handled by `errors=`; call `method.results(...)`, as in
`g.log_prob.results(x)`, to keep the status.

## Summary

| Symbol | Returns |
|---|---|
| [`Gaussian.from_covariance`](#structax.distributions.Gaussian.from_covariance)`(K, mean)`, [`from_precision`](#structax.distributions.Gaussian.from_precision)`(P, mean=)`, [`from_low_rank`](#structax.distributions.Gaussian.from_low_rank)`(B, mean=, rank=r)` | $\mathcal N(\mu, K)$; $\mathcal N(\mu, P^{-1})$; the law of $\mu + B z$, singular when $r < n$ |
| [`log_prob`](#structax.distributions.Gaussian.log_prob)`(x)`, [`mean`](#structax.distributions.Gaussian.mean)`()`, [`variance`](#structax.distributions.Gaussian.variance)`()` | Log density of each event; $\mu$; $\operatorname{diag} K$ |
| [`sample`](#structax.distributions.Gaussian.sample)`(key, num_samples=)` | $\mu + S z$ for the covariance root $S$ the plan chose |
| [`condition`](#structax.distributions.Gaussian.condition)`(H, y, noise=R)` | The posterior given $y = H x + \varepsilon$, $\varepsilon \sim \mathcal N(0, R)$; with `noise=None`, given $H x = y$ exactly |
| [`Gaussian.online`](#structax.distributions.Gaussian.online)`(observation_like=, max_observations=)` | An immutable [`OnlineGaussian`](#structax.distributions.OnlineGaussian) with a fixed storage layout |
| [`OnlineGaussian.condition`](#structax.distributions.OnlineGaussian.condition)`(H, y, noise=R)` | The updated state, with one stored `status` for all channels |
| [`OnlineGaussian.remove`](#structax.distributions.OnlineGaussian.remove)`(index)` | A new state with the specified observation slots free for reuse |
| [`OnlineGaussian.predict`](#structax.distributions.OnlineGaussian.predict)`(H, noise=R)`, [`as_gaussian`](#structax.distributions.OnlineGaussian.as_gaussian)`()` | The observation law or the current state as a Gaussian |
| [`pushforward`](#structax.distributions.Gaussian.pushforward)`(A, offset)`, [`marginal`](#structax.distributions.Gaussian.marginal)`(indices)`, [`predict`](#structax.distributions.Gaussian.predict)`(H, noise=)` | The law of $A x + c$; of $x_I$; of $H x + \varepsilon$ |
| [`cross_covariance`](#structax.distributions.Gaussian.cross_covariance)`(A, B)` | $A K B^{\mathsf H}$ as an operator |
| [`expected_quadratic_form`](#structax.distributions.Gaussian.expected_quadratic_form)`(Q, linear=A, offset=b)` | $\mathbb E[(Ax - b)^{\mathsf H} Q (Ax - b)]$ |
| [`kl_divergence`](#structax.distributions.Gaussian.kl_divergence)`(other)` | $\mathrm{KL}(p \,\Vert\, q)$; singular laws need equal supports |
| [`renyi_divergence`](#structax.distributions.Gaussian.renyi_divergence)`(other, alpha)` | $D_\alpha(p\Vert q)$ for positive definite laws, with KL at order one and a checked integrability condition |
| [`wasserstein2_squared`](#structax.distributions.Gaussian.wasserstein2_squared)`(other)` | $W_2^2 = \lVert \mu_1 - \mu_2 \rVert^2 + \operatorname{tr} K_1 + \operatorname{tr} K_2 - 2 \operatorname{tr}(K_1^{1/2} K_2 K_1^{1/2})^{1/2}$ |
| [`density_product`](#structax.distributions.Gaussian.density_product)`(other)` | The normalized product of two densities and $\log Z$ |
| [`whiten`](#structax.distributions.Gaussian.whiten)`(x)`, [`unwhiten`](#structax.distributions.Gaussian.unwhiten)`(z)` | $S^{-1}(x - \mu)$ and $\mu + S z$ |
| [`factor`](#structax.distributions.Gaussian.factor)`(for_queries=)` | A copy that keeps the factors of its operator |
| [`StudentT.from_scale`](#structax.distributions.StudentT.from_scale)`(df, S, loc=)`, [`from_inverse_scale`](#structax.distributions.StudentT.from_inverse_scale) | Multivariate $t_\nu(\mu, S)$ from $S$ or $S^{-1}$ |
| [`StudentT.condition_on_coordinates`](#structax.distributions.StudentT.condition_on_coordinates)`(indices, values)` | The conditional $t$ of the remaining coordinates |

::: structax.distributions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Gaussian

::: structax.distributions.Gaussian
    options:
      heading_level: 3
      show_root_full_path: false

## Online Gaussian

### Reusable observation slots

Use `prior.online(max_observations=K)` to retain up to `K` rows. The capacity
must be a positive integer. The state keeps the prior operator and solves a
$K \times K$ Woodbury system. Allow at least $K^2$ dense entries in
`Limits`. The row buffers use $O(K n)$ storage for an event of size $n$.
The array shapes and PyTree definition stay fixed, including inside a scan.

`condition(H, y, noise=R)` puts the rows of `H` into the lowest free slots in
order. Each row occupies one slot, including a row with zero noise precision.
`state.active` is the Boolean mask in slot order and `state.count` is the
number of occupied slots. A full state keeps its rows until you remove them.

`state.remove(index)` accepts a zero-based integer, a nonempty list or tuple
of integers, or a scalar or one-dimensional integer array. Slots keep their
indices. Removing a row from a correlated block retains the principal
submatrix of the noise covariance for the remaining rows. Each call to
`condition` supplies an independent noise block.

```python
import numpy as np
import structax as stx
from structax.distributions import Gaussian

prior = Gaussian.from_covariance(stx.diag(np.ones(8)))
state = prior.online(max_observations=2)
H = stx.dense(np.eye(2, 8))
state = state.condition(H, np.array([1.0, 2.0]), noise=1.0)
state = state.remove(0)
row = stx.dense(np.ones((1, 8)))
candidate = state.condition(row, np.array([3.0]), noise=0.5)
state = stx.recover(candidate, state)  # reuse slot 0 if the update succeeds
```

Overflow, repeated indices, unoccupied slots and indices outside
`[0, K)` set `Status.VIOLATED` for the whole operation. The window computes
each variance by subtracting a correction from the prior variance. To limit
cancellation, it reports `Status.UNRESOLVED` if a posterior variance is
nonpositive or falls below $\sqrt{\epsilon}$ times its prior variance, where
$\epsilon$ is machine precision. Readouts follow `errors=`.
Use `stx.recover(candidate, state)` to keep the previous state on
failure. An empty request or incompatible shape raises `ValueError`.
With the default `max_observations=None`, the stream keeps its original
square-root or information layout and `remove` raises `ValueError`.

::: structax.distributions.OnlineGaussian
    options:
      heading_level: 3
      show_root_full_path: false

## Student-t

::: structax.distributions.StudentT
    options:
      heading_level: 3
      show_root_full_path: false
