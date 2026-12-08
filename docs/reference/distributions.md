# Distributions

`structax.distributions` gives Gaussian and Student-t distributions whose covariance,
precision or scale is any Structax operator. Densities, moments, draws and conditioning
become queries on that operator. Core Structax never imports this module.

Guide → [Distributions](../guide/distributions.md)

## Summary

| Symbol | Returns |
|---|---|
| [`Gaussian.from_covariance`](#structax.distributions.Gaussian.from_covariance)`(K, mean)`, [`from_precision`](#structax.distributions.Gaussian.from_precision)`(P, mean=)`, [`from_low_rank`](#structax.distributions.Gaussian.from_low_rank) | $\mathcal N(\mu, K)$; $\mathcal N(\mu, P^{-1})$, or the canonical form with $h = P\mu$; the law of $\mu + F z$, possibly degenerate |
| [`log_prob`](#structax.distributions.Gaussian.log_prob)`(x)`, [`mean`](#structax.distributions.Gaussian.mean)`()`, [`variance`](#structax.distributions.Gaussian.variance)`()` | Log density of each event; $\mu$; $\operatorname{diag} K$ |
| [`sample`](#structax.distributions.Gaussian.sample)`(key, count=)` | $\mu + S z$ for the root $S$ the plan chose |
| [`condition`](#structax.distributions.Gaussian.condition)`(H, y, noise=R)` | The posterior given $y = H x + \varepsilon$, $\varepsilon \sim \mathcal N(0, R)$; with `noise=None`, given $H x = y$ exactly |
| [`condition_step`](#structax.distributions.Gaussian.condition_step), [`to_precision_dense`](#structax.distributions.Gaussian.to_precision_dense) | One fixed-shape update inside `lax.scan`, and the dense state it carries |
| [`pushforward`](#structax.distributions.Gaussian.pushforward)`(A, offset)`, [`marginal`](#structax.distributions.Gaussian.marginal)`(indices)`, [`predict`](#structax.distributions.Gaussian.predict)`(H, noise=)` | The law of $A x + c$; of $x_I$; of $H x + \varepsilon$ |
| [`cross_covariance`](#structax.distributions.Gaussian.cross_covariance)`(A, B)` | $A K B^{\mathsf H}$ as an operator |
| [`expected_quad`](#structax.distributions.Gaussian.expected_quad)`(Q, linear=A, offset=b, key=, method=)` | $\mathbb E[(Ax - b)^{\mathsf H} Q (Ax - b)]$ |
| [`kl_divergence`](#structax.distributions.Gaussian.kl_divergence)`(other)` | $\mathrm{KL}(p \,\Vert\, q)$ |
| [`wasserstein2_squared`](#structax.distributions.Gaussian.wasserstein2_squared)`(other)` | $W_2^2 = \lVert \mu_1 - \mu_2 \rVert^2 + \operatorname{tr} K_1 + \operatorname{tr} K_2 - 2 \operatorname{tr}(K_1^{1/2} K_2 K_1^{1/2})^{1/2}$ |
| [`multiply`](#structax.distributions.Gaussian.multiply)`(other)` | The normalized product and $\log Z$ |
| [`whiten`](#structax.distributions.Gaussian.whiten)`(x)`, [`unwhiten`](#structax.distributions.Gaussian.unwhiten)`(z)` | $S^{-1}(x - \mu)$ and $\mu + S z$ |
| [`factor`](#structax.distributions.Gaussian.factor)`(serve=)` | A copy that keeps the factors of its operator |
| [`StudentT.from_scale`](#structax.distributions.StudentT.from_scale)`(df, S, loc=)`, [`from_inverse_scale`](#structax.distributions.StudentT.from_inverse_scale) | Multivariate $t_\nu(\mu, S)$ from $S$ or $S^{-1}$ |
| [`StudentT.condition_on`](#structax.distributions.StudentT.condition_on)`(indices, values)` | The conditional $t$ of the remaining coordinates |

## Gaussian

::: structax.distributions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Gaussian]

## Student-t

::: structax.distributions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [StudentT]
