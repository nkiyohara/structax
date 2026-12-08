# Gaussian models: mean, variances, draws and evidence from one factor

Many Gaussian models are written in precision form: a sparse precision $P$ and a
linear term $b$ give the posterior $\mathcal{N}(P^{-1} b,\, P^{-1})$. The quantities you
want from it are

$$
\mu = P^{-1} b, \qquad \operatorname{diag}(P^{-1}), \qquad
\mu + L^{-\top} \xi \ \ (P = L L^\top,\ \xi \sim \mathcal{N}(0, I)), \qquad \log\det P,
$$

and every one of them comes from the same Cholesky factor of $P$. Ask for them in one
call and Structax factors $P$ once, reads the variances off the factor by selected
inversion, and never forms $P^{-1}$.

**You'll use:** `stx.banded`, the queries `stx.solve`, `stx.diagonal(stx.inv(...))`,
`stx.sample` and `stx.logdet` ([Operators and queries](../guide/operators-and-queries.md)),
shared factors in `stx.explain` ([Planning and limits](../guide/planning-and-limits.md)),
and `structax.implicit.minimize` ([Derivatives](../guide/derivatives.md)).

## A smoothing spline in precision form

Smooth $n = 10{,}000$ noisy samples of a curve, about 30% of them observed, with a
second-difference prior: $P = \tau D^\top D + \operatorname{diag}(w)$, where $D$ takes
second differences and $w_i = 1/\sigma^2$ at the observed points and $0$ elsewhere.
$P$ is pentadiagonal.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, tau, sigma = 10_000, 1e4, 0.3
t = np.linspace(0.0, 1.0, n)
observed = rng.uniform(size=n) < 0.3
y = np.where(observed, np.sin(12 * t) + sigma * rng.normal(size=n), 0.0)
w = observed / sigma**2

# P = tau DᵀD + diag(w), stored by its five diagonals.
d0 = tau * np.r_[1, 5, np.full(n - 4, 6), 5, 1] + w
d1 = tau * np.r_[-2, np.full(n - 3, -4), -2]
d2 = tau * np.ones(n - 2)
P = stx.banded((d2, d1, d0, d1, d2), (-2, -1, 0, 1, 2), stx.positive_definite)
b = w * y
key = jax.random.key(0)

queries = (
    stx.solve(P, b),
    stx.diagonal(stx.inv(P)),
    stx.sample(stx.inv(P), key, count=3),
    stx.logdet(P),
)
results = stx.compute(queries, limits=stx.Limits(form=0))
mean, variance, centered, logdet = (result.unwrap() for result in results)
draws = mean[:, None] + centered
print(stx.explain(queries, names={P: "P"}, limits=stx.Limits(form=0), brief=True))
```

```text
solve(P, y)
  through_a_form  (P)
    banded_cholesky  (P)  [shared by solve(P, y), diagonal(inv(P)), sample(inv(P)), logdet(P)]
    apply_product  (P)
      solve_banded_triangular  (the root of P)
      solve_banded_triangular  (the root of P, adjoint)
diagonal(inv(P))
  through_a_form  (inv(P))
    banded_cholesky  (P)  [shared]
    selected_inversion  (P)
sample(inv(P))
  sample_from_root  (inv(P))
    root_inverse  (inv(P))
      banded_cholesky  (P)  [shared]
    solve_banded_triangular  (the root of P, adjoint)
logdet(P)
  through_a_form  (P)
    banded_cholesky  (P)  [shared]
    logdet_congruent  (P)
      logabsdet_banded_triangular  (the root of P)
        diagonal_structured  (the root of P)
        logabsdet_leaf  (within the root of P)
```

**What Structax did.** One banded Cholesky factor $P = LL^\top$ serves all four
queries; the tree marks it `[shared by …]` once and `[shared]` after. The mean is two
banded triangular solves. The variances come from selected inversion, which computes
only the entries of $P^{-1}$ inside the band of $L$, in $O(n)$. A draw from
$\mathcal{N}(0, P^{-1})$ is one adjoint triangular solve $L^{-\top}\xi$. The dense
$P^{-1}$ would have $10^8$ entries.

??? success "The same by hand, with SciPy's banded Cholesky"

    The mean, the log determinant and the draws from `scipy.linalg.cholesky_banded`
    with the same normal deviates. Variances are checked at five random points by
    solving with a unit vector, the slow way to read one diagonal entry of $P^{-1}$.

    ```python
    import scipy.linalg

    upper = scipy.linalg.cholesky_banded(np.stack([np.r_[0, 0, d2], np.r_[0, d1], d0]))
    xi = np.asarray(jax.random.normal(key, (n, 3)))
    np.testing.assert_allclose(mean, scipy.linalg.cho_solve_banded((upper, False), b))
    np.testing.assert_allclose(logdet, 2 * np.log(upper[2]).sum())
    np.testing.assert_allclose(centered, scipy.linalg.solve_banded((0, 2), upper, xi))

    points = rng.choice(n, 5, replace=False)
    units = np.zeros((n, 5))
    units[points, np.arange(5)] = 1.0
    columns = scipy.linalg.cho_solve_banded((upper, False), units)
    np.testing.assert_allclose(variance[points], columns[points, np.arange(5)])
    ```

## A Laplace approximation for binary data

Let a latent curve $z$ have a zero-mean Gaussian prior with tridiagonal precision $Q$,
and observe $y_i \sim \operatorname{Bernoulli}(\operatorname{sigmoid}(z_i))$. At the
posterior mode $z^\star$, the Hessian of the negative log posterior is
$P = Q + \operatorname{diag}(p(1 - p))$ with $p = \operatorname{sigmoid}(z^\star)$. The
Laplace approximation is $\mathcal{N}(z^\star, P^{-1})$, and its estimate of the log
evidence is

$$
\log p(y) \approx \log p(y \mid z^\star) - \tfrac12 z^{\star\top} Q z^\star
+ \tfrac12\left(\log\det Q - \log\det P\right).
$$

`implicit.minimize` finds the mode by Newton steps with the structured Hessian. One
plan then returns the marginal variances, posterior draws and both log determinants.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.implicit import minimize

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
n = 2000
latent = np.cumsum(rng.normal(scale=0.2, size=n))
y = jnp.asarray(rng.uniform(size=n) < 1 / (1 + np.exp(-latent)), dtype=float)
main, off = jnp.full(n, 2.05), jnp.full(n - 1, -1.0)  # the prior precision Q


def precision(diagonal):
    return stx.banded((off, diagonal, off), (-1, 0, 1), stx.positive_definite)


def objective(z, y):
    prior = 0.5 * main @ (z**2) + off @ (z[:-1] * z[1:])
    return prior + jnp.sum(jnp.logaddexp(0.0, z) - y * z)


def hessian(z, y):
    p = jax.nn.sigmoid(z)
    return precision(main + p * (1 - p))


limits = stx.Limits(form=0)
mode = minimize(objective, jnp.zeros(n), y, hessian=hessian, limits=limits).unwrap()
Q, P = precision(main), hessian(mode, y)
key = jax.random.key(4)
queries = (
    stx.diagonal(stx.inv(P)),
    stx.sample(stx.inv(P), key, count=3),
    stx.logdet(P),
    stx.logdet(Q),
)
variance, centered, logdet_p, logdet_q = (r.unwrap() for r in stx.compute(queries, limits=limits))
log_evidence = -objective(mode, y) + (logdet_q - logdet_p) / 2
draws = mode[:, None] + centered
print(f"log evidence ≈ {log_evidence:.4f}")
```

```text
log evidence ≈ -681.5168
```

**What Structax did.** Each Newton step of `minimize` solved with the tridiagonal
Hessian by a banded Cholesky factor. After the mode, the variances, the draws and
$\log\det P$ shared one factor of $P$; $\log\det Q$ took its own. A draw
$z^\star + L^{-\top}\xi$ is also the perturb-and-MAP sample: the maximizer of the log
posterior's quadratic approximation after adding the linear perturbation $L\xi$.

??? success "Checked against a dense Newton fit"

    At $n = 2000$ the dense matrices are still cheap.

    ```python
    from scipy.special import expit

    q = np.diag(np.asarray(main)) + np.diag(np.asarray(off), 1) + np.diag(np.asarray(off), -1)
    z = np.zeros(n)
    for _ in range(50):
        p = expit(z)
        step = np.linalg.solve(q + np.diag(p * (1 - p)), q @ z + p - np.asarray(y))
        z -= step
        if np.abs(step).max() < 1e-13:
            break
    p = expit(z)
    h = q + np.diag(p * (1 - p))
    expected = np.sum(np.asarray(y) * z - np.logaddexp(0, z)) - z @ q @ z / 2
    expected += (np.linalg.slogdet(q)[1] - np.linalg.slogdet(h)[1]) / 2
    xi = np.asarray(jax.random.normal(key, (n, 3)))

    np.testing.assert_allclose(mode, z, atol=1e-10)
    np.testing.assert_allclose(variance, np.diag(np.linalg.inv(h)), atol=1e-10)
    np.testing.assert_allclose(log_evidence, expected, rtol=1e-10)
    np.testing.assert_allclose(draws, z[:, None] + np.linalg.solve(np.linalg.cholesky(h).T, xi))
    ```

## References

- H. Rue and L. Held, *Gaussian Markov Random Fields: Theory and Applications*,
  Chapman & Hall/CRC 2005. [doi:10.1201/9780203492024](https://doi.org/10.1201/9780203492024)
- E. T. Whittaker, *On a new method of graduation*, Proceedings of the Edinburgh
  Mathematical Society 1922.
  [doi:10.1017/S0013091500077853](https://doi.org/10.1017/S0013091500077853)
- H. Rue, S. Martino and N. Chopin, *Approximate Bayesian inference for latent Gaussian
  models by using integrated nested Laplace approximations*, Journal of the Royal
  Statistical Society: Series B 2009.
  [doi:10.1111/j.1467-9868.2008.00700.x](https://doi.org/10.1111/j.1467-9868.2008.00700.x)
- G. Papandreou and A. L. Yuille, *Perturb-and-MAP random fields: Using discrete
  optimization to learn and sample from energy models*, ICCV 2011.
  [doi:10.1109/ICCV.2011.6126242](https://doi.org/10.1109/ICCV.2011.6126242)

## Next

- [Kalman smoothing](kalman-smoothing.md): the same queries for a state-space model, with
  a block tridiagonal precision.
- [Gaussian processes](gaussian-processes.md): the covariance form, with Toeplitz,
  hierarchical and Kronecker structure.
- [Laplace uncertainty](laplace-uncertainty.md): a Laplace approximation for a trained
  network, with the curvature as diagonal plus low rank.
- [Distributions](../guide/distributions.md): Gaussian and Student-t distributions over
  any structured covariance or precision, with densities, draws and conditioning.
- [Results and failures](../guide/results-and-failures.md): what `unwrap` does when a
  status is not `OK`.
