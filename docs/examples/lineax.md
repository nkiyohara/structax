# Use Structax operators with Lineax solvers

A Gaussian process on a 40 × 50 grid has a covariance that is a Kronecker product of
two small kernel matrices, plus noise:

$$
K = K_s \otimes K_t + \sigma^2 I .
$$

K has 2,000 rows, but each factor has only 40 or 50. Structax keeps the Kronecker form:
it solves with K through the eigendecompositions of Kₛ and Kₜ, and applies K without
forming it. If your code already uses Lineax, `to_lineax` turns a Structax operator into
a Lineax one, so a Lineax solver multiplies by K through the Kronecker form.
`from_lineax` goes the other way: it keeps the structure of a Lineax operator, so you
can ask for what Lineax does not compute, such as a log determinant.

**You will use:** `stx.kron`, [`to_lineax` and `from_lineax`](../reference/interop.md),
`lx.linear_solve` and `jax.grad` through either solve.

Both tabs compute the posterior mean on the grid, y − σ²K⁻¹y, and the derivative of the
data fit ½ yᵀK⁻¹y in σ².

=== "JAX"

    ```python
    import jax
    import numpy as np

    import structax as stx

    jax.config.update("jax_enable_x64", True)
    s, t = np.linspace(0, 1, 40), np.linspace(0, 1, 50)
    rbf = lambda x, lengthscale: np.exp(-0.5 * np.subtract.outer(x, x) ** 2 / lengthscale**2)
    Ks, Kt = rbf(s, 0.2), rbf(t, 0.3)
    signal = np.outer(np.sin(2 * np.pi * s), np.cos(2 * np.pi * t)).ravel()
    y = signal + 0.3 * np.random.default_rng(0).standard_normal(signal.size)


    def covariance(noise):
        psd = stx.positive_semidefinite
        prior = stx.kron(stx.dense(Ks, psd), stx.dense(Kt, psd))
        return stx.assume(prior + noise * stx.identity(y.size), stx.positive_definite)


    def data_fit(noise):
        alpha = stx.compute(stx.solve(covariance(noise), y), limits=stx.Limits(form=0)).value
        return y @ alpha / 2, y - noise * alpha  # the data fit, and the posterior mean


    (fit, mean), derivative = jax.jit(jax.value_and_grad(data_fit, has_aux=True))(0.1)
    error = np.sqrt(np.mean((mean - signal) ** 2))
    print(f"data fit {fit:.2f}, derivative {derivative:.1f}, error of the mean {error:.3f}")
    ```

    ```text
    data fit 888.91, derivative -8786.2, error of the mean 0.042
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = np.kron(Ks, Kt) + 0.1 * np.eye(y.size)
        alpha = np.linalg.solve(dense, y)
        np.testing.assert_allclose(fit, y @ alpha / 2, rtol=1e-8)
        np.testing.assert_allclose(mean, y - 0.1 * alpha, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(derivative, -alpha @ alpha / 2, rtol=1e-8)
        ```

=== "Lineax"

    ```python
    import jax
    import lineax as lx
    import numpy as np

    import structax as stx
    from structax.interop.lineax import to_lineax

    jax.config.update("jax_enable_x64", True)
    s, t = np.linspace(0, 1, 40), np.linspace(0, 1, 50)
    rbf = lambda x, lengthscale: np.exp(-0.5 * np.subtract.outer(x, x) ** 2 / lengthscale**2)
    Ks, Kt = rbf(s, 0.2), rbf(t, 0.3)
    signal = np.outer(np.sin(2 * np.pi * s), np.cos(2 * np.pi * t)).ravel()
    y = signal + 0.3 * np.random.default_rng(0).standard_normal(signal.size)


    def covariance(noise):
        psd = stx.positive_semidefinite
        prior = stx.kron(stx.dense(Ks, psd), stx.dense(Kt, psd))
        return stx.assume(prior + noise * stx.identity(y.size), stx.positive_definite)


    def data_fit(noise):
        operator = to_lineax(covariance(noise), limits=stx.Limits(form=0))
        solution = lx.linear_solve(operator, y, lx.CG(rtol=1e-10, atol=1e-10, max_steps=1000))
        alpha = solution.value
        return y @ alpha / 2, y - noise * alpha  # the data fit, and the posterior mean


    (fit, mean), derivative = jax.jit(jax.value_and_grad(data_fit, has_aux=True))(0.1)
    error = np.sqrt(np.mean((mean - signal) ** 2))
    print(f"data fit {fit:.2f}, derivative {derivative:.1f}, error of the mean {error:.3f}")
    ```

    ```text
    data fit 888.91, derivative -8786.2, error of the mean 0.042
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = np.kron(Ks, Kt) + 0.1 * np.eye(y.size)
        alpha = np.linalg.solve(dense, y)
        np.testing.assert_allclose(fit, y @ alpha / 2, rtol=1e-8)
        np.testing.assert_allclose(mean, y - 0.1 * alpha, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(derivative, -alpha @ alpha / 2, rtol=1e-7)
        ```

`to_lineax` tags the Lineax operator from the promises on K, so `lx.CG` accepts it as
positive definite. Each multiplication by K inside CG is the Structax plan for
`K @ x`, two small matrix products through the Kronecker form, and `jax.grad`
differentiates through `lx.linear_solve` as Lineax defines it. The limit `form=0`
applies to that plan: if a Lineax solver asks for the matrix, as `lx.Cholesky` does,
Structax raises a `PlanningError` instead of forming 2,000 × 2,000 entries.

## What Structax did

```python
import numpy as np

import structax as stx

s, t = np.linspace(0, 1, 40), np.linspace(0, 1, 50)
rbf = lambda x, lengthscale: np.exp(-0.5 * np.subtract.outer(x, x) ** 2 / lengthscale**2)
psd = stx.positive_semidefinite
prior = stx.kron(stx.dense(rbf(s, 0.2), psd), stx.dense(rbf(t, 0.3), psd))
K = stx.assume(prior + 0.1 * stx.identity(2000), stx.positive_definite)
query = stx.solve(K, np.ones(2000))
print(stx.explain(query, limits=stx.Limits(form=0), names={K: "K"}, brief=True))
```

```text
solve(K, y)
  through_a_form  (K)
    separate_eigen_axes  (K)
      separate_with_identity  (K.terms[0].factors[0])
        eigh  (K.terms[0].factors[0])
      separate_with_identity  (K.terms[0].factors[1])
        eigh  (K.terms[0].factors[1])
    apply_product  (K)
      apply_kron  (the eigenvectors of K, adjoint)
        apply_leaf  (the eigenvectors of K.terms[0].factors[0], adjoint)
        apply_leaf  (the eigenvectors of K.terms[0].factors[1], adjoint)
      solve_diagonal  (the eigenvalues of K)
      apply_kron  (the eigenvectors of K)
        apply_leaf  (the eigenvectors of K.terms[0].factors[0])
        apply_leaf  (the eigenvectors of K.terms[0].factors[1])
```

The two factors are diagonalized separately, with `eigh` on 40 × 40 and on 50 × 50. The
eigenvalues of K are then the products of the factors' eigenvalues plus σ², and the
solve is two Kronecker products and a division (Gilboa, Saatçi and Cunningham, 2015).
Nothing of size 2,000 × 2,000 is formed.

## Structure from a Lineax operator

Lineax solves, but it has no log determinant or diagonal of an inverse. `from_lineax`
keeps the tridiagonal structure of a Lineax operator, and Structax answers both from one
banded Cholesky factor. Here the operator is the precision matrix of a stationary
first-order autoregression with coefficient ρ, whose log determinant is log(1 − ρ²) and
whose variances are all 1/(1 − ρ²):

```python
import jax
import jax.numpy as jnp
import lineax as lx

import structax as stx
from structax.interop.lineax import from_lineax

jax.config.update("jax_enable_x64", True)
n, rho = 1000, 0.9
diagonal = jnp.full(n, 1 + rho**2).at[0].set(1.0).at[-1].set(1.0)
off_diagonal = jnp.full(n - 1, -rho)
band = lx.TridiagonalLinearOperator(diagonal, off_diagonal, off_diagonal)

Q = stx.assume(from_lineax(band), stx.positive_definite)
queries = (stx.logdet(Q), stx.diagonal(stx.inv(Q)))
logdet, variances = stx.unwrap(stx.compute(queries, limits=stx.Limits(form=0)))
print(f"log det {logdet:.4f}, variances from {variances.min():.4f} to {variances.max():.4f}")
print(stx.explain(queries, limits=stx.Limits(form=0), names={Q: "Q"}, brief=True))
```

```text
log det -1.6607, variances from 5.2632 to 5.2632
logdet(Q)
  through_a_form  (Q)
    banded_cholesky  (Q)  [shared by logdet(Q), diagonal(inv(Q))]
    logdet_congruent  (Q)
      logabsdet_banded_triangular  (the root of Q)
        diagonal_structured  (the root of Q)
        logabsdet_leaf  (within the root of Q)
diagonal(inv(Q))
  through_a_form  (inv(Q))
    banded_cholesky  (Q)  [shared]
    selected_inversion  (Q)
```

??? success "Checked against the closed form"

    ```python
    import numpy as np

    np.testing.assert_allclose(logdet, np.log(1 - rho**2), rtol=1e-10)
    np.testing.assert_allclose(variances, 1 / (1 - rho**2), rtol=1e-10)
    ```

`banded_cholesky` runs once, `[shared by ...]` both queries; the variances come from the
selected inverse on the band, in O(n) operations. A Lineax operator of a kind Structax
does not recognize is imported by its action and transpose, so it can still be solved
with CG or other iterations.

## References

- Jason Rader, Terry Lyons and Patrick Kidger, *Lineax: unified linear solves and linear
  least-squares in JAX and Equinox*, arXiv 2023.
  [arXiv:2311.17283](https://arxiv.org/abs/2311.17283)
- Charles F. Van Loan, *The ubiquitous Kronecker product*, Journal of Computational and
  Applied Mathematics 2000.
  [doi:10.1016/S0377-0427(00)00393-9](https://doi.org/10.1016/S0377-0427%2800%2900393-9)
- Elad Gilboa, Yunus Saatçi and John P. Cunningham, *Scaling multidimensional inference
  for structured Gaussian processes*, IEEE Transactions on Pattern Analysis and Machine
  Intelligence 2015. [doi:10.1109/TPAMI.2013.192](https://doi.org/10.1109/TPAMI.2013.192)
- Magnus R. Hestenes and Eduard Stiefel, *Methods of conjugate gradients for solving
  linear systems*, Journal of Research of the National Bureau of Standards 1952.
  [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)

## Next

- [Gaussian processes](gaussian-processes.md): Kronecker, Toeplitz and low-rank
  covariances in more detail.
- [Frameworks and backends](../guide/frameworks-and-backends.md): every framework adapter and
  its limits.
