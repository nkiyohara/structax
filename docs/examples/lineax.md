<!-- generated-from: notebooks/lineax.py -->

# Use Structax operators with Lineax solvers

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/lineax.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/lineax.ipynb){ .md-button .notebook-download download="lineax.ipynb" }

</div>

[Lineax](https://github.com/patrick-kidger/lineax) is a library of linear solvers for
JAX: you give it an operator and a right-hand side, choose a solver such as conjugate
gradients, and it returns the solution, differentiable with `jax.grad`. Structax
describes the *structure* of an operator, a Kronecker product, a band, a low-rank
update, and plans every query from it. The two meet in two adapters:

- `to_lineax(A)` turns a Structax operator into a Lineax one. Every product a Lineax
  solver asks for runs through Structax's structured plan for `A @ x`, and the
  properties Structax knows, such as positive definiteness, become Lineax tags.
- `from_lineax(op)` goes the other way and keeps the structure of a Lineax operator,
  so Structax can answer what Lineax does not compute, such as a log determinant or
  the diagonal of an inverse.

The running example is a Gaussian process on a $40 \times 50$ grid. Its covariance is
a Kronecker product of two small kernel matrices, plus noise:

$$
K = K_s \otimes K_t + \sigma^2 I .
$$

$K$ has 2,000 rows, but each factor has only 40 or 50, and neither Structax nor
Lineax ever forms the $2000 \times 2000$ matrix.

**Hardware:** CPU. A GPU is optional, for longer sequences or larger meshes.

**You will use:** `stx.kron`,
[`to_lineax`](../reference/interop.md#structax.interop.lineax.to_lineax) and
[`from_lineax`](../reference/interop.md#structax.interop.lineax.from_lineax),
`lx.linear_solve` with `lx.CG`, and `jax.grad` through either solve.

## A Kronecker covariance on a grid

The data are a smooth field $\sin(2\pi s) \cos(2\pi t)$ on the grid, plus independent
noise of standard deviation 0.3. The covariance pairs a squared-exponential kernel
along each axis; `stx.assume` records that the sum is positive definite, which both
libraries use to choose their method.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
s, t = np.linspace(0, 1, 40), np.linspace(0, 1, 50)


def rbf(x, lengthscale):
    """The squared-exponential kernel matrix on the points `x`."""
    return np.exp(-0.5 * np.subtract.outer(x, x) ** 2 / lengthscale**2)


Ks, Kt = rbf(s, 0.2), rbf(t, 0.3)
signal = np.outer(np.sin(2 * np.pi * s), np.cos(2 * np.pi * t)).ravel()
y = signal + 0.3 * np.random.default_rng(0).standard_normal(signal.size)


def covariance(noise):
    psd = stx.positive_semidefinite
    prior = stx.kron(stx.dense(Ks, psd), stx.dense(Kt, psd))
    return stx.assume(prior + noise * stx.identity(y.size), stx.positive_definite)


no_dense = stx.Limits(max_dense_entries=0)  # never form a 2,000 × 2,000 matrix
print(f"K is {y.size:,} × {y.size:,}; its factors store {Ks.size + Kt.size:,} numbers")
```

```text
K is 2,000 × 2,000; its factors store 4,100 numbers
```

## The posterior mean and a gradient, two ways

Both tabs compute the posterior mean on the grid, $y - \sigma^2 K^{-1} y$, and the
derivative of the data fit $\tfrac12 y^{\mathsf T} K^{-1} y$ in $\sigma^2$, inside one
`jax.jit`. The JAX tab asks Structax for the solve; the Lineax tab hands the same $K$
to `lx.linear_solve` with conjugate gradients.

=== "JAX"

    ```python
    @stx.compute(limits=no_dense)
    def solve_covariance(noise, rhs):
        return stx.inv(covariance(noise)) @ rhs


    def data_fit(noise):
        alpha = solve_covariance(noise, y)
        return y @ alpha / 2, y - noise * alpha  # the data fit, and the posterior mean


    (fit, mean), derivative = jax.jit(jax.value_and_grad(data_fit, has_aux=True))(0.1)
    error = np.sqrt(np.mean((mean - signal) ** 2))
    print(f"data fit {fit:.2f}, derivative {derivative:.1f}, error of the mean {error:.3f}")
    jax_mean = mean  # kept for the figure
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
    import lineax as lx

    from structax.interop.lineax import to_lineax


    def data_fit(noise):
        operator = to_lineax(covariance(noise), limits=no_dense)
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

`to_lineax` tags the Lineax operator from the promises on $K$, so `lx.CG` accepts it
as positive definite. Each multiplication by $K$ inside CG is the Structax plan for
`K @ x`, two small matrix products through the Kronecker form, and `jax.grad`
differentiates through `lx.linear_solve` as Lineax defines it. The limit
`max_dense_entries=0` applies to that plan: if a Lineax solver asks for the matrix, as
`lx.Cholesky` does, Structax raises a `PlanningError` instead of forming 2,000 × 2,000
entries.

Both tabs print the same numbers. The posterior mean removes most of the noise: along
one row of the grid, it follows the true field through the scattered data.

![Posterior mean of a Kronecker Gaussian process, one row of the 40 × 50 grid](../figures/examples/lineax-posterior-light.svg#only-light)
![Posterior mean of a Kronecker Gaussian process, one row of the 40 × 50 grid](../figures/examples/lineax-posterior-dark.svg#only-dark)

## What Structax did

The plan of the JAX tab's solve, for σ² = 0.1:

```python
K = covariance(0.1)
query = stx.inv(K) @ np.ones(y.size)
print(stx.explain(query, limits=no_dense, names={K: "K"}, brief=True))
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

The two factors are diagonalized separately, with `eigh` on $40 \times 40$ and on
$50 \times 50$. The eigenvalues of $K$ are then the products of the factors'
eigenvalues plus $\sigma^2$, and the solve is two Kronecker products and a division
(Gilboa, Saatçi and Cunningham, 2015). Nothing of size $2000 \times 2000$ is formed.

## A direct solve against conjugate gradients

The Structax solve is exact up to rounding: one eigendecomposition per factor, then
a division. Lineax's CG approaches the same answer one product with $K$ at a time.
Stopping it after a fixed number of steps shows how fast: below, CG runs for up to 200
steps on the Structax operator, and each iterate is compared with the direct
solution. `throw=False` returns the last iterate instead of raising when the step
budget runs out.

```python
import lineax as lx

from structax.interop.lineax import to_lineax

K = covariance(0.1)


@stx.compute(limits=no_dense)
def solve_operator(operator, rhs):
    return stx.inv(operator) @ rhs


direct = solve_operator(K, y)
operator = to_lineax(K, limits=no_dense)
cg_steps = list(range(10, 201, 10))
cg_errors = []
for steps in cg_steps:
    cg = lx.CG(rtol=1e-14, atol=1e-14, max_steps=steps)
    iterate = lx.linear_solve(operator, y, cg, throw=False).value
    cg_errors.append(float(np.linalg.norm(iterate - direct) / np.linalg.norm(direct)))
needed = lx.linear_solve(operator, y, lx.CG(rtol=1e-10, atol=1e-10, max_steps=1000))
print("CG reaches rtol 1e-10 within 200 steps:", int(needed.stats["num_steps"]) < 200)
print("CG error below 1e-6 after 100 steps:", cg_errors[cg_steps.index(100)] < 1e-6)
print("CG error below 1e-10 after 200 steps:", cg_errors[-1] < 1e-10)
```

```text
CG reaches rtol 1e-10 within 200 steps: True
CG error below 1e-6 after 100 steps: True
CG error below 1e-10 after 200 steps: True
```

![Lineax CG on a Structax operator, against Structax&#x27;s direct solve](../figures/examples/lineax-cg-light.svg#only-light)
![Lineax CG on a Structax operator, against Structax&#x27;s direct solve](../figures/examples/lineax-cg-dark.svg#only-dark)

CG converges at a rate set by the spread of the eigenvalues of $K$, here a condition
number of about 5,000, and needs well over a hundred products to agree with the
direct solve to ten digits. Each of those products is cheap because Structax applies
$K$ through its factors. When the structure gives an exact factorization, as a
Kronecker product does, the Structax solve is both faster and exact; Lineax's
iterative solvers remain the right tool for operators whose only cheap operation is
the product, and `to_lineax` makes every Structax operator one of them.

## Structure from a Lineax operator

Lineax solves, but it has no log determinant or diagonal of an inverse. `from_lineax`
keeps the tridiagonal structure of a Lineax operator, and Structax answers both from
one banded Cholesky factor. Here the operator is the precision matrix of a stationary
first-order autoregression with coefficient $\rho$, whose log determinant is
$\log(1 - \rho^2)$ and whose variances are all $1/(1 - \rho^2)$:

```python
import jax.numpy as jnp

from structax.interop.lineax import from_lineax

n, rho = 1000, 0.9
diagonal = jnp.full(n, 1 + rho**2).at[0].set(1.0).at[-1].set(1.0)
off_diagonal = jnp.full(n - 1, -rho)
band = lx.TridiagonalLinearOperator(diagonal, off_diagonal, off_diagonal)

Q = stx.assume(from_lineax(band), stx.positive_definite)
queries = (stx.logdet(Q), stx.diagonal(stx.inv(Q)))
logdet, variances = stx.compute(queries, limits=no_dense)
print(f"log det {logdet:.4f}, variances from {variances.min():.4f} to {variances.max():.4f}")
print(stx.explain(queries, limits=no_dense, names={Q: "Q"}, brief=True))
```

```text
log det -1.6607, variances from 5.2632 to 5.2632
logdet(Q)
  through_a_form  (Q)
    banded_cholesky  (Q)  [shared by logdet(Q), diagonal(inv(Q))]
    logdet_congruent  (Q)
      logabsdet_banded_triangular  (the square-root factor of Q)
        diagonal_structured  (the square-root factor of Q)
        logabsdet_leaf  (intermediate of the square-root factor of Q)
diagonal(inv(Q))
  through_a_form  (inv(Q))
    banded_cholesky  (Q)  [shared]
    selected_inversion  (Q)
```

??? success "Checked against the closed form"

    ```python
    np.testing.assert_allclose(logdet, np.log(1 - rho**2), rtol=1e-10)
    np.testing.assert_allclose(variances, 1 / (1 - rho**2), rtol=1e-10)
    ```

`banded_cholesky` runs once, `[shared by ...]` both queries; the variances come from
the selected inverse on the band, in $O(n)$ operations. A Lineax operator of a kind
Structax does not recognize is imported by its action and transpose, so it can still
be solved with CG or other iterations.

## References

- Jason Rader, Terry Lyons and Patrick Kidger, *Lineax: unified linear solves and
  linear least-squares in JAX and Equinox*, arXiv 2023.
  [arXiv:2311.17283](https://arxiv.org/abs/2311.17283)
- Magnus R. Hestenes and Eduard Stiefel, *Methods of conjugate gradients for solving
  linear systems*, Journal of Research of the National Bureau of Standards 1952.
  [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
- Charles F. Van Loan, *The ubiquitous Kronecker product*, Journal of Computational
  and Applied Mathematics 2000.
  [doi:10.1016/S0377-0427(00)00393-9](https://doi.org/10.1016/S0377-0427%2800%2900393-9)
- Elad Gilboa, Yunus Saatçi and John P. Cunningham, *Scaling multidimensional
  inference for structured Gaussian processes*, IEEE Transactions on Pattern Analysis
  and Machine Intelligence 2015.
  [doi:10.1109/TPAMI.2013.192](https://doi.org/10.1109/TPAMI.2013.192)
- Carl Edward Rasmussen and Christopher K. I. Williams, *Gaussian Processes for
  Machine Learning*, MIT Press 2006. [gaussianprocess.org/gpml](https://gaussianprocess.org/gpml/)

API reference: [interoperability](../reference/interop.md),
[structured families](../reference/structures.md). Guide:
[frameworks and backends](../guide/frameworks-and-backends.md). Next example:
[Gaussian processes](gaussian-processes.md), Kronecker, Toeplitz and low-rank
covariances in more detail.
