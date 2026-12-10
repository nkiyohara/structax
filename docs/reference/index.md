# API reference

Every public name of Structax, grouped by what it does. Builders, queries, properties,
methods and entry points are top-level names such as `stx.diag`, `stx.solve` and
`stx.CG`; fifteen namespaces, such as `stx.structures` and `stx.distributions`, hold
the rest.

A program has three parts: build an operator that keeps its structure, ask queries of
it, and answer them together with `stx.compute`. Queries answered together share every
factorization they have in common.

```python
import jax
import jax.numpy as jnp
import structax as stx

jax.config.update("jax_enable_x64", True)


@jax.jit
@stx.compute
def gp(d, U, y):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


n, r = 100_000, 20
d = jnp.linspace(1.0, 2.0, n)
U = jax.random.normal(jax.random.key(0), (n, r)) / jnp.sqrt(r)
alpha, logdet, variance = gp(d, U, jnp.ones(n))
print(alpha.shape, variance.shape)
```

```text
(100000,) (100000,)
```

The three answers share one 20 × 20 Cholesky factor. The dense `K` would hold 10¹⁰
entries, 80 GB in float64; no plan forms it.

## Core

<div class="grid cards" markdown>

-   **[Planning and execution](planning.md)**

    `compute`, `results`, `plan`, `factor`, `explain`, `cost`; `Result`, `Status`,
    `Limits`, errors, rules and persistence. Namespaces `stx.api`, `stx.rules`,
    `stx.serialization`.

-   **[Operators](operators.md)**

    `dense`, `diag`, `low_rank`, `kron`, `block`, `inv`, transforms, maps known by
    their action, and the tensor algebra of `einsum`.

-   **[Structured families](structures.md)**

    Block-banded, multilevel Toeplitz, displacement, hierarchical, tiled kernels,
    tensor trains and static sparse patterns. Namespaces `stx.structures`,
    `stx.sparsity`.

-   **[Matrix functions](functions.md)**

    `expm`, `logm`, `sqrtm` and other $f(A)$; functions of singular values;
    Chebyshev and $\varphi$-function actions.

-   **[Queries](queries.md)**

    `solve`, `logdet`, `diagonal`, `sample`, spectra, pencils and subspaces; updates
    of saved factors. Namespace `stx.factor_updates`.

-   **[Methods and preconditioners](methods.md)**

    Named Krylov solvers, eigensolvers and estimators; preconditioners and randomized
    approximations. Namespaces `stx.preconditioning`, `stx.randomized`.

-   **[Properties](properties.md)**

    `positive_definite`, `hermitian`, `unitary` and the other promises a plan relies
    on.

</div>

## Domain modules

| Namespace | Contents |
|---|---|
| [`stx.distributions`](distributions.md) | `Gaussian` and `StudentT` with any operator as covariance, precision or scale |
| [`stx.state_space`](state_space.md) | Linear-Gaussian state-space models, and the causal and semiseparable operators beneath them |
| [`stx.curvature`](curvature.md) | K-FAC, EK-FAC, Gauss–Newton, empirical Fisher, BFGS and layer Jacobians as operators |
| [`stx.implicit`](implicit.md) | `find_root`, `minimize` and `fixed_point` with implicit derivatives |
| [`stx.riccati`](riccati.md) | Lyapunov factors, algebraic Riccati equations and finite-horizon LQR |
| [`stx.scaling`](scaling.md) | `matrix_scaling`: Sinkhorn balancing of a structured positive kernel |
| [`stx.interop`](interop.md) | JAX PyTrees, Flax, Equinox, PyTorch, SciPy, Lineax and Lean 4 |

The domain namespaces load on first access; `import structax` does not import them.

## Reading a reference page

Each page opens with a summary table that links to the full entries below it. An entry
shows the signature, the mathematical statement and the conditions under which it
holds. Builders return operators whose concrete classes live in their defining
modules; you need those classes only to match on types, as a
[rule](../guide/extending.md) does.
